"""The v1.0 holdout read refuses before loading anything when a precondition fails.

research/v1_gate_2026-12/read_holdout.py is the one-time read of the feature-study holdout.
These tests use synthetic files and synthetic frames only: they never load, hash-check or
score a real holdout row.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).parents[2]
SCRIPT = REPO / "research" / "v1_gate_2026-12" / "read_holdout.py"


@pytest.fixture(scope="module")
def read():
    spec = importlib.util.spec_from_file_location("read_holdout", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def no_load(read, monkeypatch):
    """Any attempt to load holdout rows (or fit the descriptive models) fails the test."""

    def boom(*args, **kwargs):
        raise AssertionError("the holdout was loaded")

    monkeypatch.setattr(read, "load_holdout", boom)
    monkeypatch.setattr(read, "descriptive_models", boom)
    monkeypatch.setattr(read, "check_environment", lambda root: None)
    monkeypatch.setattr(read, "check_versions", lambda: None)
    monkeypatch.setattr(read, "_git_ok", lambda *a, **k: False)  # no result committed anywhere
    monkeypatch.chdir(REPO)


def _blob(path: Path) -> str:
    return subprocess.run(
        ["git", "hash-object", str(path)], capture_output=True, text=True, check=True, cwd=REPO
    ).stdout.strip()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(read, root: Path, *, keys_sha: str | None = None, regions=None) -> None:
    """A synthetic holdout.json and key list under ``root``."""
    from crosswalk.evaluation.holdout import V1_READ_REGIONS

    keys = root / read.HOLDOUT_KEYS
    keys.parent.mkdir(parents=True, exist_ok=True)
    keys.write_text("dataset,gers_id,target_id,label\nx,1,2,match\n", encoding="utf-8")
    record = {
        "label_keys": {"file": keys.name, "sha256": keys_sha or _sha(keys)},
        "regions": {r: list(d) for r, d in (regions or V1_READ_REGIONS).items()},
    }
    (root / read.HOLDOUT_JSON).write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize("existing", ["result", "started"])
def test_refuses_a_second_read(read, no_load, tmp_path, existing):
    result, started = tmp_path / "result.json", tmp_path / "started"
    (result if existing == "result" else started).write_text("{}", encoding="utf-8")
    with pytest.raises(read.ReadRefused, match="has been read"):
        read.run("HEAD", tmp_path / "twin", result=result, started=started)
    assert not (tmp_path / "twin").exists()


def test_the_marker_is_shared_by_every_worktree(read):
    common = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"], capture_output=True, text=True, cwd=REPO
    ).stdout.strip()
    expected = Path(common) if Path(common).is_absolute() else REPO / common
    assert read.marker_path(REPO).parent.resolve() == expected.resolve()


def test_refuses_past_the_time_limit(read, monkeypatch):
    monkeypatch.chdir(REPO)
    with pytest.raises(read.ReadRefused, match="time limit"):
        read.check_environment(REPO, today=date(2027, 1, 1))


def test_refuses_another_registration(read, monkeypatch):
    monkeypatch.setattr(read, "_git_ok", lambda *a, **k: True)  # as if merged to origin/main
    with pytest.raises(read.ReadRefused, match="approved 0000"):
        read.check_registration("HEAD", blob="0" * 40)
    monkeypatch.setattr(read, "_git_ok", lambda *a, **k: False)
    with pytest.raises(read.ReadRefused, match="isn't on HEAD"):
        read.check_registration("HEAD", blob="0" * 40)
    with pytest.raises(read.ReadRefused, match="no approved registration"):
        read.check_registration("HEAD", blob="PENDING")


def test_holdout_record_checks(read, tmp_path):
    _record(read, tmp_path)
    json_sha, keys_blob = _sha(tmp_path / read.HOLDOUT_JSON), _blob(tmp_path / read.HOLDOUT_KEYS)
    read.check_holdout_record(tmp_path, json_sha256=json_sha, keys_blob=keys_blob)
    with pytest.raises(read.ReadRefused, match="holdout.json differs"):
        read.check_holdout_record(tmp_path, json_sha256="0" * 64, keys_blob=keys_blob)
    with pytest.raises(read.ReadRefused, match="holdout_keys.csv differs"):
        read.check_holdout_record(tmp_path, json_sha256=json_sha, keys_blob="0" * 40)

    _record(read, tmp_path, keys_sha="0" * 64)
    with pytest.raises(read.ReadRefused, match="doesn't match the sha256"):
        read.check_holdout_record(
            tmp_path, json_sha256=_sha(tmp_path / read.HOLDOUT_JSON), keys_blob=keys_blob
        )

    _record(read, tmp_path, regions={"atlantis": ("xx_atlantis_roads",)})
    with pytest.raises(read.ReadRefused, match="V1_READ_REGIONS"):
        read.check_holdout_record(
            tmp_path, json_sha256=_sha(tmp_path / read.HOLDOUT_JSON), keys_blob=keys_blob
        )


def test_refuses_another_twin(read, tmp_path):
    (tmp_path / "model.json").write_bytes(b'{"not": "the twin"}')
    manifest = {"calibration": {"x_thresholds": [0.0, 1.0], "y_thresholds": [0.0, 1.0]}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(read.ReadRefused, match="isn't the registered twin"):
        read.twin_files(tmp_path)
    model_sha = _sha(tmp_path / "model.json")
    with pytest.raises(read.ReadRefused, match="calibration knots"):
        read.twin_files(tmp_path, model_sha256=model_sha)


def test_a_failed_check_loads_nothing_and_leaves_no_marker(read, no_load, monkeypatch, tmp_path):
    monkeypatch.setattr(read, "check_registration", lambda commit, root: "0" * 40)
    monkeypatch.setattr(read, "check_holdout_record", lambda root: None)
    twin = tmp_path / "twin"
    twin.mkdir()
    (twin / "model.json").write_bytes(b"{}")
    (twin / "manifest.json").write_text("{}", encoding="utf-8")
    result, started = tmp_path / "result.json", tmp_path / "started"
    with pytest.raises(read.ReadRefused, match="isn't the registered twin"):
        read.run("HEAD", twin, result=result, started=started)
    assert not result.exists() and not started.exists()


# --- the loader and the statistics, on a synthetic frame ------------------------------------

LATE = ("de_berlin_roads", "late-g", "late-t")  # labelled after the freeze
DEV_ROW = ("us_boston_streets", "dev-g", "dev-t")  # a development row


def _synthetic(read, tmp_path, monkeypatch, *, change_verdict: bool = False):
    """A fake eval frame (development and holdout rows) and a fake frozen key list."""
    from crosswalk.evaluation import harness
    from crosswalk.evaluation.harness import EvalFrame
    from crosswalk.evaluation.holdout import V1_READ_REGIONS

    names = read.dev.feature_names()
    rows = [
        (ds, f"{region}-{ds}-g{i}", f"t{i}", "match" if i % 2 else "no_match")
        for region, datasets in V1_READ_REGIONS.items()
        for ds in datasets
        for i in range(6)
    ]
    rows.insert(5, (*DEV_ROW, "match"))
    rows.insert(9, (*LATE, "match"))
    meta = pd.DataFrame(rows, columns=["dataset", "gers_id", "target_id", "label"])
    X = np.random.default_rng(0).random((len(meta), len(names))).astype(np.float32)
    X[:, names.index(read.dev.ENGINE_PHYSICAL_FEATURES[0]) :] = np.nan
    X[:, 0] = np.arange(len(meta))  # each row's position, to check alignment
    y = (meta["label"] == "match").to_numpy(int)
    frame = EvalFrame(meta=meta, X=X, y=y, feature_names=names)
    monkeypatch.setattr(harness, "load_eval_frame", lambda *a, **k: frame)

    keys = meta[~meta["gers_id"].isin([DEV_ROW[1], LATE[1]])].copy()
    if change_verdict:
        keys.iloc[0, keys.columns.get_loc("label")] = "match"
    path = tmp_path / read.HOLDOUT_KEYS
    path.parent.mkdir(parents=True, exist_ok=True)
    keys.to_csv(path, index=False)
    monkeypatch.setattr(read, "EXPECTED_LOADED_ROWS", len(keys) + 1)
    return meta, keys


def test_load_holdout_aligns_rows_and_leaves_late_labels_out(read, tmp_path, monkeypatch):
    meta, keys = _synthetic(read, tmp_path, monkeypatch)
    X, rows, counts = read.load_holdout(tmp_path)
    assert counts["holdout_rows_loaded"] == len(keys) + 1
    assert counts["rows_added_after_freeze_left_out"] == 1
    assert counts["frozen_keys_read"] == len(rows) == len(keys)
    position = {k: i for i, k in enumerate(zip(meta["dataset"], meta["gers_id"], strict=True))}
    expected = [position[k] for k in zip(rows["dataset"], rows["gers_id"], strict=True)]
    assert X[:, 0].tolist() == expected
    assert LATE[1] not in set(rows["gers_id"]) and DEV_ROW[1] not in set(rows["gers_id"])
    assert rows["region"].nunique() == 7 and rows["region"].notna().all()


def test_load_holdout_refuses_a_changed_verdict_or_count(read, tmp_path, monkeypatch):
    _synthetic(read, tmp_path, monkeypatch, change_verdict=True)
    with pytest.raises(read.ReadRefused, match="verdicts changed"):
        read.load_holdout(tmp_path)
    _synthetic(read, tmp_path, monkeypatch)
    monkeypatch.setattr(read, "EXPECTED_LOADED_ROWS", 1)
    with pytest.raises(read.ReadRefused, match="registered 1"):
        read.load_holdout(tmp_path)


def test_statistics_survive_nan_scores_and_a_region_without_matches(read, tmp_path, monkeypatch):
    _synthetic(read, tmp_path, monkeypatch)
    _, rows, _ = read.load_holdout(tmp_path)
    p = np.where(rows["y"] == 1, 0.9, 0.1)
    p[(rows["region"] == "tokyo").to_numpy()] = 0.1  # no predicted match: no precision
    p[0] = np.nan  # an unscored row: never a match
    result = read.gated_result(rows.assign(probability=p))
    table = pd.DataFrame(result["per_region"]).set_index("region")
    assert np.isnan(table.loc["tokyo", "precision"])
    assert result["macro"]["units_without_predicted_match"] == 1
    assert result["macro"]["precision"] == pytest.approx(1.0)
    assert result["bootstrap"]["lower90"] == pytest.approx(1.0)
    assert "tokyo" in result["regions_without_mcc"]
    assert result["verdict"]["checks"]["precision"]
    out = tmp_path / "r.json"
    read.write_atomic(out, result, exclusive=True)
    assert json.loads(out.read_text())["per_region"]  # strict JSON: NaN written as null
    with pytest.raises(read.ReadRefused):
        read.write_atomic(out, result, exclusive=True)


def test_the_bar_is_the_approved_one(read):
    assert read.BAR == {"precision": 0.88, "lower90": 0.80, "recall": 0.85, "mcc": 0.72}
    assert read.N_BOOT == 10_000
    assert read.BOOT_SEED == 20261211
    assert read.LAST_DAY.isoformat() == "2026-12-31"
    macro = {"precision": 0.9, "recall": 0.9, "mcc": 0.8}
    assert read.verdict(macro, 0.85)["outcome"] == "pass"
    assert read.verdict({**macro, "recall": 0.8}, 0.85)["outcome"] == "conditional"
    assert read.verdict(macro, 0.79)["outcome"] == "fail"
    assert read.verdict({**macro, "precision": float("nan")}, 0.85)["outcome"] == "fail"


def test_the_registration_in_the_tree_is_the_pinned_one(read):
    """Editing the registration needs a new pin (and Brad's approval)."""
    assert _blob(REPO / read.REGISTRATION) == read.REGISTRATION_BLOB
