"""The v1.0 holdout read refuses before loading anything when a precondition fails.

research/v1_gate_2026-12/read_holdout.py is the one-time read of the feature-study holdout.
These tests use synthetic files only: they never load, hash-check or score a holdout row.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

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
    """Any attempt to load holdout rows fails the test."""

    def boom(*args, **kwargs):
        raise AssertionError("the holdout was loaded")

    monkeypatch.setattr(read, "load_holdout", boom)
    monkeypatch.chdir(REPO)


def _blob(path: Path) -> str:
    return subprocess.run(
        ["git", "hash-object", str(path)], capture_output=True, text=True, check=True
    ).stdout.strip()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(read, root: Path, *, keys_sha: str | None = None, regions=None) -> None:
    """A synthetic holdout.json and key list under ``root``."""
    from crosswalk.evaluation.holdout import HOLDOUT_REGIONS

    keys = root / read.HOLDOUT_KEYS
    keys.parent.mkdir(parents=True, exist_ok=True)
    keys.write_text("dataset,gers_id,target_id,label\nx,1,2,match\n", encoding="utf-8")
    record = {
        "label_keys": {"file": keys.name, "sha256": keys_sha or _sha(keys)},
        "regions": {r: list(d) for r, d in (regions or HOLDOUT_REGIONS).items()},
    }
    (root / read.HOLDOUT_JSON).write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize("existing", ["result", "started"])
def test_refuses_a_second_read(read, no_load, tmp_path, existing):
    result, started = tmp_path / "result.json", tmp_path / "started"
    (result if existing == "result" else started).write_text("{}", encoding="utf-8")
    with pytest.raises(read.ReadRefused, match="has been read"):
        read.run("HEAD", tmp_path / "twin", result=result, started=started)
    assert not (tmp_path / "twin").exists()


def test_refuses_another_registration(read):
    with pytest.raises(read.ReadRefused):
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
    with pytest.raises(read.ReadRefused, match="HOLDOUT_REGIONS"):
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
    monkeypatch.setattr(read, "check_registration", lambda commit: "0" * 40)
    monkeypatch.setattr(read, "check_holdout_record", lambda: None)
    twin = tmp_path / "twin"
    twin.mkdir()
    (twin / "model.json").write_bytes(b"{}")
    (twin / "manifest.json").write_text("{}", encoding="utf-8")
    result, started = tmp_path / "result.json", tmp_path / "started"
    with pytest.raises(read.ReadRefused, match="isn't the registered twin"):
        read.run("HEAD", twin, result=result, started=started)
    assert not result.exists() and not started.exists()


def test_the_bar_is_the_approved_one(read):
    assert read.BAR == {"precision": 0.88, "lower90": 0.80, "recall": 0.85, "mcc": 0.72}
    assert (read.N_BOOT, read.BOOT_SEED, read.EXPECTED_ROWS) == (10_000, 20261211, 953)
    macro = {"precision": 0.9, "recall": 0.9, "mcc": 0.8}
    assert read.verdict(macro, 0.85)["outcome"] == "pass"
    assert read.verdict({**macro, "recall": 0.8}, 0.85)["outcome"] == "conditional"
    assert read.verdict(macro, 0.79)["outcome"] == "fail"
    assert read.verdict({**macro, "precision": float("nan")}, 0.85)["outcome"] == "fail"


def test_the_registration_in_the_tree_is_the_pinned_one(read):
    """Editing the registration needs a new pin (and Brad's approval)."""
    assert _blob(REPO / read.REGISTRATION) == read.REGISTRATION_BLOB
