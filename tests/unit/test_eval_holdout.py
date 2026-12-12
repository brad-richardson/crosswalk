"""`crosswalk eval` leaves the current holdout out unless --include-holdout.

The v1.0 holdout stands in for a current holdout here (``v1_holdout_current``); there is none
since 2026-12-11 (``test_holdout_rejoined.py`` covers that). Every label tree here is synthetic and lives in tmp_path; real holdout labels are never read.
Dataset names are real ones so that ``regions.toml`` knows their geography.
"""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from crosswalk.cli import app
from crosswalk.config import FEATURE_COLUMNS, FEATURE_VERSION
from crosswalk.evaluation import (
    V1_READ_DATASETS,
    V1_READ_REGIONS,
    build_manifest,
    load_eval_frame,
    load_regions,
)

REPO = Path(__file__).parents[2]
STUDY = REPO / "research" / "feature_study_2026-12"
DEV = ("au_sydney_roads", "ca_toronto_roads", "us_boston_streets")
HELD = "de_berlin_roads"
N = 24

# There is no current holdout since 2026-12-11: these tests exercise the mechanism with the
# v1.0 holdout as a stand-in for the next one (tests/conftest.py).
pytestmark = pytest.mark.usefixtures("v1_holdout_current")


def _write_dataset(labels_dir: Path, dataset: str, n: int = N, seed: int = 0) -> None:
    """Synthetic human labels + features; the first feature column carries the signal."""
    rng = np.random.default_rng(seed)
    gers = [f"{dataset}_G{i // 2}" for i in range(n)]  # pairs 2i, 2i+1 share a segment
    targets = [f"{dataset}_T{i}" for i in range(n)]
    labels = ["match" if i % 3 else "no_match" for i in range(n)]
    human = labels_dir / "human" / f"dataset={dataset}"
    human.mkdir(parents=True)
    pd.DataFrame(
        {
            "gers_id": gers,
            "target_id": targets,
            "label": labels,
            "labeler": ["human"] * n,
            "labeled_at": ["2026-01-01T00:00:00"] * n,
            "session_id": ["s"] * n,
        }
    ).to_csv(human / "data.csv", index=False)
    features = labels_dir / "features" / f"dataset={dataset}"
    features.mkdir(parents=True)
    data = {"gers_id": gers, "target_id": targets, "feature_version": [FEATURE_VERSION] * n}
    for col in FEATURE_COLUMNS:
        data[col] = rng.random(n).tolist()
    data["hausdorff_distance"] = [1.0 if lab == "match" else 30.0 for lab in labels]
    pd.DataFrame(data).to_parquet(features / "data.parquet", index=False)


@pytest.fixture
def labels_dir(tmp_path):
    root = tmp_path / "labels"
    for i, ds in enumerate((*DEV, HELD)):
        _write_dataset(root, ds, seed=i)
    return root


# --- the list -------------------------------------------------------------------


def test_list_matches_the_feature_study_record():
    """src's v1.0 list is the one research/feature_study_2026-12/harness.py reads (holdout.json)."""
    frozen = json.loads((STUDY / "holdout.json").read_text())["regions"]
    assert {r: sorted(ds) for r, ds in V1_READ_REGIONS.items()} == {
        r: sorted(ds) for r, ds in frozen.items()
    }
    assert len(V1_READ_REGIONS) == 7 and len(V1_READ_DATASETS) == 9


def test_research_development_datasets_are_disjoint_from_the_holdout():
    tree = ast.parse((STUDY / "harness.py").read_text())
    dev = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", None) == "DEV_DATASETS" for t in node.targets)
    )
    assert dev and not dev & V1_READ_DATASETS


def test_every_holdout_dataset_has_geography():
    """Every v1.0 dataset still in the repo; Tokyo was removed for licence reasons."""
    from crosswalk.factory.licenses import LicenseRegistry

    removed = LicenseRegistry.load().excluded_datasets()
    assert "jp_tokyo_emergency_roads" in removed
    assert set(load_regions()) >= V1_READ_DATASETS - removed
    assert not set(load_regions()) & removed


# --- the harness ----------------------------------------------------------------


def test_default_frame_leaves_the_holdout_out_without_reading_it(labels_dir):
    # A holdout partition with no features would fail the strict join if it were read,
    # and an unparsable label file would fail pandas.
    (labels_dir / "features" / f"dataset={HELD}" / "data.parquet").unlink()
    frame = load_eval_frame(labels_dir)
    assert set(frame.meta["dataset"]) == set(DEV)
    with pytest.raises(FileNotFoundError, match=HELD):
        load_eval_frame(labels_dir, include_holdout=True)
    human = labels_dir / "human" / f"dataset={HELD}" / "data.csv"
    human.write_bytes(b'\xff\xfe"unterminated\n\x00')
    assert set(load_eval_frame(labels_dir).meta["dataset"]) == set(DEV)
    with pytest.raises(UnicodeDecodeError):
        load_eval_frame(labels_dir, include_holdout=True)


def test_include_holdout_loads_it(labels_dir):
    frame = load_eval_frame(labels_dir, include_holdout=True)
    assert set(frame.meta["dataset"]) == {*DEV, HELD}


def test_a_new_dataset_in_a_holdout_city_is_refused(labels_dir):
    _write_dataset(labels_dir, "co_bogota_sidewalks", seed=9)  # city of co_bogota_roads
    with pytest.raises(ValueError, match="co_bogota_sidewalks"):
        load_eval_frame(labels_dir)
    assert "co_bogota_sidewalks" in set(
        load_eval_frame(labels_dir, include_holdout=True).meta["dataset"]
    )


def test_freeze_carries_the_holdouts_frozen_folds(labels_dir, tmp_path):
    from crosswalk.evaluation.report import freeze_manifest

    mdir = tmp_path / "manifests"
    _, v1 = freeze_manifest(labels_dir, "seg", manifest_dir=mdir, include_holdout=True)
    held = {k: f for k, f in v1["assignments"].items() if k.startswith(HELD + "\t")}
    assert held
    _, again = freeze_manifest(labels_dir, "seg", manifest_dir=mdir)
    assert again["version"] == 1 and again["assignments"] == v1["assignments"]
    assert again["n_pairs"] == v1["n_pairs"]


def test_build_manifest_carry_datasets_is_not_a_removal():
    from crosswalk.evaluation import EvalFrame

    meta = pd.DataFrame(
        {
            "dataset": ["a"] * 4 + ["h"] * 2,
            "gers_id": ["g0", "g0", "g1", "g2", "h0", "h1"],
            "target_id": [f"t{i}" for i in range(6)],
            "seg_group": ["a0", "a0", "a1", "a2", "h0", "h1"],
        }
    )
    full = EvalFrame(meta=meta, X=np.zeros((6, 1)), y=np.zeros(6, int), feature_names=["x"])
    v1 = build_manifest(full, "seg")
    dev = EvalFrame(meta=meta.iloc[:4], X=np.zeros((4, 1)), y=np.zeros(4, int), feature_names=["x"])
    assert build_manifest(dev, "seg", previous=v1)["version"] == 2  # a real removal
    carried = build_manifest(dev, "seg", previous=v1, carry_datasets={"h"})
    assert carried["version"] == 1 and carried["assignments"] == v1["assignments"]


# --- the CLI --------------------------------------------------------------------


def _fast(monkeypatch):
    import crosswalk.evaluation.report as report

    real_oof, real_summarize = report.run_oof, report.summarize
    monkeypatch.setattr(
        report,
        "run_oof",
        lambda *a, **kw: real_oof(
            *a, **{**kw, "params": {"n_estimators": 5, "max_depth": 2}, "n_workers": 1}
        ),
    )
    monkeypatch.setattr(
        report, "summarize", lambda *a, **kw: real_summarize(*a, **{**kw, "n_boot": 10})
    )


def _summary(out: Path) -> dict:
    (run,) = list((out / "harness").glob("*"))
    return json.loads((run / "summary.json").read_text())


@pytest.mark.parametrize("feature_set", ["full", "spark"])
def test_cli_scheme_excludes_by_default_and_records_it(
    labels_dir, tmp_path, monkeypatch, feature_set
):
    pytest.importorskip("xgboost")
    _fast(monkeypatch)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    args = ["eval", "--scheme", "lodo", "--feature-set", feature_set, "--labels", str(labels_dir)]
    result = CliRunner().invoke(app, [*args, "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert "Left out the current holdout: 1 dataset(s) (" in result.output
    assert "label rows" not in result.output
    assert "WARNING" not in result.output
    s = _summary(out)
    assert s["holdout_included"] is False
    assert s["holdout_datasets"] == sorted(V1_READ_DATASETS)
    assert s["holdout_datasets_excluded"] == [HELD]
    assert "holdout_label_rows_excluded" not in s
    assert s["n_datasets"] == len(DEV)


def test_cli_include_holdout_warns_and_records_it(labels_dir, tmp_path, monkeypatch):
    pytest.importorskip("xgboost")
    _fast(monkeypatch)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    result = CliRunner().invoke(
        app,
        ["eval", "--scheme", "loro", "--include-holdout", "--labels", str(labels_dir)]
        + ["-o", str(out)],
    )
    assert result.exit_code == 0, result.output
    assert "WARNING: --include-holdout" in result.output
    assert "holdout INCLUDED" in result.output
    s = _summary(out)
    assert s["holdout_included"] is True
    assert s["holdout_datasets"] == sorted(V1_READ_DATASETS)
    assert s["holdout_datasets_present"] == [HELD]
    assert s["holdout_datasets_excluded"] == []
    assert s["n_datasets"] == len(DEV) + 1


def test_cli_seg_coverage_ignores_the_holdouts_frozen_pairs(labels_dir, tmp_path, monkeypatch):
    """A manifest frozen with the holdout still reads as fully covered without it."""
    pytest.importorskip("xgboost")
    from crosswalk.evaluation.report import freeze_manifest

    _fast(monkeypatch)
    monkeypatch.chdir(tmp_path)
    freeze_manifest(labels_dir, "seg", include_holdout=True)
    out = tmp_path / "out"
    result = CliRunner().invoke(
        app, ["eval", "--scheme", "seg", "--labels", str(labels_dir), "-o", str(out)]
    )
    assert result.exit_code == 0, result.output
    s = _summary(out)
    assert s["manifest_version"] == 1
    assert s["manifest_coverage"] == {"pairs_in_manifest": 1.0, "manifest_pairs_present": 1.0}


# --- eval --model ---------------------------------------------------------------


@pytest.fixture
def model_path(labels_dir, tmp_path):
    pytest.importorskip("xgboost")
    from crosswalk.matching.ml import MLMatcher

    matcher = MLMatcher()
    # The shipped recipe: the holdout is in the split (train() leaves it out by default).
    matcher.train(
        labels_dir=str(labels_dir),
        test_size=0.5,
        seed=3,
        n_estimators=5,
        max_depth=2,
        exclude_holdout=False,
    )
    path = tmp_path / "model.joblib"
    matcher.save_model(str(path))
    return path


def _model_test_datasets(output: str) -> set[str]:
    return {ds for ds in (*DEV, HELD) if f"  {ds}: production" in output}


def test_eval_model_drops_holdout_rows_by_default(labels_dir, model_path, tmp_path):
    out = tmp_path / "out"
    base = ["eval", "--model", str(model_path), "--labels", str(labels_dir)]
    result = CliRunner().invoke(app, [*base, "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert "Left out the current holdout" in result.output
    assert HELD not in _model_test_datasets(result.output)
    row = pd.read_csv(out / "ml_eval_results_v2.csv").iloc[0]
    assert "current holdout excluded" in row["n_train"]

    refused = CliRunner().invoke(app, [*base, "-d", HELD, "--skip-save"])
    assert refused.exit_code == 1 and "--include-holdout" in refused.output

    included = CliRunner().invoke(app, [*base, "--include-holdout", "--skip-save"])
    assert included.exit_code == 0, included.output
    assert "WARNING: --include-holdout" in included.output
    assert HELD in _model_test_datasets(included.output)


def test_eval_model_refuses_a_new_dataset_in_a_holdout_city(labels_dir, model_path):
    _write_dataset(labels_dir, "co_bogota_sidewalks", seed=9)
    base = ["eval", "--model", str(model_path), "--labels", str(labels_dir), "--skip-save"]
    refused = CliRunner().invoke(app, base)
    assert refused.exit_code == 1 and "co_bogota_sidewalks" in refused.output
