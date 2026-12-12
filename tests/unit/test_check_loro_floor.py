"""scripts/check_loro_floor.py: pass, regression and stale baseline, on tiny fake runs."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_loro_floor.py"
_spec = importlib.util.spec_from_file_location("check_loro_floor", _SCRIPT)
clf = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = clf
_spec.loader.exec_module(clf)

PARAMS = {"n_estimators": 168, "max_depth": 9}
LABELS = [0, 0, 0, 0, 1, 1, 1, 1]
# 2 of 4 no-match rows score >= 0.5 (wrong); 1 of 4 match rows scores < 0.5 (missed).
BASE_P = [0.9, 0.6, 0.1, 0.2, 0.9, 0.8, 0.7, 0.3]


def _write_run(output: Path, probs: list[float], *, f1: float, stamp="20261212T000000Z", **kw):
    run = output / "harness" / f"{stamp}_loro_spark"
    run.mkdir(parents=True)
    pd.DataFrame(
        {"dataset": ["xx_a_roads", "xx_b_roads"] * (len(LABELS) // 2), "label": LABELS, "p": probs}
    ).to_parquet(run / "oof.parquet", index=False)
    payload = {
        "scheme": "loro",
        "feature_set": "spark",
        "first_seed": 42,
        "n_seeds": 1,
        "labels_sha256": "labels",
        "features_sha256": "features",
        "osm_rows_sha256": "osm",
        "regions_sha256": "regions",
        "feature_list_sha256": "names",
        "feature_version": "2026-12-10.3",
        "osm_training_rows": 100,
        "xgboost_version": "3.2.0",
        "numpy_version": "2.3.0",
        "platform": clf.CI_PLATFORM,
        "xgb_params": PARAMS,
        "source_commit": "deadbeef",
        "tracked_dirty": False,
        "n_unscored": 0,
        "n_datasets": 2,
        "n_regions": 2,
        "pooled": {"f1": f1},
        **kw,
    }
    (run / "summary.json").write_text(json.dumps(payload))
    return output


def _main(monkeypatch, *args) -> int:
    monkeypatch.setattr(sys, "argv", ["check_loro_floor.py", *map(str, args)])
    return clf.main()


@pytest.fixture
def baseline(tmp_path, monkeypatch):
    """A baseline with 2 wrong matches, F1 0.8, margin +1 wrong / -0.05 F1."""
    out = _write_run(tmp_path / "base_run", BASE_P, f1=0.8)
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"margin": {"wrong_max_increase": 1, "f1_max_drop": 0.05}}))
    assert _main(monkeypatch, "--output", out, "--baseline", path, "--write") == 0
    return path


def _check(tmp_path, monkeypatch, baseline, probs=BASE_P, *, f1=0.8, **kw) -> int:
    out = _write_run(tmp_path / "run", probs, f1=f1, **kw)
    return _main(monkeypatch, "--output", out, "--baseline", baseline)


def test_write_records_counts_and_keeps_margin(baseline):
    base = json.loads(baseline.read_text())
    assert (base["wrong"], base["missed"], base["n_labels"]) == (2, 1, 8)
    assert base["wrong_by_dataset"] == {"xx_a_roads": 1, "xx_b_roads": 1}
    assert base["margin"] == {"wrong_max_increase": 1, "f1_max_drop": 0.05}
    assert all(base[k] is not None for k in clf.PINNED)


def test_first_write_uses_the_default_margin(tmp_path, monkeypatch):
    out = _write_run(tmp_path / "run", BASE_P, f1=0.8)
    path = tmp_path / "new" / "baseline.json"
    assert _main(monkeypatch, "--output", out, "--baseline", path, "--write") == 0
    assert json.loads(path.read_text())["margin"] == clf.DEFAULT_MARGIN


@pytest.mark.parametrize(
    "change",
    [
        {"tracked_dirty": True},
        {"tracked_dirty": None},
        {"platform": "Darwin-arm64"},
        {"features_sha256": None},
        {"n_unscored": 2},
        {"pooled": {"f1": float("nan")}},
    ],
)
def test_write_refuses_runs_ci_would_not_reproduce(tmp_path, monkeypatch, capsys, change):
    out = _write_run(tmp_path / "run", BASE_P, f1=0.8, **change)
    path = tmp_path / "baseline.json"
    assert _main(monkeypatch, "--output", out, "--baseline", path, "--write") == 1
    assert not path.exists()
    assert "Refusing" in capsys.readouterr().out


def test_within_margin_passes(tmp_path, monkeypatch, baseline):
    # One more wrong match (3 = 2 + 1) and F1 exactly at the limit: still a pass.
    probs = [0.9, 0.6, 0.7, 0.2, 0.9, 0.8, 0.7, 0.3]
    assert _check(tmp_path, monkeypatch, baseline, probs, f1=0.8 - 0.05) == 0


def test_more_wrong_matches_fail(tmp_path, monkeypatch, baseline, capsys):
    probs = [0.9, 0.6, 0.7, 0.8, 0.9, 0.8, 0.7, 0.3]
    assert _check(tmp_path, monkeypatch, baseline, probs) == 1
    assert "wrong matches 4 > 3" in capsys.readouterr().out


def test_f1_is_compared_unrounded(tmp_path, monkeypatch, baseline):
    # 0.74996 would round to 0.7500, the limit, but is below it.
    assert _check(tmp_path, monkeypatch, baseline, f1=0.74996) == 1


def test_non_finite_f1_fails(tmp_path, monkeypatch, baseline, capsys):
    assert _check(tmp_path, monkeypatch, baseline, f1=float("nan")) == 1
    assert "F1 is nan" in capsys.readouterr().out


def test_more_misses_alone_do_not_fail(tmp_path, monkeypatch, baseline):
    probs = [0.9, 0.6, 0.1, 0.2, 0.9, 0.1, 0.1, 0.3]  # 3 missed, wrong unchanged
    assert _check(tmp_path, monkeypatch, baseline, probs, f1=0.76) == 0


def test_f1_drop_fails(tmp_path, monkeypatch, baseline):
    probs = [0.9, 0.6, 0.1, 0.2, 0.9, 0.1, 0.1, 0.3]
    assert _check(tmp_path, monkeypatch, baseline, probs, f1=0.7) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"scheme": "locity"},
        {"feature_set": "full"},
        {"first_seed": 0},
        {"n_seeds": 3},
        {"labels_sha256": "other"},
        {"features_sha256": "rebackfilled"},
        {"osm_rows_sha256": "same count, other rows"},
        {"regions_sha256": "moved"},
        {"feature_list_sha256": "37 features"},
        {"feature_version": "2027-01-01.1"},
        {"osm_training_rows": 99},
        {"xgboost_version": "3.2.1"},
        {"numpy_version": "2.4.0"},
        {"platform": "Linux-aarch64"},
        {"xgb_params": {**PARAMS, "max_depth": 6}},
        {"n_unscored": 3},
    ],
)
def test_changed_inputs_make_the_baseline_stale(tmp_path, monkeypatch, baseline, capsys, change):
    # Same numbers as the baseline: stale wins over a pass, so inputs can't drift unpinned.
    assert _check(tmp_path, monkeypatch, baseline, **change) == 2
    out = capsys.readouterr().out
    assert "Baseline is stale" in out
    assert "Against the old limits: within the margin" in out


def test_stale_run_says_it_breaks_the_old_limits(tmp_path, monkeypatch, baseline, capsys):
    probs = [0.9, 0.6, 0.7, 0.8, 0.9, 0.8, 0.7, 0.3]
    assert _check(tmp_path, monkeypatch, baseline, probs, labels_sha256="relabelled") == 2
    assert "Against the old limits: FAIL** (wrong matches 4 > 3)" in capsys.readouterr().out


def test_baseline_without_a_new_field_is_stale(tmp_path, monkeypatch, baseline):
    base = json.loads(baseline.read_text())
    del base["features_sha256"]
    baseline.write_text(json.dumps(base))
    assert _check(tmp_path, monkeypatch, baseline) == 2


def test_missing_baseline_fails(tmp_path, monkeypatch):
    out = _write_run(tmp_path / "run", BASE_P, f1=0.8)
    with pytest.raises(SystemExit, match="No baseline"):
        _main(monkeypatch, "--output", out, "--baseline", tmp_path / "absent.json")


def test_missing_run_fails(tmp_path, monkeypatch, baseline):
    (tmp_path / "empty" / "harness").mkdir(parents=True)
    with pytest.raises(SystemExit, match="No loro/spark run"):
        _main(monkeypatch, "--output", tmp_path / "empty", "--baseline", baseline)


def test_newest_run_is_read(tmp_path):
    for stamp in ("20261201T000000Z", "20261212T000000Z"):
        (tmp_path / "harness" / f"{stamp}_loro_spark").mkdir(parents=True)
    (tmp_path / "harness" / "20261230T000000Z_lodo_spark").mkdir()
    assert clf.latest_run(tmp_path).name == "20261212T000000Z_loro_spark"
