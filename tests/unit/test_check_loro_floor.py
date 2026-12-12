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


def _write_run(output: Path, labels: list[int], probs: list[float], *, f1: float, **summary):
    run = output / "harness" / "20261212T000000Z_loro_spark"
    run.mkdir(parents=True)
    pd.DataFrame(
        {"dataset": ["xx_a_roads", "xx_b_roads"] * (len(labels) // 2), "label": labels, "p": probs}
    ).to_parquet(run / "oof.parquet", index=False)
    payload = {
        "scheme": "loro",
        "feature_set": "spark",
        "first_seed": 42,
        "n_seeds": 1,
        "labels_sha256": "abc",
        "feature_version": "2026-12-10.3",
        "osm_training_rows": 100,
        "xgb_params": PARAMS,
        "source_commit": "deadbeef",
        "n_unscored": 0,
        "n_datasets": 2,
        "n_regions": 2,
        "pooled": {"f1": f1},
        **summary,
    }
    (run / "summary.json").write_text(json.dumps(payload))


def _main(monkeypatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["check_loro_floor.py", *map(str, args)])
    return clf.main()


@pytest.fixture
def baseline(tmp_path, monkeypatch):
    """A baseline with 2 wrong matches, F1 0.8, margin +1 wrong / -0.05 F1."""
    out = tmp_path / "base_run"
    # 4 no-match rows, 2 scored >= 0.5 (wrong); 4 match rows, 1 scored < 0.5 (missed).
    _write_run(out, [0, 0, 0, 0, 1, 1, 1, 1], [0.9, 0.6, 0.1, 0.2, 0.9, 0.8, 0.7, 0.3], f1=0.8)
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"margin": {"wrong_max_increase": 1, "f1_max_drop": 0.05}}))
    assert _main(monkeypatch, "--output", out, "--baseline", path, "--write") == 0
    return path


def test_write_records_counts_and_keeps_margin(baseline):
    base = json.loads(baseline.read_text())
    assert (base["wrong"], base["missed"], base["n_labels"]) == (2, 1, 8)
    assert base["wrong_by_dataset"] == {"xx_a_roads": 1, "xx_b_roads": 1}
    assert base["margin"] == {"wrong_max_increase": 1, "f1_max_drop": 0.05}
    assert base["labels_sha256"] == "abc"


def test_within_margin_passes(tmp_path, monkeypatch, baseline):
    # One more wrong match (3 = 2 + 1) and F1 at the limit: still a pass.
    out = tmp_path / "run"
    _write_run(out, [0, 0, 0, 0, 1, 1, 1, 1], [0.9, 0.6, 0.7, 0.2, 0.9, 0.8, 0.7, 0.3], f1=0.75)
    assert _main(monkeypatch, "--output", out, "--baseline", baseline) == 0


def test_more_wrong_matches_fail(tmp_path, monkeypatch, baseline, capsys):
    out = tmp_path / "run"
    _write_run(out, [0, 0, 0, 0, 1, 1, 1, 1], [0.9, 0.6, 0.7, 0.8, 0.9, 0.8, 0.7, 0.3], f1=0.8)
    assert _main(monkeypatch, "--output", out, "--baseline", baseline) == 1
    assert "wrong matches 4 > 3" in capsys.readouterr().out


def test_f1_drop_fails_but_more_misses_alone_do_not(tmp_path, monkeypatch, baseline):
    low_f1 = tmp_path / "low_f1"
    _write_run(low_f1, [0, 0, 0, 0, 1, 1, 1, 1], [0.9, 0.6, 0.1, 0.2, 0.9, 0.1, 0.1, 0.3], f1=0.7)
    assert _main(monkeypatch, "--output", low_f1, "--baseline", baseline) == 1
    # Misses aren't gated on their own: 3 missed with F1 inside the margin passes.
    misses = tmp_path / "misses"
    _write_run(misses, [0, 0, 0, 0, 1, 1, 1, 1], [0.9, 0.6, 0.1, 0.2, 0.9, 0.1, 0.1, 0.3], f1=0.76)
    assert _main(monkeypatch, "--output", misses, "--baseline", baseline) == 0


@pytest.mark.parametrize(
    "change",
    [
        {"labels_sha256": "other"},
        {"feature_version": "2027-01-01.1"},
        {"osm_training_rows": 99},
        {"xgb_params": {**PARAMS, "max_depth": 6}},
        {"n_unscored": 3},
    ],
)
def test_changed_inputs_make_the_baseline_stale(tmp_path, monkeypatch, baseline, capsys, change):
    # Same numbers as the baseline: stale wins over a pass, so labels can't drift unpinned.
    out = tmp_path / "run"
    _write_run(
        out, [0, 0, 0, 0, 1, 1, 1, 1], [0.9, 0.6, 0.1, 0.2, 0.9, 0.8, 0.7, 0.3], f1=0.8, **change
    )
    assert _main(monkeypatch, "--output", out, "--baseline", baseline) == 2
    assert "Baseline is stale" in capsys.readouterr().out


def test_newest_run_is_read(tmp_path):
    for stamp in ("20261201T000000Z", "20261212T000000Z"):
        (tmp_path / "harness" / f"{stamp}_loro_spark").mkdir(parents=True)
    (tmp_path / "harness" / "20261230T000000Z_lodo_spark").mkdir()
    assert clf.latest_run(tmp_path).name == "20261212T000000Z_loro_spark"
