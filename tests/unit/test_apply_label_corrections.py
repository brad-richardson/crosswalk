"""scripts/apply_label_corrections.py: verdict-only corrections, refusals, rerun no-op."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from crosswalk.labeling.label_store import LabelStore

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "apply_label_corrections.py"
_spec = importlib.util.spec_from_file_location("apply_label_corrections", _SCRIPT)
alc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = alc
_spec.loader.exec_module(alc)

DATASET = "xx_test_roads"
HEADER = (
    "gers_id,target_id,label,labeler,labeled_at,session_id,original_decision,"
    "original_confidence,ref_start_pct,ref_end_pct,target_start_pct,target_end_pct,"
    "is_subsegment,ref_data_version,target_data_version\n"
)
ROWS = [
    "r1,t1,match,brad,2026-01-01T00:00:00+00:00,aaaa1111,review,0.5,0.0,1.0,0.25,1.0,True,,\n",
    "r2,t2,no_match,brad,2026-01-01T00:00:01+00:00,aaaa1111,review,0.5,0.0,1.0,0.0,1.0,False,,\n",
    "r3,t3,match,brad,2026-01-01T00:00:02+00:00,aaaa1111,review,0.5,0.1,0.9,0.0,1.0,True,,\n",
]


def _labels(tmp_path: Path) -> Path:
    path = tmp_path / "labels" / "human" / f"dataset={DATASET}" / "data.csv"
    path.parent.mkdir(parents=True)
    path.write_text(HEADER + "".join(ROWS))
    return path


def _ledger(tmp_path: Path, **overrides) -> Path:
    row = {
        "label_id": alc.label_id(DATASET, "r1", "t1"),
        "dataset": DATASET,
        "gers_id": "r1",
        "target_id": "t1",
        "old_label": "match",
        "new_label": "no_match",
        "labeler": "brad",
        "session_id": "label-audit-2026-12-10-pass1",
    }
    row.update(overrides)
    path = tmp_path / "ledger.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    return path


def _run(ledger: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["x", str(ledger), "--labels-dir", str(tmp_path / "labels")])
    alc.main()


def test_corrects_only_the_verdict_and_keeps_other_rows_byte_for_byte(tmp_path, monkeypatch):
    path = _labels(tmp_path)
    _run(_ledger(tmp_path), tmp_path, monkeypatch)

    lines = path.read_text().splitlines(keepends=True)
    assert lines[0] == HEADER
    assert lines[2:] == ROWS[1:]  # untouched rows keep their text, "1.0" included
    row = LabelStore(DATASET, labels_dir=tmp_path / "labels").df.iloc[0]
    assert (row["label"], row["labeler"], row["session_id"]) == (
        "no_match",
        "brad",
        "label-audit-2026-12-10-pass1",
    )
    assert row["labeled_at"] != "2026-01-01T00:00:00+00:00"
    assert (row["ref_start_pct"], row["ref_end_pct"]) == (0.0, 1.0)
    assert (row["target_start_pct"], row["target_end_pct"]) == (0.25, 1.0)
    assert row["original_decision"] == "review"
    assert not (path.with_suffix(".csv.bak")).exists()

    after = path.read_text()
    _run(_ledger(tmp_path), tmp_path, monkeypatch)  # rerun: already applied
    assert path.read_text() == after


@pytest.mark.parametrize(
    "overrides",
    [
        {"old_label": "no_match"},  # stored verdict differs
        {"label_id": "000000000000"},  # id doesn't match the pair
        {"gers_id": "missing", "label_id": alc.label_id(DATASET, "missing", "t1")},
    ],
)
def test_refuses_and_changes_nothing(tmp_path, monkeypatch, overrides):
    path = _labels(tmp_path)
    with pytest.raises(SystemExit):
        _run(_ledger(tmp_path, **overrides), tmp_path, monkeypatch)
    assert path.read_text() == HEADER + "".join(ROWS)


def test_refuses_a_pair_with_two_rows(tmp_path, monkeypatch):
    path = _labels(tmp_path)
    path.write_text(HEADER + "".join(ROWS) + ROWS[0])
    with pytest.raises(SystemExit, match="2 rows"):
        _run(_ledger(tmp_path), tmp_path, monkeypatch)
    assert path.read_text() == HEADER + "".join(ROWS) + ROWS[0]


def test_refuses_a_ledger_that_lists_a_pair_twice(tmp_path, monkeypatch):
    path = _labels(tmp_path)
    ledger = _ledger(tmp_path)
    ledger.write_text(ledger.read_text() + ledger.read_text().splitlines()[1] + "\n")
    with pytest.raises(SystemExit, match="twice"):
        _run(ledger, tmp_path, monkeypatch)
    assert path.read_text() == HEADER + "".join(ROWS)


def test_refuses_a_row_corrected_under_another_session(tmp_path, monkeypatch):
    path = _labels(tmp_path)
    _run(_ledger(tmp_path), tmp_path, monkeypatch)
    after = path.read_text()
    with pytest.raises(SystemExit, match="stored no_match"):
        _run(_ledger(tmp_path, session_id="another-review"), tmp_path, monkeypatch)
    assert path.read_text() == after


def test_rolls_back_a_dataset_when_a_check_fails(tmp_path, monkeypatch):
    path = _labels(tmp_path)
    monkeypatch.setattr(alc, "_same", lambda a, b: False)  # every row looks changed
    with pytest.raises(SystemExit, match="changed outside"):
        _run(_ledger(tmp_path), tmp_path, monkeypatch)
    assert path.read_text() == HEADER + "".join(ROWS)
    assert not path.with_suffix(".csv.bak").exists()


def test_refuses_a_holdout_dataset(tmp_path, monkeypatch, v1_holdout_current):
    _labels(tmp_path)
    ledger = _ledger(
        tmp_path,
        dataset="jp_sapporo_roads",
        label_id=alc.label_id("jp_sapporo_roads", "r1", "t1"),
    )
    with pytest.raises(SystemExit, match="holdout or reserved"):
        _run(ledger, tmp_path, monkeypatch)


def test_update_label_keeps_session_id_unless_given(tmp_path):
    _labels(tmp_path)
    store = LabelStore(DATASET, labels_dir=tmp_path / "labels")
    store.update_label("r2", "t2", "match", "brad")
    assert store.df.iloc[1]["session_id"] == "aaaa1111"
    store.update_label("r2", "t2", "no_match", "brad", session_id="audit_x")
    assert LabelStore(DATASET, labels_dir=tmp_path / "labels").df.iloc[1]["session_id"] == (
        "audit_x"
    )


def test_ledger_labeled_at_is_kept(tmp_path, monkeypatch):
    path = _labels(tmp_path)
    _run(_ledger(tmp_path, labeled_at="2026-12-07T22:47:42.481000+00:00"), tmp_path, monkeypatch)
    row = LabelStore(DATASET, labels_dir=tmp_path / "labels").df.iloc[0]
    assert (row["label"], row["labeled_at"]) == ("no_match", "2026-12-07T22:47:42.481000+00:00")
    assert path.read_text().splitlines(keepends=True)[2:] == ROWS[1:]


@pytest.mark.parametrize("stamp", ["yesterday", "2026-12-07T22:47:42", "Dec 7 2026 10pm UTC"])
def test_refuses_a_labeled_at_without_a_zone(tmp_path, monkeypatch, stamp):
    path = _labels(tmp_path)
    with pytest.raises(SystemExit, match="labeled_at"):
        _run(_ledger(tmp_path, labeled_at=stamp), tmp_path, monkeypatch)
    assert path.read_text() == HEADER + "".join(ROWS)


def test_refuses_a_ledger_whose_labeled_at_differs_from_an_applied_row(tmp_path, monkeypatch):
    path = _labels(tmp_path)
    _run(_ledger(tmp_path, labeled_at="2026-12-07T22:47:42.481000+00:00"), tmp_path, monkeypatch)
    after = path.read_text()
    with pytest.raises(SystemExit, match="stored no_match"):
        _run(_ledger(tmp_path, labeled_at="2026-12-07T23:00:00+00:00"), tmp_path, monkeypatch)
    assert path.read_text() == after
