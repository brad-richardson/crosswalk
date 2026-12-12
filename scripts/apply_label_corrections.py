"""Apply a ledger of human pair-label corrections to ``labels/human``.

A correction changes an existing label's verdict and nothing else. Each ledger row names one
pair (``dataset``, ``gers_id``, ``target_id``) and its ``label_id`` (the first 12 hex digits of
sha1 of ``dataset\\tgers_id\\ttarget_id``), the verdict it had (``old_label``) and the one it
gets (``new_label``), the ``labeler`` and the ``session_id`` that records where the
correction came from (for example ``label-audit-2026-12-10-pass1``). An optional
``labeled_at`` column gives the time of a decision made before the ledger is applied (a
review recorded earlier); without it the row is stamped with the time it is applied. The
previous labeler,
timestamp and session id are kept in the ledger, which stays in ``labels/corrections/``
as the record of the change.

The change goes through ``LabelStore.update_label``: label, labeler, labeled_at and
session_id change; ids, the aligned stretch (``*_pct``), the original decision and the stored
geometry and features do not. ``LabelStore.save`` rewrites the number format of the whole
file (``1.0`` becomes ``1``), so the script then keeps every other row byte for byte, after
checking that its values are unchanged, and the diff shows only the corrected rows. Those
rows keep their values but take the new number format.

The script refuses, and changes nothing, if a label id doesn't match its pair, a pair doesn't
resolve to exactly one row, a stored verdict isn't ``old_label``, a ``labeled_at`` isn't an
ISO timestamp with a time zone, or a dataset is in the
current holdout, in a holdout city or reserved for the next one. A row already corrected with the same
session id is skipped, so a rerun is a no-op.

    uv run python scripts/apply_label_corrections.py labels/corrections/2026-12-10_audit.csv
"""

from __future__ import annotations

import argparse
import hashlib
import io
from datetime import datetime
from pathlib import Path

import pandas as pd

from crosswalk.evaluation import holdout
from crosswalk.evaluation.holdout import holdout_city_overlap
from crosswalk.labeling.label_store import LabelStore

CHANGED_COLUMNS = ("label", "labeler", "labeled_at", "session_id")
LEDGER_COLUMNS = (
    "label_id",
    "dataset",
    "gers_id",
    "target_id",
    "old_label",
    "new_label",
    "labeler",
    "session_id",
)


def label_id(dataset: str, gers_id: str, target_id: str) -> str:
    return hashlib.sha1(f"{dataset}\t{gers_id}\t{target_id}".encode()).hexdigest()[:12]


def _labeled_at(row: pd.Series) -> str | None:
    """The ledger's decision time for this row, or None to stamp the time of applying."""
    return row.get("labeled_at") or None


def _valid_timestamp(text: str) -> bool:
    try:
        return datetime.fromisoformat(text).tzinfo is not None
    except ValueError:
        return False


def _read(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)


def _plan(ledger: pd.DataFrame, labels_dir: Path) -> dict[str, list[tuple[int, pd.Series]]]:
    """Check every ledger row; return dataset -> [(row index, ledger row)] still to apply."""
    problems: list[str] = []
    todo: dict[str, list[tuple[int, pd.Series]]] = {}
    if ledger.duplicated(["dataset", "gers_id", "target_id"]).any():
        problems.append("ledger lists a pair twice")
    in_holdout_city = holdout_city_overlap(ledger["dataset"].unique())
    for dataset, rows in ledger.groupby("dataset", sort=True):
        # Looked up when run, so v1_read_holdout() and a later promotion apply.
        withheld = holdout.HOLDOUT_DATASETS | holdout.RESERVED_HOLDOUT_DATASETS
        if dataset in withheld or dataset in in_holdout_city:
            problems.append(f"{dataset}: holdout or reserved dataset, or in a holdout city")
            continue
        path = labels_dir / "human" / f"dataset={dataset}" / "data.csv"
        text = path.read_text(encoding="utf-8")
        stored = _read(text)
        if len(text.splitlines()) != len(stored) + 1:
            problems.append(f"{dataset}: a quoted field spans lines; can't keep rows byte for byte")
            continue
        for _, row in rows.iterrows():
            lid = label_id(dataset, row["gers_id"], row["target_id"])
            if lid != row["label_id"]:
                problems.append(f"{row['label_id']}: label id is {lid} for this pair")
                continue
            if _labeled_at(row) is not None and not _valid_timestamp(row["labeled_at"]):
                problems.append(f"{lid}: labeled_at {row['labeled_at']!r} isn't ISO with a zone")
                continue
            hits = stored.index[
                (stored["gers_id"] == row["gers_id"]) & (stored["target_id"] == row["target_id"])
            ]
            if len(hits) != 1:
                problems.append(f"{lid}: {len(hits)} rows in {dataset}")
                continue
            current = stored.loc[hits[0]]
            if (
                current["label"] == row["new_label"]
                and current["session_id"] == row["session_id"]
                and _labeled_at(row) in (None, current["labeled_at"])
            ):
                continue  # already applied
            if current["label"] != row["old_label"]:
                problems.append(f"{lid}: stored {current['label']}, ledger says {row['old_label']}")
                continue
            todo.setdefault(dataset, []).append((int(hits[0]), row))
    if problems:
        raise SystemExit("Refusing; nothing changed:\n  " + "\n  ".join(problems))
    return todo


def _apply_dataset(dataset: str, rows: list[tuple[int, pd.Series]], labels_dir: Path) -> None:
    path = labels_dir / "human" / f"dataset={dataset}" / "data.csv"
    backup = path.with_suffix(".csv.bak")
    had_backup = backup.exists()
    before_text = path.read_text(encoding="utf-8")
    before_lines = before_text.splitlines(keepends=True)
    before = _read(before_text)

    try:
        _update(dataset, rows, labels_dir, before, before_lines)
    except BaseException:
        path.write_text(before_text, encoding="utf-8")  # leave the file as it was
        raise
    finally:
        if not had_backup:
            backup.unlink(missing_ok=True)


def _update(
    dataset: str,
    rows: list[tuple[int, pd.Series]],
    labels_dir: Path,
    before: pd.DataFrame,
    before_lines: list[str],
) -> None:
    path = labels_dir / "human" / f"dataset={dataset}" / "data.csv"
    store = LabelStore(dataset, labels_dir=labels_dir)
    for _, row in rows:
        if not store.update_label(
            row["gers_id"],
            row["target_id"],
            row["new_label"],
            row["labeler"],
            session_id=row["session_id"],
            labeled_at=_labeled_at(row),
        ):
            raise SystemExit(f"{dataset}: {row['label_id']} not found by LabelStore")

    after_lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    after = _read("".join(after_lines))
    if len(after_lines) != len(before_lines) or list(after.columns) != list(before.columns):
        raise SystemExit(f"{dataset}: LabelStore changed the row count or the columns")
    changed = {i for i, _ in rows}
    other = [c for c in before.columns if c not in CHANGED_COLUMNS]
    for i in range(len(before)):
        columns = other if i in changed else list(before.columns)
        if not all(
            _same(a, b) for a, b in zip(before.loc[i, columns], after.loc[i, columns], strict=True)
        ):
            raise SystemExit(f"{dataset}: row {i} changed outside {CHANGED_COLUMNS}")
    for i, row in rows:
        got = [after.loc[i, c] for c in ("label", "labeler", "session_id")]
        if got != [row["new_label"], row["labeler"], row["session_id"]]:
            raise SystemExit(f"{dataset}: {row['label_id']} was not corrected")
        if _labeled_at(row) is not None and after.loc[i, "labeled_at"] != row["labeled_at"]:
            raise SystemExit(f"{dataset}: {row['label_id']} didn't take the ledger's labeled_at")
        ids = ["gers_id", "target_id"]
        if list(before.loc[i, ids]) != list(after.loc[i, ids]):
            raise SystemExit(f"{dataset}: row {i} ids changed")
    # Keep the header and every uncorrected row as they were on disk.
    kept = [before_lines[0]] + [
        after_lines[i + 1] if i in changed else before_lines[i + 1] for i in range(len(before))
    ]
    path.write_text("".join(kept), encoding="utf-8")


def _same(a: str, b: str) -> bool:
    """Equal as text, or as numbers (``1.0`` and ``1``)."""
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except ValueError:
        return a.lower() == b.lower()  # True / true


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--labels-dir", type=Path, default=Path("labels"))
    args = parser.parse_args()

    ledger = pd.read_csv(args.ledger, dtype=str, keep_default_na=False)
    missing = [c for c in LEDGER_COLUMNS if c not in ledger.columns]
    if missing:
        raise SystemExit(f"ledger lacks columns {missing}")
    todo = _plan(ledger, args.labels_dir)
    for dataset, rows in sorted(todo.items()):
        _apply_dataset(dataset, rows, args.labels_dir)
        print(f"{dataset}: {len(rows)} corrected")
    print(f"{sum(map(len, todo.values()))} corrected, {len(ledger)} in the ledger")


if __name__ == "__main__":
    main()
