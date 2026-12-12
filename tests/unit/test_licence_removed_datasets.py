"""Datasets removed from the repo for licence reasons stay removed (Brad, 2026-12-12).

Tokyo (MLIT terms: non-commercial, no redistribution of copies) and Mumbai (no licence) were
taken out of the repo on 2026-12-12: labels, features, votes, stitching labels, correction
ledger rows, migration rows, dataset and region config, the frozen fold manifest and the tile
pin. ``datasets/licenses.toml`` marks them ``status = "excluded"``. Git history still holds
the old files.

What may still name them: the snapshot manifests (``labels/snapshots/``, which list S0's and
S1's files until a self-contained snapshot replaces S1), the migration summary's per-dataset
digest (``null`` now), the licence registry, and research and docs records.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from crosswalk.evaluation.regions import load_regions
from crosswalk.factory.licenses import LicenseRegistry

REPO = Path(__file__).parents[2]
LABELS = REPO / "labels"
#: Dataset -> the prefix of its target ids.
REMOVED = {"jp_tokyo_emergency_roads": "jp_tokyo_", "in_mumbai_streets": "mum_street_"}


def test_the_registry_lists_exactly_the_removed_datasets():
    registry = LicenseRegistry.load()
    assert registry.excluded_datasets() == frozenset(REMOVED)
    for name in REMOVED:
        assert not registry.decision(name).approved


def test_no_label_partition_config_or_region_is_left():
    for name in REMOVED:
        assert not list(LABELS.glob(f"*/dataset={name}")), name
        assert not (REPO / "datasets" / f"{name}.yaml").exists()
        assert not (REPO / "datasets" / f"{name}.json").exists()
        assert name not in load_regions()
    pin = json.loads((REPO / "tests" / "unit" / "tile_split_pin.json").read_text())
    assert not set(pin["city_of"]) & set(REMOVED)


def test_no_label_text_file_names_them():
    """Every CSV and JSON under labels/ except the snapshot manifests is free of them."""
    if not LABELS.is_dir():
        pytest.skip("no labels in this checkout")
    needles = [*REMOVED, *REMOVED.values()]
    hits = []
    for path in sorted(LABELS.rglob("*")):
        if path.suffix not in {".csv", ".json", ".md"} or "snapshots" in path.parts:
            continue
        if path.relative_to(LABELS).as_posix() == "migrations/S1.json":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hits += [f"{path.relative_to(REPO)}: {n}" for n in needles if n in text]
    assert not hits


def test_migration_and_fold_manifest_hold_no_rows():
    summary = json.loads((LABELS / "migrations" / "S1.json").read_text())
    for name in REMOVED:
        assert summary["pairs_sha256"].get(name) is None
    table = LABELS / "migrations" / "S1.parquet"
    if table.read_bytes()[:4] == b"PAR1":  # not an LFS pointer
        datasets = set(pd.read_parquet(table, columns=["dataset"])["dataset"])
        assert not datasets & set(REMOVED)
    for manifest in sorted((REPO / "eval" / "manifests").glob("*.json")):
        keys = json.loads(manifest.read_text())["assignments"]
        assert not {k.split("\t", 1)[0] for k in keys} & set(REMOVED), manifest.name
    unscored = pd.read_csv(
        REPO / "src" / "crosswalk" / "evaluation" / "unscored_test_pairs.csv", dtype=str
    )
    assert not set(unscored["dataset"]) & set(REMOVED)
