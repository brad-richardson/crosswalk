"""Label migration onto a snapshot (docs/FEATURE_STUDY.md step 4)."""

import json

import geopandas as gpd
import pandas as pd
import pytest
from click import unstyle
from shapely import affinity
from shapely.geometry import LineString
from typer.testing import CliRunner

from crosswalk.cli import app
from crosswalk.labeling.data_store import DataStore
from crosswalk.labeling.migration import migrate_labels, migration_path, write_migration
from crosswalk.labeling.snapshot import build_snapshot

from .test_snapshot import (
    DATASET,
    LINE_A,
    LINE_A_OFF,
    LINE_FAR,
    REF_ID,
    TARGET_ID,
    _write_fixture,
)

runner = CliRunner()

QUIET = {"log": lambda *_: None}


def _edit_parquet(path, fn):
    gdf = gpd.read_parquet(path)
    gdf = fn(gdf)
    gdf.to_parquet(path)


def _ref_path(data_dir):
    return data_dir / f"{DATASET}_overture_segments_v1.0.parquet"


def _target_path(data_dir):
    return data_dir / f"{DATASET}_v1.0.parquet"


def _rename(gdf, old, new):
    gdf = gdf.copy()
    gdf.loc[gdf["id"] == old, "id"] = new
    return gdf


def _snapshot(tmp_path, data_dir, labels_dir, name="snap"):
    out = tmp_path / name
    build_snapshot("S9", data_dir, data_dir, labels_dir, out, **QUIET)
    return out


def _migrate(snap, labels_dir):
    table, summary = migrate_labels(snap, labels_dir, **QUIET)
    write_migration(table, summary, labels_dir)
    return table.set_index(["gers_id", "target_id"])


def _features(labels_dir, snap):
    result = runner.invoke(
        app, ["backfill", "-l", str(labels_dir), "-D", DATASET, "--snapshot", str(snap)]
    )
    assert result.exit_code == 0, result.output
    path = labels_dir / f"features/dataset={DATASET}/data.parquet"
    return (pd.read_parquet(path) if path.exists() else None), unstyle(result.output)


def test_unchanged_pair_carries(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    row = _migrate(snap, labels_dir).loc[(REF_ID, TARGET_ID)]
    assert row["status"] == "carry"
    assert (row["s1_gers_id"], row["s1_target_id"]) == (REF_ID, TARGET_ID)
    df, _ = _features(labels_dir, snap)
    assert list(df["gers_id"]) == [REF_ID]
    marker = json.loads((labels_dir / f"features/dataset={DATASET}/snapshot.json").read_text())
    assert marker["migration_sha256"] is not None and marker["n_parked"] == 0


def test_rekeyed_ref_and_target_are_re_ided_and_keep_the_label_key(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)
    carried, _ = _features(labels_dir, _snapshot(tmp_path, data_dir, labels_dir, "base"))
    _edit_parquet(_ref_path(data_dir), lambda g: _rename(g, REF_ID, "seg-new"))
    _edit_parquet(_target_path(data_dir), lambda g: _rename(g, TARGET_ID, "t-new"))
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    row = _migrate(snap, labels_dir).loc[(REF_ID, TARGET_ID)]
    assert row["status"] == "re_id"
    assert (row["s1_gers_id"], row["s1_target_id"]) == ("seg-new", "t-new")
    df, _ = _features(labels_dir, snap)
    assert list(zip(df["gers_id"], df["target_id"])) == [(REF_ID, TARGET_ID)]
    cols = [c for c in df.columns if c not in ("gers_id", "target_id", "computed_at")]
    pd.testing.assert_frame_equal(
        df[cols].reset_index(drop=True), carried[cols].reset_index(drop=True)
    )


def test_moved_ref_parks_and_gets_no_features(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)

    def move(g):
        g = g.copy()
        g.loc[g["id"] == REF_ID, "geometry"] = affinity.translate(LINE_A, yoff=0.0005)  # ~55 m
        return g

    _edit_parquet(_ref_path(data_dir), move)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    row = _migrate(snap, labels_dir).loc[(REF_ID, TARGET_ID)]
    assert row["status"] == "park" and row["reason"] == "ref_geometry_changed"
    df, out = _features(labels_dir, snap)
    assert df is not None and len(df) == 0
    assert "wrote an empty snapshot partition" in " ".join(out.split())


def test_split_ref_parks_with_full_successor_coverage(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)
    (x0, y0), (x1, y1) = LINE_A.coords
    xm = (x0 + x1) / 2

    def split(g):
        g = g[g["id"] != REF_ID].copy()
        halves = gpd.GeoDataFrame(
            {"id": ["half-1", "half-2"], "class": ["residential"] * 2},
            geometry=[LineString([(x0, y0), (xm, y0)]), LineString([(xm, y0), (x1, y1)])],
            crs=g.crs,
        )
        return pd.concat([g, halves], ignore_index=True)

    _edit_parquet(_ref_path(data_dir), split)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    row = _migrate(snap, labels_dir).loc[(REF_ID, TARGET_ID)]
    assert row["status"] == "park" and row["reason"] == "ref_missing"
    assert row["ref_successor_coverage"] > 0.99


def test_two_identical_successors_are_ambiguous(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)

    def dup(g):
        a = g[g["id"] == REF_ID]
        twins = pd.concat([a.assign(id="twin-1"), a.assign(id="twin-2")])
        return pd.concat([g[g["id"] != REF_ID], twins], ignore_index=True)

    _edit_parquet(_ref_path(data_dir), dup)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    row = _migrate(snap, labels_dir).loc[(REF_ID, TARGET_ID)]
    assert row["status"] == "park" and row["reason"] == "ref_ambiguous"


def test_collision_keeps_the_carried_pair(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)
    # A second stored pair whose (vanished) ref had the same geometry as REF_ID:
    # it would re-id onto the carried pair's key.
    store = DataStore(DATASET, data_dir=labels_dir / "data")
    store.add(
        gers_id="old-ref",
        target_id=TARGET_ID,
        ref_geometry=LINE_A,
        target_geometry=LINE_A_OFF,
        ref_class="residential",
        target_class="residential",
    )
    store.save()
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    table = _migrate(snap, labels_dir)
    assert table.loc[(REF_ID, TARGET_ID), "status"] == "carry"
    assert table.loc[("old-ref", TARGET_ID), "status"] == "park"
    assert table.loc[("old-ref", TARGET_ID), "reason"] == "collision"


def test_migration_for_another_manifest_is_refused(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    _migrate(snap, labels_dir)
    summary_path = migration_path(labels_dir, "S9").with_suffix(".json")
    summary = json.loads(summary_path.read_text())
    summary["manifest_sha256"] = "0" * 64
    summary_path.write_text(json.dumps(summary))
    result = runner.invoke(
        app, ["backfill", "-l", str(labels_dir), "-D", DATASET, "--snapshot", str(snap)]
    )
    assert result.exit_code == 1
    assert "different S9 manifest" in unstyle(result.output)


def test_cli_writes_table_and_summary(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    result = runner.invoke(app, ["snapshot", "migrate", str(snap), "-l", str(labels_dir)])
    assert result.exit_code == 0, result.output
    path = migration_path(labels_dir, "S9")
    assert path.exists() and path.with_suffix(".json").exists()
    assert json.loads(path.with_suffix(".json").read_text())["by_status"] == {"carry": 1}

    partial = runner.invoke(
        app, ["snapshot", "migrate", str(snap), "-l", str(labels_dir), "-D", DATASET]
    )
    assert partial.exit_code == 1


def _add_parallel(g, base_id, offset_deg=0.00001):  # ~1 m north
    twin = g[g["id"] == base_id].assign(id="parallel")
    twin["geometry"] = [affinity.translate(g[g["id"] == base_id].geometry.iloc[0], yoff=offset_deg)]
    return pd.concat([g, twin], ignore_index=True)


def test_near_coincident_parallel_feature_flags_a_carry(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)
    _edit_parquet(_ref_path(data_dir), lambda g: _add_parallel(g, REF_ID))
    row = _migrate(_snapshot(tmp_path, data_dir, labels_dir), labels_dir).loc[(REF_ID, TARGET_ID)]
    assert row["status"] == "carry" and row["ref_near_parallel"]


def test_near_coincident_parallel_feature_blocks_a_re_id(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)

    def rekey_with_twin(g):
        g = _rename(g, REF_ID, "seg-new")
        return _add_parallel(
            g, "seg-new", offset_deg=0.000025
        )  # ~2.8 m: past the 2 m re-id band, inside the 3 m reach

    _edit_parquet(_ref_path(data_dir), rekey_with_twin)
    row = _migrate(_snapshot(tmp_path, data_dir, labels_dir), labels_dir).loc[(REF_ID, TARGET_ID)]
    assert row["status"] == "park" and row["reason"] == "ref_not_unique"


def test_crossing_feature_does_not_count_as_a_twin(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)
    (x0, y0), (x1, _) = LINE_A.coords
    xm = (x0 + x1) / 2

    def rekey_with_crossing(g):
        g = _rename(g, REF_ID, "seg-new")
        cross = g[g["id"] == "seg-new"].assign(id="crossing")
        cross["geometry"] = [LineString([(xm, y0 - 0.0002), (xm, y0 + 0.0002)])]
        return pd.concat([g, cross], ignore_index=True)

    _edit_parquet(_ref_path(data_dir), rekey_with_crossing)
    row = _migrate(_snapshot(tmp_path, data_dir, labels_dir), labels_dir).loc[(REF_ID, TARGET_ID)]
    assert row["status"] == "re_id" and row["s1_gers_id"] == "seg-new"


def test_flipped_ref_direction_parks_for_reverification(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)

    def flip(g):
        g = g.copy()
        g.loc[g["id"] == REF_ID, "geometry"] = LineString(list(LINE_A.coords)[::-1])
        return g

    _edit_parquet(_ref_path(data_dir), flip)
    row = _migrate(_snapshot(tmp_path, data_dir, labels_dir), labels_dir).loc[(REF_ID, TARGET_ID)]
    assert row["status"] == "park" and row["reason"] == "pair_orientation_changed"
    assert row["ref_reversed"]


def test_re_id_needs_length_within_five_percent(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)
    (x0, y0), (x1, y1) = LINE_A.coords

    def rekey_shorter(g):
        g = _rename(g, REF_ID, "seg-new")
        g.loc[g["id"] == "seg-new", "geometry"] = LineString(
            [(x0, y0), (x0 + (x1 - x0) * 0.92, y1)]
        )
        return g

    _edit_parquet(_ref_path(data_dir), rekey_shorter)
    row = _migrate(_snapshot(tmp_path, data_dir, labels_dir), labels_dir).loc[(REF_ID, TARGET_ID)]
    assert row["status"] == "park" and row["reason"] == "ref_missing"


def _add_far_label(labels_dir, data_dir):
    """A second labelled pair (seg-far / t-far) that carries."""
    import csv

    with open(labels_dir / f"human/dataset={DATASET}/data.csv", "a", newline="") as f:
        csv.writer(f).writerow(
            ["seg-far", "t-far", "no_match", "test", "2026-01-01T00:00:00+00:00"]
        )
    store = DataStore(DATASET, data_dir=labels_dir / "data")
    store.add(
        gers_id="seg-far",
        target_id="t-far",
        ref_geometry=LINE_FAR,
        target_geometry=LINE_FAR,
        ref_class="residential",
        target_class="residential",
    )
    store.save()


def test_training_load_leaves_out_parked_labels(tmp_path):
    from crosswalk.labeling.label_store import LabelStore

    data_dir, labels_dir = _write_fixture(tmp_path)
    _add_far_label(labels_dir, data_dir)

    def move(g):
        g = g.copy()
        g.loc[g["id"] == REF_ID, "geometry"] = affinity.translate(LINE_A, yoff=0.0005)
        return g

    _edit_parquet(_ref_path(data_dir), move)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    table = _migrate(snap, labels_dir)
    assert table.loc[(REF_ID, TARGET_ID), "status"] == "park"
    assert table.loc[("seg-far", "t-far"), "status"] == "carry"
    df, _ = _features(labels_dir, snap)
    assert list(df["gers_id"]) == ["seg-far"]
    loaded = LabelStore.load_all(labels_dir, skip_errors=False)
    assert list(loaded["gers_id"]) == ["seg-far"]


def test_training_load_refuses_mixed_snapshot_and_live_partitions(tmp_path):
    import pytest

    from crosswalk.labeling.feature_store import FeatureStore
    from crosswalk.labeling.label_store import LabelStore

    data_dir, labels_dir = _write_fixture(tmp_path)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    _migrate(snap, labels_dir)
    _features(labels_dir, snap)
    live = FeatureStore("us_other_streets", features_dir=labels_dir / "features")
    live.add("x", "y", {})
    live.save()
    from crosswalk.labeling.migration import parked_label_keys

    with pytest.raises(ValueError, match="mix snapshots"):
        parked_label_keys(labels_dir, strict=True)
    # Scoped to the labelled datasets, the unlabelled live partition is irrelevant.
    assert len(LabelStore.load_all(labels_dir, skip_errors=False)) == 1


def test_short_stub_that_turns_parks(tmp_path):
    """A 3 m end shift is within 5 m but turns a ~9 m stub by ~18 degrees (cap 2.25 m)."""
    data_dir, labels_dir = _write_fixture(tmp_path)
    (x0, y0), _ = LINE_A.coords
    stub = LineString([(x0, y0), (x0 + 0.00011, y0)])  # ~9 m
    turned = LineString([(x0, y0), (x0 + 0.00011, y0 + 0.000027)])  # end ~3 m north

    store = DataStore(DATASET, data_dir=labels_dir / "data")
    store.add(
        gers_id="stub",
        target_id=TARGET_ID,
        ref_geometry=stub,
        target_geometry=LINE_A_OFF,
        ref_class="residential",
        target_class="residential",
    )
    store.save()

    def add_turned(g):
        row = g[g["id"] == REF_ID].assign(id="stub")
        row["geometry"] = [turned]
        return pd.concat([g, row], ignore_index=True)

    _edit_parquet(_ref_path(data_dir), add_turned)
    row = _migrate(_snapshot(tmp_path, data_dir, labels_dir), labels_dir).loc[("stub", TARGET_ID)]
    assert row["ref_hausdorff_m"] < 5.0
    assert row["status"] == "park" and row["reason"] == "ref_geometry_changed"


def _move_ref(data_dir):
    def move(g):
        g = g.copy()
        g.loc[g["id"] == REF_ID, "geometry"] = affinity.translate(LINE_A, yoff=0.0005)
        return g

    _edit_parquet(_ref_path(data_dir), move)


def test_fully_parked_dataset_replaces_a_stale_live_partition(tmp_path):
    from crosswalk.labeling.label_store import LabelStore

    data_dir, labels_dir = _write_fixture(tmp_path)
    live = runner.invoke(
        app, ["backfill", "-l", str(labels_dir), "-D", DATASET, "-d", str(data_dir)]
    )
    assert live.exit_code == 0, live.output
    _move_ref(data_dir)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    _migrate(snap, labels_dir)
    df, out = _features(labels_dir, snap)
    assert df is not None and len(df) == 0
    marker = json.loads((labels_dir / f"features/dataset={DATASET}/snapshot.json").read_text())
    assert marker["n_rows"] == 0 and marker["n_parked"] == 1
    assert len(LabelStore.load_all(labels_dir, skip_errors=False)) == 0


def test_strict_load_scope_ignores_excluded_live_partitions(tmp_path):
    from crosswalk.labeling.feature_store import FeatureStore
    from crosswalk.labeling.label_store import LabelStore

    data_dir, labels_dir = _write_fixture(tmp_path)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    _migrate(snap, labels_dir)
    _features(labels_dir, snap)
    other = FeatureStore("us_other_streets", features_dir=labels_dir / "features")
    other.add("x", "y", {})
    other.save()
    loaded = LabelStore.load_all(
        labels_dir, skip_errors=False, exclude_datasets=["us_other_streets"]
    )
    assert list(loaded["gers_id"]) == [REF_ID]


def test_drop_parked_labels_applies_to_any_label_frame(tmp_path):
    from crosswalk.labeling.migration import drop_parked_labels

    data_dir, labels_dir = _write_fixture(tmp_path)
    _move_ref(data_dir)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    _migrate(snap, labels_dir)
    _features(labels_dir, snap)
    agent = pd.DataFrame({"dataset": [DATASET], "gers_id": [REF_ID], "target_id": [TARGET_ID]})
    assert len(drop_parked_labels(agent, labels_dir, strict=True)) == 0


def test_changed_stored_pairs_after_migrate_are_refused(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    _migrate(snap, labels_dir)
    store = DataStore(DATASET, data_dir=labels_dir / "data")
    store.add(
        gers_id="seg-far",
        target_id="t-far",
        ref_geometry=LINE_FAR,
        target_geometry=LINE_FAR,
        ref_class="residential",
        target_class="residential",
    )
    store.save()
    result = runner.invoke(
        app, ["backfill", "-l", str(labels_dir), "-D", DATASET, "--snapshot", str(snap)]
    )
    assert result.exit_code == 1
    assert "changed since" in " ".join(unstyle(result.output).split())


def test_both_sides_reversed_keeps_the_pair(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)

    def flip(gdf, fid):
        gdf = gdf.copy()
        m = gdf["id"] == fid
        gdf.loc[m, "geometry"] = [LineString(list(gdf.loc[m, "geometry"].iloc[0].coords)[::-1])]
        return gdf

    _edit_parquet(_ref_path(data_dir), lambda g: flip(g, REF_ID))
    _edit_parquet(_target_path(data_dir), lambda g: flip(g, TARGET_ID))
    row = _migrate(_snapshot(tmp_path, data_dir, labels_dir), labels_dir).loc[(REF_ID, TARGET_ID)]
    assert row["status"] == "carry" and row["ref_reversed"] and row["target_reversed"]


def test_stored_topology_is_refused_with_a_migration(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    _migrate(snap, labels_dir)
    result = runner.invoke(
        app,
        [
            "backfill",
            "-l",
            str(labels_dir),
            "-D",
            DATASET,
            "--snapshot",
            str(snap),
            "--stored-topology",
        ],
    )
    assert result.exit_code != 0
    assert "--stored-topology" in unstyle(result.output)


def _snapshot_store(tmp_path):
    data_dir, labels_dir = _write_fixture(tmp_path)
    snap = _snapshot(tmp_path, data_dir, labels_dir)
    _migrate(snap, labels_dir)
    _features(labels_dir, snap)
    return data_dir, labels_dir, labels_dir / f"features/dataset={DATASET}/snapshot.json"


def test_feature_store_refuses_live_write_into_snapshot_partition(tmp_path):
    from crosswalk.labeling.feature_store import FeatureStore, SnapshotPartitionError

    _data_dir, labels_dir, marker = _snapshot_store(tmp_path)
    fs = FeatureStore(DATASET, features_dir=labels_dir / "features")
    fs.add("x", "y", {})
    with pytest.raises(SnapshotPartitionError, match="snapshot migrate"):
        fs.save()
    assert marker.exists()
    # Removing a row keeps the partition a snapshot subset.
    assert FeatureStore(DATASET, features_dir=labels_dir / "features").delete_pair(
        REF_ID, TARGET_ID
    )
    assert marker.exists()


def test_new_label_in_snapshot_store_writes_no_live_features(tmp_path):
    from crosswalk.labeling.label_store import LabelStore

    _data_dir, labels_dir, marker = _snapshot_store(tmp_path)
    store = LabelStore(DATASET, labels_dir=labels_dir)
    store.add(
        gers_id="new-ref",
        target_id="new-tgt",
        label="match",
        labeler="t",
        session_id="s",
        original_decision="match",
        original_confidence=0.9,
        features={"buffer_iou_5m": 1.0},
    )
    assert ("new-ref", "new-tgt") in store.get_labeled_pairs()
    feats = pd.read_parquet(labels_dir / f"features/dataset={DATASET}/data.parquet")
    assert "new-ref" not in set(feats["gers_id"]) and marker.exists()


def test_live_backfill_refuses_snapshot_partitions_unless_unmarked(tmp_path):
    data_dir, labels_dir, marker = _snapshot_store(tmp_path)
    args = ["backfill", "-l", str(labels_dir), "-D", DATASET, "-d", str(data_dir)]
    refused = runner.invoke(app, args)
    assert refused.exit_code == 1
    assert "snapshot migrate" in " ".join(unstyle(refused.output).split())
    assert marker.exists()
    live = runner.invoke(app, [*args, "--unmark-snapshot"])
    assert live.exit_code == 0, live.output
    assert not marker.exists()
