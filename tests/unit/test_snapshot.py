"""Pinned snapshots and snapshot-pure backfill (docs/FEATURE_STUDY.md D1-D5)."""

import csv
import hashlib
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from click import unstyle
from shapely.geometry import LineString
from typer.testing import CliRunner

from crosswalk.cli import app
from crosswalk.labeling.data_store import DataStore
from crosswalk.labeling.snapshot import (
    SnapshotError,
    build_snapshot,
    connector_closure,
    endpoint_closure,
    load_snapshot,
)

runner = CliRunner()

DATASET = "us_snapville_streets"
REF_ID = "aaaaaaaa-1111-2222-3333-444444444444"
TARGET_ID = f"{DATASET}_1_882a30641b"

# ~100 m labelled segment near Boston. B, C and D continue it east as a connector
# chain A-B-C-D of ~1.5 km segments; FAR is 5 km away and unconnected.
LINE_A = LineString([(-71.0600, 42.3600), (-71.0588, 42.3600)])
LINE_A_OFF = LineString([(-71.0600, 42.36002), (-71.0588, 42.36002)])
LINE_B = LineString([(-71.0588, 42.3600), (-71.0400, 42.3600)])  # ~1.5 km
LINE_C = LineString([(-71.0400, 42.3600), (-71.0200, 42.3600)])
LINE_D = LineString([(-71.0200, 42.3600), (-71.0000, 42.3600)])
LINE_FAR = LineString([(-71.1200, 42.4000), (-71.1188, 42.4000)])


def _conn(*ids):
    return [{"connector_id": c, "at": float(i)} for i, c in enumerate(ids)]


def _write_fixture(tmp_path, target_topology=None):
    data_dir = tmp_path / "raw"
    labels_dir = tmp_path / "labels"
    data_dir.mkdir()
    (labels_dir / f"human/dataset={DATASET}").mkdir(parents=True)

    ref = gpd.GeoDataFrame(
        {
            "id": [REF_ID, "seg-b", "seg-c", "seg-d", "seg-far"],
            "names": [{"primary": "Main Street"}] * 5,
            "class": ["residential"] * 5,
            "connectors": [
                _conn("c0", "c1"),
                _conn("c1", "c2"),
                _conn("c2", "c3"),
                _conn("c3", "c4"),
                _conn("c8", "c9"),
            ],
        },
        geometry=[LINE_A, LINE_B, LINE_C, LINE_D, LINE_FAR],
        crs="EPSG:4326",
    )
    ref.to_parquet(data_dir / f"{DATASET}_overture_segments_v1.0.parquet")
    (data_dir / f"{DATASET}_overture_segments_v1.0.parquet.meta.yaml").write_text(
        "source: overture\nrelease: 2099-01-01.0\n"
    )
    cons = gpd.GeoDataFrame(
        {"id": [f"c{i}" for i in range(10)]},
        geometry=gpd.points_from_xy(np.linspace(-71.1, -71.0, 10), [42.36] * 10),
        crs="EPSG:4326",
    )
    cons.to_parquet(data_dir / f"{DATASET}_overture_connectors_v1.0.parquet")

    target = gpd.GeoDataFrame(
        {
            "id": [TARGET_ID, "t-far"],
            "names": [{"primary": "Main St"}, {"primary": "Far St"}],
            "class": ["residential", "residential"],
        },
        geometry=[LINE_A_OFF, LINE_FAR],
        crs="EPSG:4326",
    )
    target.to_parquet(data_dir / f"{DATASET}_v1.0.parquet")

    with open(labels_dir / f"human/dataset={DATASET}/data.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["gers_id", "target_id", "label", "labeler", "labeled_at"])
        writer.writerow([REF_ID, TARGET_ID, "match", "test", "2026-01-01T00:00:00+00:00"])

    store = DataStore(DATASET, data_dir=labels_dir / "data")
    store.add(
        gers_id=REF_ID,
        target_id=TARGET_ID,
        ref_geometry=LINE_A,
        target_geometry=LINE_A_OFF,
        ref_class="residential",
        target_class="residential",
        ref_names={"primary": "Main Street"},
        target_names={"primary": "Main St"},
        target_topology=target_topology,
    )
    store.save()
    return data_dir, labels_dir


def _backfill(labels_dir, *args):
    result = runner.invoke(app, ["backfill", "-l", str(labels_dir), "-D", DATASET, *args])
    assert result.exit_code == 0, result.output
    return pd.read_parquet(labels_dir / f"features/dataset={DATASET}/data.parquet")


def _tree_digest(path):
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(path)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


class TestClosures:
    def test_connector_closure_follows_hops(self):
        connectors = pd.Series([_conn("a", "b"), _conn("b", "c"), _conn("c", "d"), _conn("x")])
        seed = np.array([True, False, False, False])
        assert connector_closure(connectors, seed, 0).tolist() == [True, False, False, False]
        assert connector_closure(connectors, seed, 1).tolist() == [True, True, False, False]
        assert connector_closure(connectors, seed, 5).tolist() == [True, True, True, False]

    def test_connector_closure_tolerates_missing_connectors(self):
        connectors = pd.Series([_conn("a"), None, float("nan")])
        seed = np.array([True, False, False])
        assert connector_closure(connectors, seed, 2).tolist() == [True, False, False]

    def test_endpoint_closure_links_touching_lines(self):
        geoms = np.array(
            [
                LineString([(0, 0), (10, 0)]),
                LineString([(10.5, 0), (20, 0)]),  # within 1 m of the first's end
                LineString([(20, 0), (30, 0)]),
                LineString([(100, 0), (110, 0)]),
            ]
        )
        seed = np.array([True, False, False, False])
        assert endpoint_closure(geoms, seed, 1, 1.0).tolist() == [True, True, False, False]
        assert endpoint_closure(geoms, seed, 3, 1.0).tolist() == [True, True, True, False]
        assert endpoint_closure(geoms, seed, 3, 0.1).tolist() == [True, False, False, False]

    def test_endpoint_closure_handles_multilines_and_empties(self):
        from shapely.geometry import MultiLineString

        geoms = np.array(
            [
                MultiLineString([[(0, 0), (5, 0)], [(5, 0), (10, 0)]]),
                LineString(),
                None,
                LineString([(10, 0), (20, 0)]),
            ],
            dtype=object,
        )
        seed = np.array([True, False, False, False])
        assert endpoint_closure(geoms, seed, 2, 0.5).tolist() == [True, False, False, True]


class TestBuildSnapshot:
    def test_clips_hashes_and_records_release(self, tmp_path):
        data_dir, labels_dir = _write_fixture(tmp_path)
        out = tmp_path / "snap"
        m = build_snapshot(
            "S9", data_dir, data_dir, labels_dir, out, radius_m=200, hops=1, log=lambda *_: None
        )

        segs = gpd.read_parquet(out / f"{DATASET}_overture_segments_v1.0.parquet")
        # Seed: A and B (B touches A, inside the buffer). One hop adds C; not D or FAR.
        assert sorted(segs["id"]) == sorted([REF_ID, "seg-b", "seg-c"])
        cons = gpd.read_parquet(out / f"{DATASET}_overture_connectors_v1.0.parquet")
        assert sorted(cons["id"]) == ["c0", "c1", "c2", "c3"]
        tgt = gpd.read_parquet(out / f"{DATASET}_v1.0.parquet")
        assert list(tgt["id"]) == [TARGET_ID]

        assert m.overture_releases == {f"{DATASET}_overture_segments_v1.0.parquet": "2099-01-01.0"}
        assert m.datasets[DATASET]["target"] == f"{DATASET}_v1.0.parquet"
        assert set(m.files) == {
            f"{DATASET}_overture_segments_v1.0.parquet",
            f"{DATASET}_overture_segments_v1.0.parquet.meta.yaml",
            f"{DATASET}_overture_connectors_v1.0.parquet",
            f"{DATASET}_v1.0.parquet",
        }
        assert m.labels_data_sha256[DATASET] is not None
        assert all(f.source_sha256 for f in m.files.values())
        assert load_snapshot(out).snapshot_id == "S9"

    def test_default_copies_whole_files_and_pins_utm(self, tmp_path):
        data_dir, labels_dir = _write_fixture(tmp_path)
        out = tmp_path / "snap"
        m = build_snapshot("S9", data_dir, data_dir, labels_dir, out, log=lambda *_: None)
        for name in (
            f"{DATASET}_overture_segments_v1.0.parquet",
            f"{DATASET}_overture_connectors_v1.0.parquet",
            f"{DATASET}_v1.0.parquet",
        ):
            assert (out / name).read_bytes() == (data_dir / name).read_bytes()
            assert m.files[name].sha256 == m.files[name].source_sha256
        assert m.files[f"{DATASET}_overture_segments_v1.0.parquet"].rows == 5
        assert m.params["radius_m"] is None
        assert m.utm_epsg == {f"{DATASET}_overture_segments_v1.0.parquet": 32619}
        assert load_snapshot(out).utm_epsg == m.utm_epsg

    def test_refuses_non_empty_output(self, tmp_path):
        data_dir, labels_dir = _write_fixture(tmp_path)
        out = tmp_path / "snap"
        out.mkdir()
        (out / "x").write_text("x")
        with pytest.raises(SnapshotError, match="immutable"):
            build_snapshot("S9", data_dir, data_dir, labels_dir, out, log=lambda *_: None)

    def test_detects_tampering(self, tmp_path):
        data_dir, labels_dir = _write_fixture(tmp_path)
        out = tmp_path / "snap"
        build_snapshot("S9", data_dir, data_dir, labels_dir, out, log=lambda *_: None)
        f = out / f"{DATASET}_v1.0.parquet"
        f.write_bytes(f.read_bytes() + b"\0")
        with pytest.raises(SnapshotError, match="changed"):
            load_snapshot(out)
        result = runner.invoke(app, ["snapshot", "verify", str(out)])
        assert result.exit_code == 1

    def test_unknown_dataset_rejected(self, tmp_path):
        data_dir, labels_dir = _write_fixture(tmp_path)
        with pytest.raises(SnapshotError, match="no stored label data"):
            build_snapshot(
                "S9",
                data_dir,
                data_dir,
                labels_dir,
                tmp_path / "snap",
                datasets=["nope"],
                log=lambda *_: None,
            )


class TestSnapshotBackfill:
    def test_backfill_from_snapshot_is_pure_and_marked(self, tmp_path):
        data_dir, labels_dir = _write_fixture(tmp_path)
        out = tmp_path / "snap"
        result = runner.invoke(
            app,
            [
                "snapshot",
                "build",
                "S9",
                "--overture-dir",
                str(data_dir),
                "--target-dir",
                str(data_dir),
                "-l",
                str(labels_dir),
                "--out",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        stored_before = _tree_digest(labels_dir / "data")

        result = runner.invoke(
            app, ["backfill", "-l", str(labels_dir), "--snapshot", str(out), "-D", DATASET]
        )
        assert result.exit_code == 0, result.output
        assert "Computed 1 features" in unstyle(result.output), result.output

        part = labels_dir / f"features/dataset={DATASET}"
        marker = json.loads((part / "snapshot.json").read_text())
        assert marker["snapshot_id"] == "S9"
        assert len(marker["manifest_sha256"]) == 64
        # Snapshot mode never writes back into the stored label data.
        assert _tree_digest(labels_dir / "data") == stored_before

        # The same snapshot gives identical features even if the live data dir changes.
        first = pd.read_parquet(part / "data.parquet")
        (data_dir / f"{DATASET}_v1.0.parquet").unlink()
        result = runner.invoke(
            app, ["backfill", "-l", str(labels_dir), "--snapshot", str(out), "-D", DATASET]
        )
        assert result.exit_code == 0, result.output
        pd.testing.assert_frame_equal(first, pd.read_parquet(part / "data.parquet"))

        # A later live-data backfill is refused unless it explicitly unmarks.
        live = ["backfill", "-l", str(labels_dir), "-d", str(data_dir), "-D", DATASET]
        assert runner.invoke(app, live).exit_code == 1
        assert (part / "snapshot.json").exists()
        result = runner.invoke(app, [*live, "--unmark-snapshot"])
        assert result.exit_code == 0, result.output
        assert not (part / "snapshot.json").exists()

    def test_snapshot_must_cover_requested_datasets(self, tmp_path):
        data_dir, labels_dir = _write_fixture(tmp_path)
        out = tmp_path / "snap"
        build_snapshot("S9", data_dir, data_dir, labels_dir, out, log=lambda *_: None)
        m = json.loads((out / "manifest.json").read_text())
        m["datasets"] = {}
        (out / "manifest.json").write_text(json.dumps(m))
        result = runner.invoke(
            app, ["backfill", "-l", str(labels_dir), "--snapshot", str(out), "-D", DATASET]
        )
        assert result.exit_code == 1
        assert "does not cover" in unstyle(result.output)

    @pytest.mark.parametrize("flag", ["--auto-fetch", "--missing-only"])
    def test_snapshot_rejects_impure_flags(self, tmp_path, flag):
        data_dir, labels_dir = _write_fixture(tmp_path)
        out = tmp_path / "snap"
        build_snapshot("S9", data_dir, data_dir, labels_dir, out, log=lambda *_: None)
        result = runner.invoke(
            app, ["backfill", "-l", str(labels_dir), "--snapshot", str(out), flag]
        )
        assert result.exit_code != 0
        assert "--snapshot" in unstyle(result.output)


def test_backfill_no_longer_auto_fetches_by_default(tmp_path, monkeypatch):
    data_dir, labels_dir = _write_fixture(tmp_path)
    (data_dir / f"{DATASET}_overture_segments_v1.0.parquet").unlink()

    def boom(*_a, **_k):
        raise AssertionError("auto-fetch must be opt-in")

    monkeypatch.setattr("crosswalk.cli.main._auto_fetch_overture", boom)
    result = runner.invoke(
        app, ["backfill", "-l", str(labels_dir), "-d", str(data_dir), "-D", DATASET]
    )
    assert result.exit_code == 1
    assert "--auto-fetch" in unstyle(result.output)


class TestSnapshotHardening:
    def test_unlisted_files_fail_verification(self, tmp_path):
        data_dir, labels_dir = _write_fixture(tmp_path)
        out = tmp_path / "snap"
        build_snapshot("S9", data_dir, data_dir, labels_dir, out, log=lambda *_: None)
        (out / "extra_v1.0.parquet").write_bytes(b"x")
        with pytest.raises(SnapshotError, match="not in the manifest"):
            load_snapshot(out)

    def test_failed_build_leaves_nothing(self, tmp_path, monkeypatch):
        data_dir, labels_dir = _write_fixture(tmp_path)
        out = tmp_path / "snap"

        def boom(*_a, **_k):
            raise RuntimeError("disk full")

        monkeypatch.setattr("crosswalk.labeling.snapshot.sha256_file", boom)
        with pytest.raises(RuntimeError):
            build_snapshot("S9", data_dir, data_dir, labels_dir, out, log=lambda *_: None)
        assert not out.exists()
        assert not (tmp_path / "snap.partial").exists()

    def test_datasets_sharing_a_region_file(self, tmp_path):
        data_dir, labels_dir = _write_fixture(tmp_path)
        region_file = data_dir / "us_snapville_overture_segments_v1.0.parquet"
        (data_dir / f"{DATASET}_overture_segments_v1.0.parquet").rename(region_file)
        other = "us_snapville_sidewalks"
        store = DataStore(other, data_dir=labels_dir / "data")
        store.add(
            gers_id=REF_ID,
            target_id="t2",
            ref_geometry=LINE_A,
            target_geometry=LINE_A_OFF,
            ref_class="residential",
            target_class="footway",
        )
        store.save()
        m = build_snapshot(
            "S9", data_dir, data_dir, labels_dir, tmp_path / "s", log=lambda *_: None
        )
        assert m.datasets[DATASET]["overture"] == region_file.name
        assert m.datasets[other]["overture"] == region_file.name
        assert m.datasets[other]["target"] is None
        assert list(m.utm_epsg) == [region_file.name]

    def test_snapshot_backfill_rebuilds_partition(self, tmp_path):
        from crosswalk.labeling.feature_store import FeatureStore

        data_dir, labels_dir = _write_fixture(tmp_path)
        fs = FeatureStore(DATASET, features_dir=labels_dir / "features")
        fs.add("stale-ref", "stale-target", {"hausdorff_distance_m": 1.0})
        fs.save()
        out = tmp_path / "snap"
        build_snapshot("S9", data_dir, data_dir, labels_dir, out, log=lambda *_: None)
        df = _backfill(labels_dir, "--snapshot", str(out))
        assert list(df["gers_id"]) == [REF_ID]
        marker = json.loads((labels_dir / f"features/dataset={DATASET}/snapshot.json").read_text())
        assert marker["n_rows"] == 1 and marker["stored_topology"] is False

    def test_live_save_is_refused_unless_unmarking(self, tmp_path):
        from crosswalk.labeling.feature_store import (
            SNAPSHOT_MARKER,
            FeatureStore,
            SnapshotPartitionError,
        )

        fs = FeatureStore("ds", features_dir=tmp_path)
        fs.add("r", "t", {})
        fs.save(snapshot_marker={"snapshot_id": "S9"})
        assert (tmp_path / "dataset=ds" / SNAPSHOT_MARKER).exists()
        fs.add("r2", "t2", {})
        with pytest.raises(SnapshotPartitionError):
            fs.save()
        assert (tmp_path / "dataset=ds" / SNAPSHOT_MARKER).exists()
        fs.save(allow_unmark=True)
        assert not (tmp_path / "dataset=ds" / SNAPSHOT_MARKER).exists()

    def test_whole_snapshot_matches_live_backfill(self, tmp_path):
        import shutil

        data_dir, labels_dir = _write_fixture(tmp_path)
        live_labels = tmp_path / "labels_live"
        shutil.copytree(labels_dir, live_labels)
        out = tmp_path / "snap"
        build_snapshot("S9", data_dir, data_dir, labels_dir, out, log=lambda *_: None)
        snap = _backfill(labels_dir, "--snapshot", str(out))
        live = _backfill(live_labels, "-d", str(data_dir), "--no-stored-topology")
        pd.testing.assert_frame_equal(snap, live)

    def test_stored_topology_default_flips_with_snapshot(self, tmp_path):
        import shutil

        topo = {
            "from_degree": 9,
            "to_degree": 9,
            "is_dead_end": False,
            "is_intersection": True,
            "degree_signature": (9, 9),
        }
        data_dir, labels_dir = _write_fixture(tmp_path, target_topology=topo)
        out = tmp_path / "snap"
        build_snapshot("S9", data_dir, data_dir, labels_dir, out, log=lambda *_: None)
        copies = {}
        for name in ("live", "snap", "snap_stored"):
            copies[name] = tmp_path / f"labels_{name}"
            shutil.copytree(labels_dir, copies[name])
        live = _backfill(copies["live"], "-d", str(data_dir))
        snap = _backfill(copies["snap"], "--snapshot", str(out))
        snap_stored = _backfill(copies["snap_stored"], "--snapshot", str(out), "--stored-topology")
        assert live["to_degree_target_native"].iloc[0] == 9
        assert snap_stored["to_degree_target_native"].iloc[0] == 9
        assert snap["to_degree_target_native"].iloc[0] != 9

    def test_snapshot_rejects_data_dir(self, tmp_path):
        data_dir, labels_dir = _write_fixture(tmp_path)
        out = tmp_path / "snap"
        build_snapshot("S9", data_dir, data_dir, labels_dir, out, log=lambda *_: None)
        result = runner.invoke(
            app, ["backfill", "-l", str(labels_dir), "--snapshot", str(out), "-d", str(data_dir)]
        )
        assert result.exit_code != 0
        assert "--data-dir" in unstyle(result.output)

    def test_clipped_snapshot_refuses_changed_labels(self, tmp_path):
        data_dir, labels_dir = _write_fixture(tmp_path)
        out = tmp_path / "snap"
        build_snapshot("S9", data_dir, data_dir, labels_dir, out, radius_m=200, log=lambda *_: None)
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
            app, ["backfill", "-l", str(labels_dir), "--snapshot", str(out), "-D", DATASET]
        )
        assert result.exit_code == 1
        assert "changed since" in unstyle(result.output)
