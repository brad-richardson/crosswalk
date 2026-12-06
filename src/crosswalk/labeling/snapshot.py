"""Pinned data snapshots for snapshot-pure feature backfill (docs/FEATURE_STUDY.md D1-D5).

A snapshot is a directory holding, per dataset, the Overture segments and connectors
and the target file that label features are computed from, plus a ``manifest.json``
with the sha256 of every source and output file and the UTM zone the full source
projects to. ``crosswalk backfill --snapshot DIR`` reads only
these files, so features no longer depend on which release happens to be on disk.

File names inside the snapshot match the normal data-dir conventions
(``filenames.py``), so the usual finders resolve them.

By default files are copied whole, so features see exactly the extent inference
sees. Some context features are not extent-invariant: the parallel-sibling distance
breaks ties in spatial-index order, and graph features depend on node order. A
snapshot that must be identical to inference therefore must not clip. With
``radius_m`` set, clipping keeps whole features (never cut geometries):

- Overture segments that intersect a ``radius_m`` buffer around every stored ref
  and target geometry of the labelled pairs, plus ``hops`` rounds of segments that
  share a connector with an already-kept segment (graph features look two hops
  out, so the default of 3 leaves a margin).
- Overture connectors referenced by a kept segment.
- Target features intersecting the same buffer, plus ``hops`` rounds of features
  whose endpoints lie within ``endpoint_snap_m`` of a kept feature's endpoints
  (targets have no connector ids; native topology clusters endpoints).

Clipping is for portability (hosting snapshots off this machine). Check features
computed on a clip against the unclipped files before relying on it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

MANIFEST_NAME = "manifest.json"
SNAPSHOT_SCHEMA_VERSION = 1


class SnapshotError(RuntimeError):
    """A snapshot is missing, incomplete, or does not match its manifest."""


@dataclass
class SnapshotFile:
    sha256: str
    rows: int
    source: str | None = None  # source file name (not path: paths are machine-local)
    source_sha256: str | None = None


@dataclass
class SnapshotManifest:
    snapshot_id: str
    created: str
    params: dict
    overture_releases: dict[str, str | None]  # overture file name -> release from its meta
    datasets: dict[str, dict[str, str | None]]  # dataset -> {"overture": name, "target": name}
    files: dict[str, SnapshotFile] = field(default_factory=dict)
    # overture segments file name -> EPSG of the UTM zone its *full* extent selects,
    # so a clipped snapshot projects exactly like the source.
    utm_epsg: dict[str, int] = field(default_factory=dict)
    # dataset -> sha256 of labels/data/dataset=<ds>/data.parquet at build time. The
    # stored pair geometries are an input too (and define the clip area).
    labels_data_sha256: dict[str, str | None] = field(default_factory=dict)
    code_commit: str | None = None
    schema_version: int = SNAPSHOT_SCHEMA_VERSION

    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps(d, indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> SnapshotManifest:
        d = json.loads(text)
        d["files"] = {k: SnapshotFile(**v) for k, v in d.get("files", {}).items()}
        return cls(**d)


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _read_release(meta_path: Path) -> str | None:
    import yaml

    if not meta_path.exists():
        return None
    meta = yaml.safe_load(meta_path.read_text()) or {}
    release = meta.get("release") if isinstance(meta, dict) else None
    return str(release) if release else None


def labels_data_sha256(labels_data_dir: Path, dataset: str) -> str | None:
    path = Path(labels_data_dir) / f"dataset={dataset}" / "data.parquet"
    return sha256_file(path) if path.exists() else None


def feature_marker(
    snapshot_dir: Path,
    manifest: SnapshotManifest,
    dataset: str,
    labels_data_dir: Path,
    *,
    n_rows: int,
    n_skipped: int,
    stored_topology: bool,
    migration_sha256: str | None = None,
    n_parked: int = 0,
) -> dict:
    """The ``snapshot.json`` a snapshot backfill writes into a feature partition."""
    from ..config import FEATURE_VERSION

    return {
        "snapshot_id": manifest.snapshot_id,
        "manifest_sha256": sha256_file(Path(snapshot_dir) / MANIFEST_NAME),
        "feature_version": FEATURE_VERSION,
        "labels_data_sha256": labels_data_sha256(labels_data_dir, dataset),
        "n_rows": n_rows,
        "n_skipped": n_skipped,
        "stored_topology": stored_topology,
        "migration_sha256": migration_sha256,
        "n_parked": n_parked,
    }


def _connector_ids(value) -> list[str]:
    """Connector ids of one Overture segment's ``connectors`` value."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    out = []
    for c in value:
        cid = c.get("connector_id") if isinstance(c, dict) else c
        if cid is not None:
            out.append(str(cid))
    return out


def connector_closure(connectors: pd.Series, seed: np.ndarray, hops: int) -> np.ndarray:
    """Boolean mask: ``seed`` plus ``hops`` rounds of segments sharing a connector.

    ``connectors`` is the segments' ``connectors`` column, positionally aligned with
    ``seed``.
    """
    keep = np.asarray(seed, dtype=bool).copy()
    if hops <= 0 or not keep.any():
        return keep
    per_seg = [_connector_ids(v) for v in connectors.to_numpy()]
    by_connector: dict[str, list[int]] = {}
    for i, cids in enumerate(per_seg):
        for cid in cids:
            by_connector.setdefault(cid, []).append(i)
    frontier = np.flatnonzero(keep)
    for _ in range(hops):
        nxt = set()
        for i in frontier:
            for cid in per_seg[i]:
                for j in by_connector.get(cid, ()):
                    if not keep[j]:
                        nxt.add(j)
        if not nxt:
            break
        idx = np.fromiter(nxt, dtype=np.int64)
        keep[idx] = True
        frontier = idx
    return keep


def endpoint_closure(geoms, seed: np.ndarray, hops: int, snap_m: float) -> np.ndarray:
    """Boolean mask: ``seed`` plus ``hops`` rounds of features whose endpoints touch.

    ``geoms`` are projected (metre) linestrings, positionally aligned with ``seed``.
    """
    import shapely
    from scipy.spatial import cKDTree

    keep = np.asarray(seed, dtype=bool).copy()
    if hops <= 0 or not keep.any():
        return keep
    arr = np.asarray(geoms, dtype=object)
    n = len(arr)
    # First and last coordinate of each geometry, whatever its type (a
    # MultiLineString's overall first/last); geometries without coordinates get NaN.
    coords, owner_of = shapely.get_coordinates(arr, return_index=True)
    starts = np.full((n, 2), np.nan)
    ends = np.full((n, 2), np.nan)
    if len(coords):
        first = np.r_[True, owner_of[1:] != owner_of[:-1]]
        last = np.r_[owner_of[1:] != owner_of[:-1], True]
        starts[owner_of[first]] = coords[first]
        ends[owner_of[last]] = coords[last]
    pts = np.vstack([starts, ends])
    owner = np.concatenate([np.arange(n), np.arange(n)])
    valid = ~np.isnan(pts).any(axis=1)
    tree = cKDTree(pts[valid])
    owner = owner[valid]
    frontier = np.flatnonzero(keep)
    for _ in range(hops):
        q = np.vstack([pts[frontier], pts[frontier + n]])
        q = q[~np.isnan(q).any(axis=1)]
        if len(q) == 0:
            break
        hits = tree.query_ball_point(q, r=snap_m)
        nxt = {owner[j] for lst in hits for j in lst}
        idx = np.array(sorted(i for i in nxt if not keep[i]), dtype=np.int64)
        if len(idx) == 0:
            break
        keep[idx] = True
        frontier = idx
    return keep


def _seed_area(stored: pd.DataFrame, crs, radius_m: float):
    import geopandas as gpd
    import shapely

    wkb = pd.concat([stored["ref_geometry"], stored["target_geometry"]]).dropna().to_numpy()
    geoms = gpd.GeoSeries(shapely.from_wkb(wkb), crs="EPSG:4326").to_crs(crs)
    return shapely.union_all(geoms.buffer(radius_m).to_numpy())


def build_snapshot(
    snapshot_id: str,
    overture_dir: Path,
    target_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    *,
    radius_m: float | None = None,
    hops: int = 3,
    endpoint_snap_m: float = 1.0,
    datasets: Iterable[str] | None = None,
    log=print,
) -> SnapshotManifest:
    """Build a hashed snapshot of the data the labelled pairs need.

    ``radius_m=None`` (default) copies every file whole; a radius clips as described
    in the module docstring.

    ``overture_dir`` holds ``<region>_overture_segments/connectors`` files (with
    ``.meta.yaml``); ``target_dir`` holds the target files. They may be the same
    directory. Source files are only read. The snapshot is built in
    ``<out_dir>.partial`` and renamed into place only when complete.
    """
    overture_dir, target_dir, labels_dir, out_dir = map(
        Path, (overture_dir, target_dir, labels_dir, out_dir)
    )
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SnapshotError(f"{out_dir} exists and is not empty; snapshots are immutable")
    final_dir = out_dir
    out_dir = final_dir.with_name(final_dir.name + ".partial")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    try:
        manifest = _build_into(
            snapshot_id,
            overture_dir,
            target_dir,
            labels_dir,
            out_dir,
            radius_m=radius_m,
            hops=hops,
            endpoint_snap_m=endpoint_snap_m,
            datasets=datasets,
            log=log,
        )
    except BaseException:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    if final_dir.exists():
        final_dir.rmdir()  # empty (checked above)
    out_dir.rename(final_dir)
    return manifest


def _build_into(
    snapshot_id: str,
    overture_dir: Path,
    target_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    *,
    radius_m: float | None,
    hops: int,
    endpoint_snap_m: float,
    datasets: Iterable[str] | None,
    log,
) -> SnapshotManifest:
    import geopandas as gpd

    from ..filenames import find_overture_segments, find_target_file
    from ..utils.geometry import filter_to_linestrings

    data_root = labels_dir / "data"
    all_ds = sorted(p.name.split("=", 1)[1] for p in data_root.glob("dataset=*"))
    wanted = sorted(set(datasets)) if datasets else all_ds
    unknown = set(wanted) - set(all_ds)
    if unknown:
        raise SnapshotError(f"no stored label data for: {', '.join(sorted(unknown))}")

    manifest = SnapshotManifest(
        snapshot_id=snapshot_id,
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        params={"radius_m": radius_m, "hops": hops, "endpoint_snap_m": endpoint_snap_m},
        overture_releases={},
        datasets={},
        code_commit=_git_commit(),
    )

    # Group datasets by the Overture file they resolve to (regions share files).
    by_overture: dict[Path, list[str]] = {}
    for ds in wanted:
        ov = find_overture_segments(overture_dir, ds)
        if ov is None:
            raise SnapshotError(f"{ds}: no Overture segments file in {overture_dir}")
        by_overture.setdefault(ov, []).append(ds)

    manifest.labels_data_sha256 = {ds: labels_data_sha256(data_root, ds) for ds in wanted}
    stored_by_ds = {
        ds: pd.read_parquet(
            data_root / f"dataset={ds}" / "data.parquet",
            columns=["ref_geometry", "target_geometry"],
        )
        for ds in wanted
    }

    def record(name: str, path: Path, rows: int, source: Path | None) -> None:
        manifest.files[name] = SnapshotFile(
            sha256=sha256_file(path),
            rows=rows,
            source=source.name if source else None,
            source_sha256=sha256_file(source) if source else None,
        )

    def copy_whole(src: Path) -> None:
        import pyarrow.parquet as pq

        dst = out_dir / src.name
        shutil.copyfile(src, dst)
        record(dst.name, dst, pq.ParquetFile(dst).metadata.num_rows, src)
        copy_meta(src)

    def copy_meta(src: Path) -> None:
        meta = src.with_name(src.name + ".meta.yaml")
        if meta.exists():
            dst = out_dir / meta.name
            shutil.copyfile(meta, dst)
            record(dst.name, dst, 0, meta)

    for ov_path, ds_list in sorted(by_overture.items()):
        log(f"[snapshot] {ov_path.name}: {', '.join(ds_list)}")
        segs = gpd.read_parquet(ov_path)
        # Same zone the live backfill would pick: estimated after the
        # LineString-only filter it applies at load.
        crs = filter_to_linestrings(segs, source_name="reference").estimate_utm_crs()
        manifest.utm_epsg[ov_path.name] = int(crs.to_epsg())
        manifest.overture_releases[ov_path.name] = _read_release(
            ov_path.with_name(ov_path.name + ".meta.yaml")
        )
        con_path = ov_path.with_name(ov_path.name.replace("_segments_", "_connectors_"))

        if radius_m is None:
            copy_whole(ov_path)
            if con_path.exists():
                copy_whole(con_path)
            for ds in ds_list:
                tpath = find_target_file(target_dir, ds)
                if tpath is not None and tpath.name not in manifest.files:
                    copy_whole(tpath)
                manifest.datasets[ds] = {
                    "overture": ov_path.name,
                    "target": tpath.name if tpath is not None else None,
                }
            log(f"  copied whole ({len(segs)} segments)")
            continue

        segs_proj = segs.geometry.to_crs(crs)
        stored = pd.concat([stored_by_ds[d] for d in ds_list], ignore_index=True)
        area = _seed_area(stored, crs, radius_m)
        seed = np.zeros(len(segs), dtype=bool)
        seed[segs_proj.sindex.query(area, predicate="intersects")] = True
        conn_col = segs["connectors"] if "connectors" in segs.columns else None
        keep = connector_closure(conn_col, seed, hops) if conn_col is not None else seed
        clipped = segs[keep]
        out = out_dir / ov_path.name
        clipped.to_parquet(out, compression="zstd")
        record(out.name, out, len(clipped), ov_path)
        log(f"  segments {len(segs)} -> {len(clipped)} (seed {int(seed.sum())})")
        copy_meta(ov_path)

        if con_path.exists() and conn_col is not None:
            used = {cid for v in clipped["connectors"].to_numpy() for cid in _connector_ids(v)}
            cons = gpd.read_parquet(con_path)
            cons = cons[cons["id"].astype(str).isin(used)]
            out_c = out_dir / con_path.name
            cons.to_parquet(out_c, compression="zstd")
            record(out_c.name, out_c, len(cons), con_path)
            copy_meta(con_path)
        elif con_path.exists():
            log("  segments have no connectors column; connectors file not included")

        for ds in ds_list:
            entry: dict[str, str | None] = {"overture": ov_path.name, "target": None}
            tpath = find_target_file(target_dir, ds)
            if tpath is not None:
                tgt = gpd.read_parquet(tpath)
                tproj = tgt.geometry.to_crs(crs)
                tarea = _seed_area(stored_by_ds[ds], crs, radius_m)
                tseed = np.zeros(len(tgt), dtype=bool)
                tseed[tproj.sindex.query(tarea, predicate="intersects")] = True
                tkeep = endpoint_closure(tproj.to_numpy(), tseed, hops, endpoint_snap_m)
                tclip = tgt[tkeep]
                out_t = out_dir / tpath.name
                tclip.to_parquet(out_t, compression="zstd")
                record(out_t.name, out_t, len(tclip), tpath)
                copy_meta(tpath)
                entry["target"] = tpath.name
                log(f"  {ds}: target {len(tgt)} -> {len(tclip)}")
            else:
                log(f"  {ds}: no target file (stored geometries only)")
            manifest.datasets[ds] = entry

    (out_dir / MANIFEST_NAME).write_text(manifest.to_json())
    return manifest


def load_snapshot(snapshot_dir: Path, *, verify: bool = True) -> SnapshotManifest:
    """Read a snapshot's manifest and (by default) check every file's sha256."""
    snapshot_dir = Path(snapshot_dir)
    mpath = snapshot_dir / MANIFEST_NAME
    if not mpath.exists():
        raise SnapshotError(f"{snapshot_dir} has no {MANIFEST_NAME}; not a snapshot")
    manifest = SnapshotManifest.from_json(mpath.read_text())
    if manifest.schema_version != SNAPSHOT_SCHEMA_VERSION:
        raise SnapshotError(
            f"snapshot schema {manifest.schema_version} != supported {SNAPSHOT_SCHEMA_VERSION}"
        )
    for ds, entry in manifest.datasets.items():
        for name in (entry.get("overture"), entry.get("target")):
            if name is not None and name not in manifest.files:
                raise SnapshotError(f"{ds}: {name} is not a hashed snapshot file")
    if verify:
        unlisted = sorted(
            p.name for p in snapshot_dir.iterdir() if p.is_file() and p.name != MANIFEST_NAME
        )
        unlisted = [n for n in unlisted if n not in manifest.files]
        if unlisted:
            raise SnapshotError(f"files not in the manifest: {', '.join(unlisted[:5])}")
        for name, f in manifest.files.items():
            p = snapshot_dir / name
            if not p.exists():
                raise SnapshotError(f"snapshot file missing: {name}")
            if sha256_file(p) != f.sha256:
                raise SnapshotError(f"snapshot file changed since it was built: {name}")
    return manifest
