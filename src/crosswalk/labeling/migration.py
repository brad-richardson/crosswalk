"""Migrate labelled pairs onto a pinned snapshot (docs/FEATURE_STUDY.md, step 4).

A label is a verdict about a (reference segment, target feature) pair as the labeller
saw it: the stored ``labels/data`` geometries. When features are recomputed on a
newer snapshot, each side of the pair must still denote the same geometry there, or
the verdict no longer describes the pair the features see.

``migrate_labels`` decides, per stored pair and per side:

- **carry**: the id is in the snapshot and its geometry matches the stored one
  within tolerance;
- **re-id**: the id is gone, and exactly one snapshot feature matches the stored
  geometry within the same tolerance (a re-keyed but unchanged feature);
- **park**: anything else (moved, split, merged, ambiguous, or gone). Parked pairs
  get no features on that snapshot and are reported separately; they are never
  deleted or relabelled.

A pair is carried if both sides carry, re-id'd if neither side parks, and parked
otherwise. Two pairs that would land on the same snapshot pair are a collision: a
fully carried pair keeps the key and the others park.

The result is a mapping table (``labels/migrations/<snapshot_id>.parquet``) that
``crosswalk backfill --snapshot`` applies. Verdicts, ids and the stored geometry
are never rewritten.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MIGRATIONS_DIR = "migrations"
MIGRATION_SCHEMA_VERSION = 1

CARRY = "carry"
RE_ID = "re_id"
PARK = "park"


@dataclass(frozen=True)
class SideRules:
    """Tolerances for one side of a pair (reference or target)."""

    carry_max_hausdorff_m: float
    carry_max_length_change: float
    re_id_max_hausdorff_m: float
    re_id_max_length_change: float
    # Unique correspondence for re-ids: no other near-parallel snapshot feature
    # may lie within (stored->new offset + margin) of the stored geometry over
    # this share of its length; geometry alone picks a re-id, so it must not be
    # able to land on a twin. A carried id is its own identity evidence: there
    # the check only flags the pair for audit (a sidewalk 4 m from its street is
    # a distinct feature, not a switch). None disables the check.
    unique_margin_m: float | None
    # Carry also needs Hausdorff <= this share of the stored length: on a 5 m
    # junction stub a 2 m end shift turns it onto the cross street.
    carry_max_hausdorff_share: float | None = None
    unique_max_share: float = 0.5
    unique_max_heading_deg: float = 20.0


@dataclass(frozen=True)
class MigrationRules:
    """docs/FEATURE_STUDY.md D3. Targets are stricter: their files are re-fetched
    copies of the same data, so an honest match is near-exact."""

    ref: SideRules = SideRules(
        carry_max_hausdorff_m=5.0,
        carry_max_length_change=0.10,
        re_id_max_hausdorff_m=2.0,
        re_id_max_length_change=0.05,
        unique_margin_m=3.0,
        carry_max_hausdorff_share=0.25,
    )
    target: SideRules = SideRules(
        carry_max_hausdorff_m=1.0,
        carry_max_length_change=0.02,
        re_id_max_hausdorff_m=1.0,
        re_id_max_length_change=0.02,
        unique_margin_m=None,
    )
    # The target's projected interval on the reference, as fractions of the
    # reference length, may move at most this much between stored and snapshot.
    max_interval_shift: float = 0.10


def pairs_digest(labels_data_dir: Path, dataset: str) -> str | None:
    """sha256 over a dataset's stored pair keys and labeling-time geometry.

    Binds a migration to the stored pairs it was computed from. Only keys and
    geometry are hashed: live backfill legitimately rewrites names and topology.
    """
    import hashlib

    import shapely

    path = Path(labels_data_dir) / f"dataset={dataset}" / "data.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path, columns=["gers_id", "target_id", "ref_geometry", "target_geometry"])
    h = hashlib.sha256()
    rows = sorted(
        zip(
            df["gers_id"].astype(str),
            df["target_id"].astype(str),
            df["ref_geometry"],
            df["target_geometry"],
            strict=True,
        ),
        key=lambda r: (r[0], r[1]),
    )
    for gid, tid, rg, tg in rows:
        h.update(f"{gid}\x00{tid}\x00".encode())
        for g in (rg, tg):
            b = (
                g
                if isinstance(g, bytes | bytearray)
                else (shapely.to_wkb(g) if g is not None else b"")
            )
            h.update(len(b).to_bytes(8, "little"))
            h.update(bytes(b))
    return h.hexdigest()


def migration_path(labels_dir: Path, snapshot_id: str) -> Path:
    return Path(labels_dir) / MIGRATIONS_DIR / f"{snapshot_id}.parquet"


def _orientation_reversed(stored, live) -> bool:
    """True if ``live`` runs the opposite way to ``stored`` (start nearer stored end)."""
    import shapely

    s = shapely.get_coordinates(stored)
    v = shapely.get_coordinates(live)
    if len(s) < 2 or len(v) < 2:
        return False
    same = np.hypot(*(s[0] - v[0])) + np.hypot(*(s[-1] - v[-1]))
    flipped = np.hypot(*(s[0] - v[-1])) + np.hypot(*(s[-1] - v[0]))
    return bool(flipped < same)


def _hd_ratio(stored, live) -> tuple[float, float]:
    import shapely

    hd = float(shapely.hausdorff_distance(stored, live))
    ratio = live.length / stored.length if stored.length > 0 else np.nan
    return hd, float(ratio)


def _within(hd: float, ratio: float, max_hd: float, max_len_change: float) -> bool:
    return hd <= max_hd and np.isfinite(ratio) and abs(ratio - 1.0) <= max_len_change


def _axis_deg(geom) -> float:
    """Undirected end-to-end bearing in [0, 180)."""
    import shapely

    c = shapely.get_coordinates(geom)
    d = c[-1] - c[0]
    return float(np.degrees(np.arctan2(d[1], d[0])) % 180.0)


def _not_unique(stored_geom, chosen_id: str, offset_m: float, live, tree, rules: SideRules) -> bool:
    """True if another near-parallel snapshot feature runs within offset + margin
    of the stored geometry over at least ``unique_max_share`` of its length."""
    if rules.unique_margin_m is None:
        return False
    reach = offset_m + rules.unique_margin_m
    axis = _axis_deg(stored_geom)
    idx = tree.query(stored_geom.buffer(reach), predicate="intersects")
    for cid, g in zip(live.index[idx], live.geometry.iloc[idx], strict=True):
        if str(cid) == chosen_id:
            continue
        dh = abs(axis - _axis_deg(g))
        if min(dh, 180.0 - dh) > rules.unique_max_heading_deg:
            continue
        share = stored_geom.intersection(g.buffer(reach)).length / stored_geom.length
        if share >= rules.unique_max_share:
            return True
    return False


def _resolve_side(stored_geom, stored_id: str, live, tree, rules: SideRules) -> dict:
    """Carry / re-id / park one side of a pair against the snapshot.

    ``live`` is the snapshot's features indexed by id (projected); ``tree`` an
    STRtree over ``live.geometry`` in the same order.
    """
    import shapely

    out: dict = {
        "status": PARK,
        "reason": None,
        "new_id": None,
        "geom": None,
        "hausdorff_m": np.nan,
        "length_ratio": np.nan,
        "reversed": False,
        "n_candidates": 0,
        "successor_coverage": np.nan,
        "near_parallel": False,
    }
    if stored_geom is None or stored_geom.is_empty or stored_geom.length <= 0:
        out["reason"] = "no_stored_geometry"
        return out

    if stored_id in live.index:
        g = live.geometry.loc[stored_id]
        if isinstance(g, pd.Series):  # duplicate ids in the snapshot
            out["reason"] = "duplicate_id"
            return out
        hd, ratio = _hd_ratio(stored_geom, g)
        out.update(
            hausdorff_m=hd,
            length_ratio=ratio,
            reversed=_orientation_reversed(stored_geom, g),
            geom=g,
        )
        max_hd = rules.carry_max_hausdorff_m
        if rules.carry_max_hausdorff_share is not None:
            max_hd = min(max_hd, rules.carry_max_hausdorff_share * stored_geom.length)
        if not _within(hd, ratio, max_hd, rules.carry_max_length_change):
            out["reason"] = "geometry_changed"
        else:
            out.update(
                status=CARRY,
                new_id=stored_id,
                near_parallel=_not_unique(stored_geom, stored_id, hd, live, tree, rules),
            )
        return out

    # Id gone: look for a single unambiguous, unchanged successor.
    reach = max(rules.re_id_max_hausdorff_m, rules.carry_max_hausdorff_m)
    idx = tree.query(stored_geom.buffer(reach), predicate="intersects")
    out["n_candidates"] = len(idx)
    if len(idx) == 0:
        out.update(reason="missing", successor_coverage=0.0)
        return out
    cand = live.iloc[idx]
    scored = sorted(
        ((*_hd_ratio(stored_geom, g), str(cid), g) for cid, g in zip(cand.index, cand.geometry)),
        key=lambda t: (t[0], t[2]),
    )
    hd, ratio, cid, g = scored[0]
    second_hd = scored[1][0] if len(scored) > 1 else np.inf
    if _within(hd, ratio, rules.re_id_max_hausdorff_m, rules.re_id_max_length_change):
        if second_hd <= 2 * hd or second_hd <= rules.re_id_max_hausdorff_m:
            out["reason"] = "ambiguous"
        elif int((live.index == cid).sum()) > 1:
            out["reason"] = "duplicate_id"
        elif _not_unique(stored_geom, cid, hd, live, tree, rules):
            out["reason"] = "not_unique"
        else:
            out.update(
                status=RE_ID,
                new_id=cid,
                geom=g,
                hausdorff_m=hd,
                length_ratio=ratio,
                reversed=_orientation_reversed(stored_geom, g),
            )
            return out
    else:
        out["reason"] = "missing"
    buf = stored_geom.buffer(reach)
    covered = shapely.union_all(cand.geometry.intersection(buf).buffer(reach).to_numpy())
    out["successor_coverage"] = float(stored_geom.intersection(covered).length / stored_geom.length)
    return out


def _interval_on(ref, target) -> tuple[float, float]:
    """The target's endpoints projected onto ``ref``, as sorted length fractions."""
    import shapely

    coords = shapely.get_coordinates(target)
    a = ref.line_locate_point(shapely.Point(coords[0]), normalized=True)
    b = ref.line_locate_point(shapely.Point(coords[-1]), normalized=True)
    return (min(a, b), max(a, b))


def _resolve_collisions(df: pd.DataFrame) -> pd.DataFrame:
    """Park pairs that would share a snapshot key with another pair."""
    live = df["status"] != PARK
    key = (df["s1_gers_id"].astype(str) + "\x00" + df["s1_target_id"].astype(str)).where(live)
    dup = live & key.duplicated(keep=False)
    for k in key[dup].unique():
        rows = df.index[live & (key == k)]
        carried = [i for i in rows if df.at[i, "status"] == CARRY]
        keep = carried[0] if len(carried) == 1 else None
        for i in rows:
            if i != keep:
                df.at[i, "status"] = PARK
                df.at[i, "reason"] = "collision"
    return df


def migrate_dataset(
    dataset: str,
    stored: pd.DataFrame,
    overture_path: Path,
    target_path: Path | None,
    epsg: int,
    rules: MigrationRules,
) -> pd.DataFrame:
    """Migration rows for one dataset's stored pairs (``labels/data`` frame)."""
    import geopandas as gpd
    import shapely

    from ..utils.geometry import filter_to_linestrings, flatten_to_linestring

    def load(path: Path):
        gdf = gpd.read_parquet(path, columns=["id", "geometry"])
        gdf = filter_to_linestrings(gdf, source_name=path.name)
        gdf["id"] = gdf["id"].astype(str)
        gdf = gdf.to_crs(epsg).set_index("id")
        return gdf

    def project(wkb_or_geom):
        # Flatten like backfill does for stored geometry, so a multi-part stored
        # line is compared as the line features would actually use.
        geoms = [
            flatten_to_linestring(shapely.from_wkb(g) if isinstance(g, bytes | bytearray) else g)
            for g in wkb_or_geom
        ]
        return gpd.GeoSeries(geoms, crs="EPSG:4326").to_crs(epsg).to_numpy()

    ref = load(overture_path)
    ref_tree = shapely.STRtree(ref.geometry.to_numpy())
    tgt = load(target_path) if target_path is not None else None
    tgt_tree = shapely.STRtree(tgt.geometry.to_numpy()) if tgt is not None else None

    ref_geoms = project(stored["ref_geometry"])
    tgt_geoms = project(stored["target_geometry"])

    rows = []
    for i, (gid, tid) in enumerate(zip(stored["gers_id"], stored["target_id"], strict=True)):
        gid, tid = str(gid), str(tid)
        r = _resolve_side(ref_geoms[i], gid, ref, ref_tree, rules.ref)
        if tgt is None:
            t = {"status": PARK, "reason": "no_target_file", "new_id": None}
        else:
            t = _resolve_side(tgt_geoms[i], tid, tgt, tgt_tree, rules.target)
        interval_shift = np.nan
        pair_reason = None
        if r["status"] != PARK and t["status"] != PARK:
            # The pair must keep its relative orientation and aligned interval.
            if r["reversed"] != t["reversed"]:
                pair_reason = "pair_orientation_changed"
            else:
                old = _interval_on(ref_geoms[i], tgt_geoms[i])
                new = _interval_on(r["geom"], t["geom"])
                if r["reversed"]:
                    new = (1.0 - new[1], 1.0 - new[0])
                interval_shift = float(max(abs(old[0] - new[0]), abs(old[1] - new[1])))
                if interval_shift > rules.max_interval_shift:
                    pair_reason = "pair_interval_changed"
        if pair_reason is not None:
            status = PARK
            reason = pair_reason
        elif r["status"] == PARK or t["status"] == PARK:
            status = PARK
            reason = "; ".join(
                f"{side}_{s['reason']}"
                for side, s in (("ref", r), ("target", t))
                if s["status"] == PARK
            )
        else:
            status = CARRY if (r["status"] == CARRY and t["status"] == CARRY) else RE_ID
            reason = None
        rows.append(
            {
                "dataset": dataset,
                "gers_id": gid,
                "target_id": tid,
                "status": status,
                "reason": reason,
                "s1_gers_id": r["new_id"] if status != PARK else None,
                "s1_target_id": t["new_id"] if status != PARK else None,
                "ref_status": r["status"],
                "ref_hausdorff_m": r["hausdorff_m"],
                "ref_length_ratio": r["length_ratio"],
                "ref_reversed": r["reversed"],
                "ref_n_candidates": r["n_candidates"],
                "ref_successor_coverage": r["successor_coverage"],
                "ref_near_parallel": r.get("near_parallel", False),
                "target_status": t["status"],
                "target_hausdorff_m": t.get("hausdorff_m", np.nan),
                "target_length_ratio": t.get("length_ratio", np.nan),
                "target_reversed": t.get("reversed", False),
                "interval_shift": interval_shift,
            }
        )
    df = pd.DataFrame(rows)
    if len(df):
        df = _resolve_collisions(df)
        parked = df["status"] == PARK
        df.loc[parked, ["s1_gers_id", "s1_target_id"]] = None
    return df


def migrate_labels(
    snapshot_dir: Path,
    labels_dir: Path,
    *,
    rules: MigrationRules | None = None,
    datasets: list[str] | None = None,
    log=print,
) -> tuple[pd.DataFrame, dict]:
    """Build the mapping table for every stored pair against a snapshot.

    Returns the table and a summary dict (counts by dataset and status, the
    snapshot's manifest hash, the rules). Writes nothing.
    """
    from .snapshot import MANIFEST_NAME, load_snapshot, sha256_file

    rules = rules or MigrationRules()
    snapshot_dir = Path(snapshot_dir)
    manifest = load_snapshot(snapshot_dir)
    data_root = Path(labels_dir) / "data"
    wanted = datasets or sorted(manifest.datasets)
    frames = []
    for ds in wanted:
        entry = manifest.datasets.get(ds)
        part = data_root / f"dataset={ds}" / "data.parquet"
        if entry is None or not part.exists():
            log(f"  {ds}: skipped ({'not in snapshot' if entry is None else 'no stored pairs'})")
            continue
        stored = pd.read_parquet(
            part, columns=["gers_id", "target_id", "ref_geometry", "target_geometry"]
        )
        ov = snapshot_dir / entry["overture"]
        tp = snapshot_dir / entry["target"] if entry.get("target") else None
        df = migrate_dataset(ds, stored, ov, tp, manifest.utm_epsg[entry["overture"]], rules)
        counts = df["status"].value_counts().to_dict()
        log(f"  {ds}: {len(df)} pairs {counts}")
        frames.append(df)
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    summary = {
        "schema_version": MIGRATION_SCHEMA_VERSION,
        "snapshot_id": manifest.snapshot_id,
        "manifest_sha256": sha256_file(snapshot_dir / MANIFEST_NAME),
        "rules": asdict(rules),
        "n_pairs": int(len(table)),
        "by_status": table["status"].value_counts().to_dict() if len(table) else {},
        "by_reason": table["reason"].value_counts().to_dict() if len(table) else {},
        "pairs_sha256": {ds: pairs_digest(data_root, ds) for ds in wanted},
    }
    return table, summary


def write_migration(table: pd.DataFrame, summary: dict, labels_dir: Path) -> Path:
    path = migration_path(labels_dir, summary["snapshot_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    table.sort_values(["dataset", "gers_id", "target_id"]).to_parquet(path, index=False)
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return path


def load_migration(labels_dir: Path, snapshot_id: str, manifest_sha256: str) -> pd.DataFrame | None:
    """The mapping table for a snapshot, or None if the labels have none.

    Raises if the table was built against a different manifest.
    """
    path = migration_path(labels_dir, snapshot_id)
    if not path.exists():
        return None
    summary = json.loads(path.with_suffix(".json").read_text())
    if summary.get("manifest_sha256") != manifest_sha256:
        raise ValueError(
            f"{path} was built for a different {snapshot_id} manifest; re-run "
            "`crosswalk snapshot migrate`"
        )
    table = pd.read_parquet(path)
    table.attrs["summary"] = summary
    return table


def parked_label_keys(
    labels_dir: Path, strict: bool = True, datasets: set[str] | None = None
) -> tuple[str | None, pd.DataFrame]:
    """The snapshot the feature store was computed from, and the pairs parked there.

    Reads every ``labels/features/dataset=*/snapshot.json``. Returns ``(None, empty)``
    when no partition is marked (live features). Otherwise all partitions must come
    from one snapshot (``strict``: raise if some are unmarked or differ), and the
    parked (dataset, gers_id, target_id) keys of that snapshot's migration are
    returned, so training can leave them out instead of failing on missing features.
    """
    from .feature_store import SNAPSHOT_MARKER
    from .snapshot import sha256_file

    empty = pd.DataFrame(columns=["dataset", "gers_id", "target_id"])
    features_dir = Path(labels_dir) / "features"
    markers = {}
    unmarked = []
    for part in sorted(features_dir.glob("dataset=*")):
        if not (part / "data.parquet").exists():
            continue
        ds = part.name.split("=", 1)[1]
        if datasets is not None and ds not in datasets:
            continue
        mp = part / SNAPSHOT_MARKER
        if mp.exists():
            markers[ds] = json.loads(mp.read_text())
        else:
            unmarked.append(ds)
    if not markers:
        return None, empty
    ids = {m["snapshot_id"] for m in markers.values()}
    if strict and (len(ids) > 1 or unmarked):
        raise ValueError(
            f"feature partitions mix snapshots {sorted(ids)} and live data "
            f"({len(unmarked)} unmarked, e.g. {unmarked[:3]}); re-run `crosswalk snapshot migrate` "
            "and `crosswalk backfill --snapshot` for every dataset (or `crosswalk backfill "
            "--unmark-snapshot` to go back to live features)"
        )
    snapshot_id = sorted(ids)[0]
    path = migration_path(labels_dir, snapshot_id)
    used = {m.get("migration_sha256") for m in markers.values()}
    if not path.exists():
        if strict and used - {None}:
            raise ValueError(f"features used a migration for {snapshot_id}, but {path} is gone")
        return snapshot_id, empty
    if strict and used - {None} and used != {sha256_file(path)}:
        raise ValueError(
            f"features were computed under a different {snapshot_id} migration than {path}; "
            "re-run the snapshot backfill"
        )
    table = pd.read_parquet(path)
    parked = table.loc[table["status"] == PARK, ["dataset", "gers_id", "target_id"]]
    return snapshot_id, parked.astype(str)


def drop_parked_labels(labels: pd.DataFrame, labels_dir: Path, *, strict: bool) -> pd.DataFrame:
    """Leave out labels parked by the feature store's snapshot migration.

    Training joins labels to features; parked pairs deliberately have none.
    Scoped to the datasets present in ``labels``. A no-op for live stores.
    """
    from loguru import logger

    if len(labels) == 0 or "dataset" not in labels.columns:
        return labels
    snapshot_id, parked = parked_label_keys(
        labels_dir, strict=strict, datasets=set(labels["dataset"].dropna().astype(str))
    )
    if not len(parked):
        return labels
    keys = labels[["dataset", "gers_id", "target_id"]].astype(str)
    is_parked = (
        keys.merge(parked.drop_duplicates(), how="left", indicator=True)["_merge"] == "both"
    ).to_numpy()
    if is_parked.any():
        logger.info(
            f"Leaving out {int(is_parked.sum())} labels parked by the {snapshot_id} migration"
        )
    return labels[~is_parked].reset_index(drop=True)
