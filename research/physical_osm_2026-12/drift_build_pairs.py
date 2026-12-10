"""Copied from research/osm_drift_examples_2026-12 for the physical-feature study.

Changes: areas come from this folder's areas.csv (small boxes, not half-degree cells); every changed way is kept (no per-type quota); the way's physical tags and the segment's physical rules are written with each pair.
Original docstring follows.

Changed OSM ways x Overture candidates, with the repo's own blocking and features.

Truth comes from node lineage (old node positions), not from the new geometry:
  1  the way's old footprint (its retained nodes where they were at the release) lies on the segment
  0  the way is >= 95% traced and none of its old footprint lies on the segment
 -1  unknown (untraced way, or marginal overlap)
`still` is the share of the nearby stretch of segment that its own OSM source ways still cover in
the new extract; select_examples.py turns still >= 0.9 into "no match" for ways with a new id.
Usage: DRIFT_DATA=<extracts> DRIFT_OUT=<results> build_pairs.py <area> [n_jobs]
"""

import json
import os
import sys
import time
from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import osmium
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.strtree import STRtree

from crosswalk.blocking import generate_candidates
from crosswalk.config import FEATURE_COLUMNS, FEATURE_VERSION
from crosswalk.features.pipeline import compute_features_parallel, prepare_worker_data
from crosswalk.fetch.overture import extract_lr_attributes
from crosswalk.utils.geometry import filter_to_linestrings
from crosswalk.utils.physical import _plain

_A = pd.read_csv(Path(__file__).with_name("areas.csv")).set_index("area")
# This study's areas are boxes around a centre; x, y = south-west corner, as the original.
AREAS = pd.DataFrame(
    {"x": _A.lon - _A.half_deg, "y": _A.lat - _A.half_deg, "side": 2 * _A.half_deg}, index=_A.index
)
EPSGS = {
    k: (32600 if r.y >= 0 else 32700) + int((r.x + r.side / 2 + 180) // 6) + 1
    for k, r in AREAS.iterrows()
}
D, OUT = os.environ["DRIFT_DATA"], os.environ["DRIFT_OUT"]


def main():
    region = sys.argv[1]
    NJ = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    EPSG = EPSGS[region]
    CTX = 500.0
    T = Transformer.from_crs(4326, EPSG, always_xy=True)
    HW = {
        "motorway",
        "motorway_link",
        "trunk",
        "trunk_link",
        "primary",
        "primary_link",
        "secondary",
        "secondary_link",
        "tertiary",
        "tertiary_link",
        "unclassified",
        "residential",
        "living_street",
        "service",
        "pedestrian",
        "footway",
        "path",
        "cycleway",
        "steps",
        "track",
        "bridleway",
        "road",
    }
    QUOTA = {  # noqa: F841  (kept from the original script; unused here, every pair is kept)
        "split_merge": 40,
        "along_old": 50,
        "across_old": 25,
        "new_road": 25,
        "geometry_edit": 50,
    }

    c = pd.read_parquet(f"{OUT}/{region}_changes.parquet")
    r0 = AREAS.loc[region]
    bx = [T.transform(x, y) for x in (r0.x, r0.x + r0.side) for y in (r0.y, r0.y + r0.side)]
    xs, ys = sorted(p[0] for p in bx), sorted(p[1] for p in bx)
    inner = shapely.box(xs[1] + 600, ys[1] + 600, xs[2] - 600, ys[2] - 600)
    c = c[c.wkb.notna()]
    c = c[shapely.within(shapely.from_wkb(c.wkb.values), inner)].copy()
    c["type"] = None
    c.loc[c.kind == "new_id_from_split_or_merge", "type"] = "split_merge"
    c.loc[(c.kind == "new_id_over_old_way") & (c.along > 0.8), "type"] = "along_old"
    c.loc[(c.kind == "new_id_over_old_way") & ~(c.along > 0.8), "type"] = "across_old"
    c.loc[c.kind == "new_id_new_road", "type"] = "new_road"
    c.loc[
        c.kind.isin(["same_id_geometry_edit", "same_id_shortened", "same_id_absorbed"]), "type"
    ] = "geometry_edit"
    S = pd.concat(
        [
            g  # every changed way
            for t, g in c[c.type.notna()].groupby("type")
        ]
    )
    S = S.set_index("way_id")
    want = set(S.index)
    parents = {i: [p for p, _ in json.loads(S.parents[i])] for i in want}
    need_old = want | {p for ps in parents.values() for p in ps}
    print(region, "sampled", S.type.value_counts().to_dict(), flush=True)

    def subclass(t):
        h = t["highway"]
        if h.endswith("_link"):
            return "link"
        if "crossing" in (t.get("footway"), t.get("path")):
            return "crosswalk"
        if t.get("cycleway") == "crossing":
            return "cycle_crossing"
        if t.get("footway") == "sidewalk":
            return "sidewalk"
        if h == "service" and t.get("service") in ("driveway", "alley", "parking_aisle"):
            return t["service"]
        return None

    class W(osmium.SimpleHandler):
        def __init__(s, only=None):
            super().__init__()
            s.only = only
            s.rows = []

        def way(s, w):
            if s.only is not None and w.id not in s.only:
                return
            if w.tags.get("highway") not in HW or w.tags.get("area") == "yes":
                return
            try:
                cc = [(m.lon, m.lat) for m in w.nodes]
            except osmium.InvalidLocationError:
                return
            if len(cc) > 1:
                s.rows.append(
                    (
                        w.id,
                        [m.ref for m in w.nodes],
                        np.array(cc),
                        {t.k: t.v for t in w.tags} | {"_v": w.version},
                    )
                )

    def utm(cc):
        return np.column_stack(T.transform(cc[:, 0], cc[:, 1]))

    t0 = time.time()
    o = W(need_old)
    o.apply_file(f"{D}/{region}_old.osm.pbf", locations=True)
    vq = (
        duckdb.connect()
        .execute(
            f"select distinct s.record_id from (select unnest(sources) s from '{D}/{region}_segment.parquet') where s.dataset='OpenStreetMap' and s.record_id like 'w%@%'"
        )
        .fetchall()
    )
    ovv = {tuple(map(int, x[0][1:].split("@"))) for x in vq}
    old = {i: (nd, utm(cc)) for i, nd, cc, t in o.rows if (i, t["_v"]) in ovv}
    print("old ways whose version Overture recorded:", len(old), "of", len(o.rows), flush=True)
    w = W()
    w.apply_file(f"{D}/{region}_new.osm.pbf", locations=True)
    G = np.array([shapely.LineString(utm(r[2])) for r in w.rows], dtype=object)
    ids = np.array([r[0] for r in w.rows])
    pos = {i: k for k, i in enumerate(ids)}
    samp = [pos[i] for i in S.index if i in pos]
    buf = shapely.buffer(G[samp], CTX, quad_segs=2)
    keep = np.unique(STRtree(G).query(buf, predicate="intersects")[1])
    R = [w.rows[k] for k in keep]
    tgt = gpd.GeoDataFrame(
        dict(
            id=[str(r[0]) for r in R],
            names=[{"primary": r[3]["name"]} if r[3].get("name") else None for r in R],
            **{
                "class": [
                    {"road": "unknown"}.get(r[3]["highway"], r[3]["highway"].removesuffix("_link"))
                    for r in R
                ]
            },
            subclass=[subclass(r[3]) for r in R],
            subtype="road",
        ),
        geometry=list(G[keep]),
        crs=EPSG,
    )
    nodes_new = {r[0]: r[1] for r in R}
    tags_new = {r[0]: r[3] for r in R}

    # Overture rows near the sample
    con = duckdb.connect()
    con.execute("LOAD spatial; SET threads=4; SET memory_limit='10GB'")
    bb = con.execute(
        f"select id, bbox.xmin x0, bbox.ymin y0, bbox.xmax x1, bbox.ymax y1 from '{D}/{region}_segment.parquet'"
    ).df()
    inv = Transformer.from_crs(EPSG, 4326, always_xy=True)
    bl = shapely.transform(buf, lambda a: np.column_stack(inv.transform(a[:, 0], a[:, 1])))
    hit = np.unique(
        STRtree(shapely.box(bb.x0, bb.y0, bb.x1, bb.y1)).query(bl, predicate="intersects")[1]
    )
    sel = bb.iloc[hit][["id"]]
    con.register("sel", sel)
    sub = f"{OUT}/{region}_segment_ctx.parquet"
    con.execute(
        f"copy (select s.* from '{D}/{region}_segment.parquet' s semi join sel using(id)) to '{sub}' (format parquet, compression zstd)"
    )
    raw = pd.read_parquet(sub)
    raw["geometry"] = shapely.from_wkb(raw["geometry"].map(bytes))
    ref = gpd.GeoDataFrame(raw, geometry="geometry", crs=4326)
    ref = ref.set_crs(4326) if ref.crs is None else ref
    ref = (
        extract_lr_attributes(filter_to_linestrings(ref, source_name=region))
        .to_crs(EPSG)
        .reset_index(drop=True)
    )
    print(f"context: {len(tgt)} ways, {len(ref)} segments, {time.time() - t0:.0f}s", flush=True)

    is_s = tgt.id.astype("int64").isin(want).to_numpy()
    sidx = np.flatnonzero(is_s)
    cand = list(
        generate_candidates(
            ref, tgt.iloc[sidx].reset_index(drop=True), ref_id_column="id", target_id_column="id"
        )
    )
    for p in cand:
        p.target_idx = int(sidx[p.target_idx])
    n_block = len(cand)
    res = prepare_worker_data(candidates=cand, reference=ref, target=tgt, n_jobs=NJ)
    cand = res.candidates
    fe = compute_features_parallel(cand, res.worker_data, n_jobs=NJ, sort_for_locality=True)
    print(
        f"candidates {n_block} -> {len(cand)} after overlap filter, {time.time() - t0:.0f}s",
        flush=True,
    )

    def footprint(i):
        """The way's retained sections at their old positions, and the traced share of its new length."""
        nd = nodes_new[i]
        g = np.asarray(G[pos[i]].coords)
        L = np.hypot(*np.diff(g, axis=0).T)
        parts, traced = [], np.zeros(len(L), bool)
        for p in dict.fromkeys(([i] if i in old else []) + parents[i]):
            if p not in old:
                continue
            on, oc = old[p]
            ix = {}
            for k, x in enumerate(on):
                ix.setdefault(x, k)
            if p == i:  # same way: consecutive retained nodes, even if
                kept = [
                    (k, ix[x]) for k, x in enumerate(nd) if x in ix
                ]  # nodes were inserted between
                prs = [(a, b) for a, b in zip(kept[:-1], kept[1:])]
            else:  # other parent: exact shared edges only
                prs = [
                    ((k, ix[nd[k]]), (k + 1, ix[nd[k + 1]]))
                    for k in range(len(nd) - 1)
                    if nd[k] in ix and nd[k + 1] in ix and abs(ix[nd[k]] - ix[nd[k + 1]]) == 1
                ]
            for (k0, j0), (k1, j1) in prs:
                if j0 == j1 or traced[k0:k1].all():
                    continue
                a, b = sorted((j0, j1))
                ol = np.hypot(*np.diff(oc[a : b + 1], axis=0).T).sum()
                if not 0.5 < ol / max(L[k0:k1].sum(), 1e-6) < 2:
                    continue  # not the same stretch
                parts.append(shapely.LineString(oc[a : b + 1]))
                traced[k0:k1] = True
        return shapely.union_all(parts) if parts else None, float(
            L[traced].sum() / max(L.sum(), 1e-9)
        )

    fp = {i: footprint(i) for i in S.index if i in pos}
    live = {int(r[0]): G[pos[r[0]]] for r in R}

    def still(t, sg, srcs):
        near = sg.intersection(t.buffer(10, cap_style="flat"))
        L = [live[k] for k in srcs if k in live]
        return (
            float(near.intersection(shapely.union_all(L).buffer(2)).length / near.length)
            if L and near.length > 0
            else 0.0
        )

    srcs = [
        {
            int(x["record_id"][1:].split("@")[0])
            for x in v
            if x["dataset"] == "OpenStreetMap" and str(x["record_id"]).startswith("w")
        }
        for v in ref.sources
    ]
    rows = []
    for p, f in zip(cand, fe.features_list):
        i = int(tgt.id.iat[p.target_idx])
        sg = ref.geometry.iat[p.ref_idx]
        F, tr = fp[i]
        ov = 0.0 if F is None else F.intersection(sg.buffer(1.0)).length
        m = min(F.length if F is not None else 0, sg.length)
        if ov >= 3 and (ov >= 20 or ov >= 0.5 * m) or (m > 0 and ov >= 0.8 * m):
            truth = 1
        elif tr >= 0.95 and ov < 2.5:
            truth = 0  # 2 x 1 m buffer = a perpendicular touch
        else:
            truth = -1
        rows.append(
            dict(
                region=region,
                way_id=i,
                gers_id=ref.id.iat[p.ref_idx],
                type=S.type[i],
                truth=truth,
                old_overlap_m=ov,
                traced=tr,
                ref_class=ref["class"].iat[p.ref_idx],
                ref_subclass=ref.subclass.iat[p.ref_idx],
                target_class=tgt["class"].iat[p.target_idx],
                target_subclass=tgt.subclass.iat[p.target_idx],
                hausdorff_way_m=S.hausdorff_m[i],
                rejected=f is None,
                still=still(tgt.geometry.iat[p.target_idx], sg, srcs[p.ref_idx])
                if S.type[i] in ("along_old", "across_old", "new_road")
                else np.nan,
                feature_error=bool((f or {}).get("_error")),
                ref_wkb=shapely.to_wkb(sg),
                target_wkb=shapely.to_wkb(tgt.geometry.iat[p.target_idx]),
                **{k: (f or {}).get(k, np.nan) for k in FEATURE_COLUMNS},
                **{
                    f"osm_{k}": tags_new[i].get(k)
                    for k in ("bridge", "tunnel", "layer", "level", "covered", "name", "highway")
                },
                osm_version=tags_new[i]["_v"],
                ref_names=json.dumps(_plain(ref.names.iat[p.ref_idx])),
                ref_road_flags_lr=json.dumps(_plain(ref.road_flags_lr.iat[p.ref_idx])),
                ref_level_lr=json.dumps(_plain(ref.level_lr.iat[p.ref_idx])),
                ref_subtype=ref.subtype.iat[p.ref_idx],
            )
        )
    P = pd.DataFrame(rows)
    P["feature_version"] = FEATURE_VERSION
    P.to_parquet(f"{OUT}/{region}_pairs.parquet")
    W_ = pd.DataFrame(dict(way_id=list(fp), traced=[v[1] for v in fp.values()]))
    W_["type"] = W_.way_id.map(S.type)
    W_["n_cand"] = W_.way_id.map(P.groupby("way_id").size()).fillna(0).astype(int)
    W_["n_pos"] = W_.way_id.map(P[P.truth == 1].groupby("way_id").size()).fillna(0).astype(int)
    W_.to_parquet(f"{OUT}/{region}_ways.parquet")
    print(pd.crosstab(P.type, P.truth).to_string())
    print(
        W_.groupby("type")
        .agg(
            ways=("way_id", "size"),
            traced_med=("traced", "median"),
            fully_traced=("traced", lambda x: (x >= 0.95).mean()),
            no_cand=("n_cand", lambda x: (x == 0).mean()),
            has_pos=("n_pos", lambda x: (x > 0).mean()),
        )
        .round(2)
        .to_string()
    )
    print(
        "rejected",
        int(P.rejected.sum()),
        "feature errors",
        int(P.feature_error.sum()),
        f"{time.time() - t0:.0f}s",
    )


if __name__ == "__main__":
    main()
