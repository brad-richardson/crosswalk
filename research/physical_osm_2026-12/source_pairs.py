"""Unchanged OSM ways x Overture candidates, labelled by Overture's segment `sources` (secondary set).

The way is the target, the Overture road segments the reference. Blocking is crosswalk's own
`generate_candidates` plus the pipeline's physical-overlap filter.

Truth (Overture 2026-07-22.0 `sources`, geometry records only, i.e. property ""):
  1  the segment records this way, at the way's current (2026-11-30) version, and at least
     80% of the engine's aligned stretch of the segment lies in the way's `between` range
  0  the segment records neither this way nor any way at another version: all its source
     ways are at their current version and its geometry is within 1 m of them
 drop anything else (partial cover, stale versions, geometry drift)
Only "clean" ways are sampled: recorded by Overture at their current version, geometry within
1 m of every segment cut from them. Ways with bridge/tunnel/layer/covered are oversampled.

Also writes <out>_chains.parquet: relation-shaped targets (clean ways sharing a `ref`, merged
into chains; the highway extract carries no relations), labelled the same way over member ways.

Usage: source_pairs.py <area> <osm pbf> <segment parquet> <out parquet> [n_jobs]
"""

import json
import sys
import time

import geopandas as gpd
import numpy as np
import osmium
import pandas as pd
import shapely
from common import (
    HERE,
    osm_flags_lr,
    osm_layer,
    osm_level_lr,
    overture_flags_lr,
    overture_level_lr,
)
from featurize import featurize
from pyproj import Transformer

from crosswalk.blocking import generate_candidates

HW = {
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
    "residential", "living_street", "service", "pedestrian", "footway", "path",
    "cycleway", "steps", "track", "bridleway", "road",
}  # fmt: skip
N_PHYSICAL, N_OTHER = 300, 300
SEED = 20261210
DRIFT_M = 1.0
INNER_M = 600.0
OVERLAP_MIN_M, OVERLAP_FLOOR_M = 5.0, 1.0  # features/pipeline.py's physical-overlap filter


def osm_class(tags):
    """Overture class and subclass for an OSM way (as the critical-case test maps them)."""
    h = tags.get("highway")
    cls, sub = h, None
    if h and h.endswith("_link"):
        cls, sub = h.removesuffix("_link"), "link"
    if h == "road":
        cls = "unknown"
    if h == "footway" and tags.get("footway") in ("sidewalk", "crossing"):
        sub = {"sidewalk": "sidewalk", "crossing": "crosswalk"}[tags["footway"]]
    if h == "service" and tags.get("service") in ("parking_aisle", "driveway", "alley"):
        sub = tags["service"]
    return cls, sub


class Ways(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows = []

    def way(self, w):
        if w.tags.get("highway") not in HW or w.tags.get("area") == "yes":
            return
        try:
            cc = [(n.lon, n.lat) for n in w.nodes]
        except osmium.InvalidLocationError:
            return
        if len(cc) > 1:
            self.rows.append((w.id, w.version, cc, {t.k: t.v for t in w.tags}))


def geometry_sources(sources):
    """{way id: (version, [between ranges])} from a segment's geometry source records."""
    out = {}
    for s in sources if sources is not None else []:
        rid = str(s.get("record_id") or "")
        if s.get("dataset") != "OpenStreetMap" or s.get("property") not in ("", None):
            continue
        if not rid.startswith("w") or "@" not in rid:
            continue
        wid, ver = (int(x) for x in rid[1:].split("@"))
        b = s.get("between")
        b = [0.0, 1.0] if b is None else [float(b[0]), float(b[1])]
        out.setdefault(wid, (ver, []))[1].append(b)
    return out


def covered_fraction(lo, hi, ranges):
    if hi <= lo:
        return 0.0
    tot = sum(max(0.0, min(hi, b) - max(lo, a)) for a, b in ranges)
    return min(tot / (hi - lo), 1.0)


def main():
    area, pbf, seg_path, out = sys.argv[1:5]
    nj = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    t0 = time.time()
    A = pd.read_csv(HERE / "areas.csv").set_index("area").loc[area]
    epsg = (32600 if A.lat >= 0 else 32700) + int((A.lon + 180) // 6) + 1
    T = Transformer.from_crs(4326, epsg, always_xy=True)

    def utm(g):
        return shapely.transform(g, lambda a: np.column_stack(T.transform(a[:, 0], a[:, 1])))

    h = Ways()
    h.apply_file(pbf, locations=True)
    W = pd.DataFrame(h.rows, columns=["way_id", "version", "cc", "tags"]).set_index("way_id")
    W["geom"] = utm(np.array([shapely.LineString(c) for c in W.cc], dtype=object))

    seg = pd.read_parquet(seg_path)
    seg = seg[seg.subtype == "road"].reset_index(drop=True)
    seg["geometry"] = utm(shapely.from_wkb(seg.geometry.map(bytes).to_numpy()))
    seg = seg[shapely.get_type_id(seg.geometry.to_numpy()) == 1].reset_index(drop=True)
    seg["src"] = [geometry_sources(s) for s in seg.sources]

    # A segment is clean when every geometry source way is at its recorded version and the
    # segment lies within DRIFT_M of those ways.
    cur = W.version.to_dict()
    clean = np.zeros(len(seg), bool)
    for i, (g, src) in enumerate(zip(seg.geometry, seg.src, strict=True)):
        if not src or any(cur.get(w) != v for w, (v, _) in src.items()):
            continue
        ways = shapely.union_all([W.geom[w] for w in src])
        clean[i] = shapely.distance(shapely.points(np.asarray(g.coords)), ways).max() <= DRIFT_M
    seg["clean"] = clean

    # Clean ways: recorded at their current version, and every segment citing them is clean.
    cites = {}
    for i, src in enumerate(seg.src):
        for w, (v, _) in src.items():
            cites.setdefault(w, []).append((i, v))
    ok_way = {
        w for w, lst in cites.items() if w in cur and all(v == cur[w] and clean[i] for i, v in lst)
    }
    xs = [
        T.transform(A.lon + dx * A.half_deg, A.lat + dy * A.half_deg)
        for dx in (-1, 1)
        for dy in (-1, 1)
    ]
    x0, x1 = sorted(p[0] for p in xs)[1:3]
    y0, y1 = sorted(p[1] for p in xs)[1:3]
    inner = shapely.box(x0 + INNER_M, y0 + INNER_M, x1 - INNER_M, y1 - INNER_M)
    inside = shapely.within(W.geom.to_numpy(), inner)
    pool = W[inside & W.index.isin(ok_way)].copy()
    phys = pool.tags.map(
        lambda t: (
            any(k in t and t[k] != "no" for k in ("bridge", "tunnel", "covered"))
            or osm_layer(t.get("layer")) != 0
        )
    )
    rng = np.random.default_rng(SEED)
    pick = lambda idx, n: list(rng.choice(idx, min(n, len(idx)), replace=False))  # noqa: E731
    sample = pick(pool.index[phys].to_numpy(), N_PHYSICAL) + pick(
        pool.index[~phys].to_numpy(), N_OTHER
    )
    S = W.loc[sample]
    print(
        f"{area}: ways {len(W)}, clean in inner box {len(pool)} ({int(phys.sum())} physical), "
        f"sampled {len(S)}; segments {len(seg)} ({clean.mean():.0%} clean)",
        flush=True,
    )
    ways_t = pd.DataFrame(
        {
            "tid": S.index.astype(str),
            "geom": S.geom.to_numpy(),
            "tags": S.tags.to_numpy(),
            "members": [{w} for w in S.index],
            "flags_lr": [osm_flags_lr(t.get("bridge"), t.get("tunnel")) for t in S.tags],
            "level_lr": [osm_level_lr(t.get("layer")) for t in S.tags],
            "way_id": S.index.to_numpy(),
        }
    )
    chains = ref_chains(W, ok_way, inner)
    print(f"ref chains: {len(chains)}", flush=True)
    for kind, targets, path in (
        ("source_linked", ways_t, out),
        ("ref_chain", chains, out.replace(".parquet", "_chains.parquet")),
    ):
        P = pairs_for(targets, seg, epsg, nj)
        P["source"] = kind
        P["area"], P["country"], P["region"] = area, area[:2], A.region
        P.to_parquet(path)
        print(kind, P.groupby("why").size().to_dict(), f"{time.time() - t0:.0f}s", flush=True)


def ref_chains(W, ok_way, inner, min_len=150.0, max_chains=150):
    """Relation-shaped targets: clean ways inside the box that share a `ref`, merged into chains.

    The highway extract has no relations, so a shared ref (route number) stands in for road
    route relations. Each chain carries per-member physical rules along its length.
    """
    rows = []
    cand = W[W.index.isin(ok_way)]
    refs = cand.tags.map(lambda t: t.get("ref"))
    for ref, grp in cand[refs.notna()].groupby(refs[refs.notna()]):
        geoms = shapely.intersection(grp.geom.to_numpy(), inner)
        merged = shapely.line_merge(shapely.union_all(geoms))
        parts = list(getattr(merged, "geoms", [merged]))
        for k, ch in enumerate(parts):
            if ch.geom_type != "LineString" or ch.length < min_len:
                continue
            members, flags, levels, lens = set(), [], [], {}
            for wid, g, tags in zip(grp.index, geoms, grp.tags, strict=True):
                if g.is_empty or not ch.buffer(0.5).contains(g):
                    continue
                pts = shapely.get_coordinates(g)
                a, b = sorted(ch.line_locate_point(shapely.points(pts[[0, -1]]), normalized=True))
                if b - a <= 0:
                    continue
                members.add(wid)
                lens[tags.get("highway")] = lens.get(tags.get("highway"), 0) + g.length
                fl = osm_flags_lr(tags.get("bridge"), tags.get("tunnel"))[0]["value"]
                flags.append({"between": [a, b], "value": fl})
                levels.append({"between": [a, b], "value": osm_layer(tags.get("layer"))})
            if len(members) < 2:
                continue  # a single way is the source-linked set's job
            top = max(lens, key=lens.get)
            first = next(t for t in grp.tags if t.get("highway") == top)
            rows.append(
                {
                    "tid": f"ref:{ref}:{k}",
                    "geom": ch,
                    "tags": {
                        "highway": top,
                        "name": first.get("name"),
                        **{x: first.get(x) for x in ("footway", "service")},
                    },
                    "members": members,
                    "flags_lr": flags,
                    "level_lr": levels,
                    "way_id": -1,
                }
            )
    df = pd.DataFrame(rows)
    if len(df) > max_chains:
        phys = df.flags_lr.map(lambda r: any(x["value"] for x in r)) | df.level_lr.map(
            lambda r: any(x["value"] for x in r)
        )
        df = pd.concat(
            [df[phys].head(max_chains // 2), df[~phys].sample(frac=1, random_state=SEED)]
        ).head(max_chains)
    return df.reset_index(drop=True)


def pairs_for(targets, seg, epsg, nj):
    if not len(targets):
        return pd.DataFrame()
    ref = gpd.GeoDataFrame(seg[["id"]], geometry=seg.geometry.to_numpy(), crs=epsg)
    tgt = gpd.GeoDataFrame({"id": targets.tid}, geometry=targets.geom.to_numpy(), crs=epsg)
    cb = generate_candidates(ref, tgt, ref_id_column="id", target_id_column="id")
    ri, ti = np.asarray(cb.ref_idxs), np.asarray(cb.target_idxs)
    rg, tg = seg.geometry.to_numpy()[ri], targets.geom.to_numpy()[ti]
    shorter = np.minimum(shapely.length(rg), shapely.length(tg))
    thr = np.maximum(OVERLAP_FLOOR_M, np.minimum(OVERLAP_MIN_M, shorter * 0.5))
    keep = shapely.length(shapely.intersection(rg, shapely.buffer(tg, OVERLAP_MIN_M))) >= thr
    ri, ti = ri[keep], ti[keep]
    print(f"candidates {len(cb)} -> {len(ri)} after overlap filter", flush=True)
    tags = [targets.tags.iat[k] for k in ti]
    cls = [osm_class(t) for t in tags]
    raw = lambda v: json.dumps(_plain(v), default=lambda o: None)  # noqa: E731
    P = pd.DataFrame(
        {
            "target_id": targets.tid.to_numpy()[ti],
            "way_id": targets.way_id.to_numpy()[ti],
            "gers_id": seg.id.to_numpy()[ri],
            "ref_wkb": shapely.to_wkb(seg.geometry.to_numpy()[ri]),
            "target_wkb": shapely.to_wkb(targets.geom.to_numpy()[ti]),
            "epsg": epsg,
            "ref_names": [raw(n) for n in seg.names.to_numpy()[ri]],
            "ref_class": seg["class"].to_numpy()[ri],
            "ref_subclass": seg.subclass.to_numpy()[ri],
            "target_name": [t.get("name") for t in tags],
            "target_class": [c[0] for c in cls],
            "target_subclass": [c[1] for c in cls],
            **{
                f"osm_{k}": [t.get(k) for t in tags]
                for k in ("bridge", "tunnel", "layer", "covered", "highway")
            },
            "ref_flags_lr": [
                json.dumps(overture_flags_lr(v)) for v in seg.road_flags.to_numpy()[ri]
            ],
            "ref_level_lr": [
                json.dumps(overture_level_lr(v)) for v in seg.level_rules.to_numpy()[ri]
            ],
            "tgt_flags_lr": [json.dumps(targets.flags_lr.iat[k]) for k in ti],
            "tgt_level_lr": [json.dumps(targets.level_lr.iat[k]) for k in ti],
            "ref_road_flags_raw": [raw(v) for v in seg.road_flags.to_numpy()[ri]],
            "ref_level_rules_raw": [raw(v) for v in seg.level_rules.to_numpy()[ri]],
        }
    )
    F = featurize(P, n_jobs=nj)
    P = pd.concat([P, F], axis=1)
    truth, why = [], []
    for r_i, k, bs, be in zip(ri, ti, P.ref_s, P.ref_e, strict=True):
        src, cl, members = seg.src.iat[r_i], seg.clean.iat[r_i], targets.members.iat[k]
        hit = [w for w in src if w in members]
        if not np.isfinite(bs):
            truth.append(-1), why.append("no_alignment")
        elif not cl:
            truth.append(-1), why.append("segment_not_clean")
        elif hit:
            ranges = [b for w in hit for b in src[w][1]]
            if covered_fraction(min(bs, be), max(bs, be), ranges) >= 0.8:
                truth.append(1), why.append("source")
            else:
                truth.append(-1), why.append("partial_source_cover")
        else:
            truth.append(0), why.append("other_source")
    P["truth"], P["why"] = truth, why
    P["n_geometry_sources"] = [len(seg.src.iat[i]) for i in ri]
    return P


def _plain(v):
    from crosswalk.utils.physical import _plain as p

    return p(v)


if __name__ == "__main__":
    main()
