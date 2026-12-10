"""Copied from research/osm_drift_examples_2026-12 for the physical-feature study.

Changes: areas come from this folder's areas.csv (small boxes, not half-degree cells).
Original docstring follows.

Classify OSM highway ways that changed between two dated extracts of one area.

Lineage is by shared node pairs (edges), which survive splits and merges. Node moves
change a way's shape without bumping its version, so geometry is compared directly.
Usage: DRIFT_DATA=<extracts> DRIFT_OUT=<results> classify.py <area>; see README.md for the inputs.
"""

import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import osmium
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.strtree import STRtree

# highway values Overture publishes as road segments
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
region = sys.argv[1]
T = Transformer.from_crs(4326, EPSGS[region], always_xy=True)


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows = {}
        self.bad = 0

    def way(self, w):
        if w.tags.get("highway") not in HW or w.tags.get("area") == "yes":
            return
        try:
            c = [(n.lon, n.lat) for n in w.nodes]
        except osmium.InvalidLocationError:
            self.bad += 1
            return
        if len(c) < 2:
            return
        self.rows[w.id] = (
            w.version,
            tuple(n.ref for n in w.nodes),
            np.array(c),
            {t.k: t.v for t in w.tags},
        )


def load(which):
    h = H()
    h.apply_file(f"{D}/{region}_{which}.osm.pbf", locations=True)
    print(region, which, "ways", len(h.rows), "missing locations", h.bad, flush=True)
    return h.rows


def line(c):
    x, y = T.transform(c[:, 0], c[:, 1])
    return shapely.LineString(np.column_stack([x, y]))


def edges(nodes):
    return [(a, b) if a < b else (b, a) for a, b in zip(nodes[:-1], nodes[1:]) if a != b]


old, new = load("old"), load("new")
edge_old = collections.defaultdict(set)
for i, r in old.items():
    for e in edges(r[1]):
        edge_old[e].add(i)

rows = []
same = 0
for i, (ver, nodes, c, tags) in new.items():
    o = old.get(i)
    if o is not None and o[1] == nodes and o[2].shape == c.shape and np.array_equal(o[2], c):
        if o[3] == tags:
            same += 1
        else:
            rows.append(
                dict(
                    way_id=i,
                    kind="tags_only",
                    in_old=True,
                    class_changed=o[3].get("highway") != tags.get("highway"),
                    name_changed=o[3].get("name") != tags.get("name"),
                )
            )
        continue
    g = line(c)
    el = [
        (e, np.hypot(*(np.array(g.coords[k + 1]) - np.array(g.coords[k]))))
        for k, e in enumerate((a, b) if a < b else (b, a) for a, b in zip(nodes[:-1], nodes[1:]))
    ]
    tot = sum(m for _, m in el) or 1e-9
    par = collections.Counter()
    shared = 0.0
    for e, m in el:
        ps = edge_old.get(e)
        if ps:
            shared += m
            for p in ps:
                par[p] += m
    r = dict(
        way_id=i,
        in_old=o is not None,
        length_m=g.length,
        shared_edge_frac=shared / tot,
        parents=json.dumps([[int(p), round(v / tot, 4)] for p, v in par.most_common(8)]),
        n_parents=len(par),
        wkb=shapely.to_wkb(g),
        highway=tags.get("highway"),
        name=tags.get("name"),
        version=ver,
    )
    if o is not None:
        og = line(o[2])
        r.update(
            version_same=o[0] == ver,
            old_length_m=og.length,
            hausdorff_m=shapely.hausdorff_distance(og, g, densify=0.25),
            old_wkb=shapely.to_wkb(og),
            class_changed=o[3].get("highway") != tags.get("highway"),
            name_changed=o[3].get("name") != tags.get("name"),
        )
    rows.append(r)

df = pd.DataFrame(rows)
ch = df.kind.isna() if "kind" in df else pd.Series(True, index=df.index)

# New ids with no shared edges: redrawn over an old way, or genuinely new?
oid = list(old)
og = np.array([line(old[i][2]) for i in oid], dtype=object)
tree = STRtree(og)
cov = np.full(len(df), np.nan)
for k in np.flatnonzero(ch & ~df.in_old.astype(bool) & (df.shared_edge_frac < 0.5)):
    g = shapely.from_wkb(df.wkb.iat[k])
    near = tree.query(g.buffer(10))
    best = 0.0
    for m in near:  # best single old way covering it within 10 m
        best = max(best, g.intersection(og[m].buffer(10)).length / max(g.length, 1e-9))
        if best > 0.99:
            break
    cov[k] = best
df["old_cover_10m"] = cov


def kind(r):
    if isinstance(r.get("kind"), str):
        return r["kind"]
    if r["in_old"]:
        if r["hausdorff_m"] < 0.5 and abs(r["length_m"] - r["old_length_m"]) < 1:
            return "same_id_minor_geometry"
        ps = json.loads(r["parents"])
        own = next((v for p, v in ps if p == r["way_id"]), 0.0)
        if own > 0.95 and r["length_m"] < 0.95 * r["old_length_m"]:
            return "same_id_shortened"  # kept piece of a split, or trimmed
        if r["length_m"] > 1.05 * r["old_length_m"] and r["shared_edge_frac"] > 0.95:
            return "same_id_absorbed"  # merge survivor
        return "same_id_geometry_edit"
    if r["shared_edge_frac"] >= 0.5:
        return "new_id_from_split_or_merge"
    if r["old_cover_10m"] >= 0.8:
        return "new_id_over_old_way"  # redrawn, or a new parallel within 10 m
    return "new_id_new_road"


df["kind"] = [kind(r) for r in df.to_dict("records")]


def along(r):
    if r["kind"] != "new_id_over_old_way":
        return np.nan
    g = shapely.from_wkb(r["wkb"])
    best = 0.0
    for m in tree.query(g.buffer(10)):
        if g.intersection(og[m].buffer(10)).length / max(g.length, 1e-9) >= 0.8:
            a, b = sorted(
                (
                    og[m].project(shapely.Point(g.coords[0])),
                    og[m].project(shapely.Point(g.coords[-1])),
                )
            )
            best = max(best, (b - a) / max(g.length, 1e-9))
    return best


df["along"] = [along(r) for r in df.to_dict("records")]
gone = [i for i in old if i not in new]
edge_new = {e for r in new.values() for e in edges(r[1])}
surv = sum(1 for i in gone if np.mean([e in edge_new for e in edges(old[i][1])] or [0]) >= 0.5)
s = dict(
    region=region,
    old_ways=len(old),
    new_ways=len(new),
    identical=same,
    kinds=df.kind.value_counts().to_dict(),
    deleted_ids=len(gone),
    deleted_but_edges_survive=surv,
    geometry_changed_but_version_same=int((df.get("version_same") == True).sum()),  # noqa: E712
    km={k: round(v / 1000, 1) for k, v in df.groupby("kind").length_m.sum().items()},
    median_len_m=df.groupby("kind").length_m.median().dropna().round(1).to_dict(),
)
df.to_parquet(f"{OUT}/{region}_changes.parquet")
Path(f"{OUT}/{region}_summary.json").write_text(json.dumps(s, indent=2))
print(json.dumps(s, indent=1))
