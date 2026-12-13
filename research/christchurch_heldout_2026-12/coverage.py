"""Overture coverage and class agreement for the Christchurch snapshot (no model, no labels).

    coverage.py <features.geojson> <overture_segments.parquet> <out.json>

Council lines In Service only. Metric CRS EPSG:32759 (UTM 59S).
- coverage: share of each council line within 10 m / 20 m of an Overture road segment
  (vehicle classes), summed by length; and lines with >= 80 % covered.
- class agreement: as for Sapporo (#527): length of vehicle-class Overture segments that
  overlap a 6 m buffer of each council line by more than 10 m, by Overture class, per
  RoadHierarchy value; also all classes (pedestrian tier included).
- divided carriageways: for each council line >= 50 m, the number of distinct Overture
  vehicle segments with >= 50 % of the council line's length running within 20 m of it,
  parallel (heading within 20 degrees). >= 2 such with oneway on both suggests a split pair.
"""

import json
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

VEHICLE = {
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "residential",
    "living_street",
    "unclassified",
    "service",
    "unknown",
}
CRS = 32759


def main(raw_path: str, ov_path: str, out_path: str) -> None:
    raw = gpd.read_file(raw_path)
    raw = raw[raw["ServiceStatus"] == "In Service"].to_crs(CRS).reset_index(drop=True)
    ov = gpd.read_parquet(ov_path).to_crs(CRS).reset_index(drop=True)
    ov_v = ov[ov["class"].isin(VEHICLE)].reset_index(drop=True)
    out: dict = {"council_lines_in_service": len(raw), "council_km": raw.length.sum() / 1000}
    out["overture_segments"] = len(ov)
    out["overture_class_counts"] = ov["class"].value_counts().to_dict()

    # Coverage: points every 5 m along each council line, covered when within d of an
    # Overture vehicle segment (STRtree dwithin); length share = covered point share.
    pts_lines = shapely.segmentize(raw.geometry.to_numpy(), 5.0)
    coords, owner = shapely.get_coordinates(pts_lines, return_index=True)
    pts = shapely.points(coords)
    tree = shapely.STRtree(ov_v.geometry.to_numpy())
    for d in (10, 20):
        hit = np.zeros(len(pts), bool)
        hit[np.unique(tree.query(pts, predicate="dwithin", distance=d)[0])] = True
        frac = pd.Series(hit).groupby(owner).mean().reindex(range(len(raw)), fill_value=0)
        lens = raw.length.to_numpy()
        out[f"covered_len_share_{d}m"] = float((frac.to_numpy() * lens).sum() / lens.sum())
        out[f"lines_80pct_within_{d}m"] = float((frac >= 0.8).mean())
        out[f"lines_80pct_within_{d}m_by_hierarchy"] = (
            (frac >= 0.8).groupby(raw["RoadHierarchy"]).mean().round(3).to_dict()
        )
        out[f"lines_none_within_{d}m"] = int((frac == 0).sum())

    # Class agreement (6 m buffer, > 10 m overlap)
    buf = gpd.GeoDataFrame(raw[["RoadHierarchy"]], geometry=raw.buffer(6, cap_style="flat"))
    for name, ref in (("vehicle", ov_v), ("all", ov)):
        j = gpd.sjoin(buf, ref[["class", "geometry"]], predicate="intersects")
        seg = ref.geometry.to_numpy()[j["index_right"].to_numpy()]
        overlap = shapely.length(shapely.intersection(seg, j.geometry.to_numpy()))
        j = j.assign(overlap=overlap)
        j = j[j["overlap"] > 10]
        tab = j.groupby(["RoadHierarchy", "class"])["overlap"].sum().unstack(fill_value=0)
        share = tab.div(tab.sum(axis=1), axis=0).round(3)
        out[f"class_share_{name}"] = {
            h: {c: v for c, v in row.items() if v >= 0.01} for h, row in share.iterrows()
        }

    # Divided carriageways
    def heading(g):
        c = shapely.get_coordinates(g)
        dx, dy = c[-1] - c[0]
        return np.degrees(np.arctan2(dy, dx)) % 180

    long = raw[raw.length >= 50].reset_index(drop=True)
    near = gpd.sjoin(
        gpd.GeoDataFrame(long[["RoadHierarchy"]], geometry=long.buffer(20, cap_style="flat")),
        ov_v[["class", "geometry"]],
        predicate="intersects",
    )
    lh = np.array([heading(g) for g in long.geometry])
    oh = np.array([heading(g) for g in ov_v.geometry])
    seg = ov_v.geometry.to_numpy()[near["index_right"].to_numpy()]
    inside = shapely.length(shapely.intersection(seg, near.geometry.to_numpy()))
    near = near.assign(inside=inside, li=near.index.to_numpy())
    dh = np.abs(lh[near["li"].to_numpy()] - oh[near["index_right"].to_numpy()])
    dh = np.minimum(dh, 180 - dh)
    near = near[(dh <= 20) & (near["inside"] >= 10)]
    # Per council line: parallel Overture length within 20 m relative to its own length.
    ratio = near.groupby("li")["inside"].sum() / long.length
    ratio = ratio.reindex(long.index, fill_value=0)
    long_h = long["RoadHierarchy"]
    out["parallel_len_ratio_median_by_hierarchy"] = (
        ratio.groupby(long_h).median().round(2).to_dict()
    )
    out["lines_parallel_ratio_ge_1_7_by_hierarchy"] = (
        (ratio >= 1.7).groupby(long_h).mean().round(3).to_dict()
    )
    # Oneway in the council data
    out["council_oneway_counts"] = (
        raw["OneWay"].fillna("null").replace("", "empty").value_counts().to_dict()
    )
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:])
