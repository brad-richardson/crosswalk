"""The committed OSM-drift examples, with physical evidence added (read-only on labels/).

Drops pairs within 50 km of a holdout city or 10 km of a critical case, looks up each way's
November 2026 tags and each segment's Overture 2026-07-22.0 road_flags/level_rules, then
recomputes the 34 engine features from the stored geometry and adds physical deltas.
Usage: drift_examples.py <osm way parquet glob> <overture segment parquet glob> <cases dir> <out>
"""

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from common import (
    COUNTRY_REGION,
    excluded,
    load_case_points,
    lonlat_of,
    osm_flags_lr,
    osm_level_lr,
    overture_flags_lr,
    overture_level_lr,
)
from crosswalk_engine.contract import FEATURE_NAMES
from featurize import featurize


def main():
    ways_glob, seg_glob, cases_dir, out = sys.argv[1:5]
    d = pd.read_parquet("labels/auto/osm_drift/data.parquet")
    n0 = len(d)
    lon, lat = lonlat_of(d.ref_wkb.to_numpy(), d.epsg.to_numpy())
    drop = excluded(lon, lat, load_case_points(cases_dir))
    print(f"drift examples {n0}, dropped near holdout/critical cases {drop.sum()}")
    print(d[drop].groupby("area").size().to_dict())
    d = d[~drop].reset_index(drop=True)

    cache = out + ".lookup.parquet"
    if Path(cache).exists():
        tags, seg = (pd.read_parquet(cache + x) for x in ("", ".seg"))
    else:
        tags, seg = lookups(d, ways_glob, seg_glob)
        tags.to_parquet(cache)
        seg.to_parquet(cache + ".seg")
    print(
        f"tags for {len(tags)} of {d.way_id.nunique()} ways; "
        f"{len(seg)} of {d.gers_id.nunique()} segments"
    )
    d = d.merge(tags, on="way_id", how="left").merge(seg, on="gers_id", how="left")
    d["ref_names"] = [
        json.dumps(_plain(n), default=lambda o: None) if n is not None else None for n in d.names
    ]
    d["target_name"] = d.osm_name
    d["ref_flags_lr"] = [json.dumps(overture_flags_lr(v)) for v in d.road_flags]
    d["ref_level_lr"] = [json.dumps(overture_level_lr(v)) for v in d.level_rules]
    d["tgt_flags_lr"] = [json.dumps(osm_flags_lr(b, t)) for b, t in zip(d.osm_bridge, d.osm_tunnel)]
    d["tgt_level_lr"] = [json.dumps(osm_level_lr(x)) for x in d.osm_layer]
    stored = d[list(FEATURE_NAMES)].astype(float).copy()
    f = featurize(d, n_jobs=4)
    diff = (f[list(FEATURE_NAMES)] - stored).abs()
    same = np.isclose(f[list(FEATURE_NAMES)], stored, rtol=1e-6, atol=1e-6, equal_nan=True)
    print("engine vs stored features: rows identical", same.all(axis=1).mean().round(4))
    print(
        "columns differing (rows):",
        {c: int((~same[:, i]).sum()) for i, c in enumerate(FEATURE_NAMES) if (~same[:, i]).sum()},
    )
    print("max abs diff", diff.max().sort_values().tail(5).round(4).to_dict())
    keep = [
        c
        for c in d.columns
        if c not in FEATURE_NAMES and c not in ("names", "road_flags", "level_rules")
    ]
    r = pd.concat([d[keep], f], axis=1)
    r["source"] = "drift_examples"
    r["region"] = r.country.map(COUNTRY_REGION)
    r["y"] = (r.label == "match").astype(int)
    r["missing_tags"] = r.osm_version.isna()
    r.to_parquet(out)
    print(pd.crosstab([r.kind], r.label), r.region.value_counts().to_dict())


def lookups(d, ways_glob, seg_glob):
    con = duckdb.connect()
    con.execute("SET threads=3; SET memory_limit='8GB'")
    con.register("w", pd.DataFrame({"id": d.way_id.unique().astype("int64")}))
    tags = con.execute(
        f"""select id way_id, version osm_version, tags['bridge'] osm_bridge,
                   tags['tunnel'] osm_tunnel, tags['layer'] osm_layer, tags['name'] osm_name
            from read_parquet('{ways_glob}') semi join w using(id)"""
    ).df()
    con.register("g", pd.DataFrame({"id": d.gers_id.unique()}))
    seg = con.execute(
        f"""select id gers_id, names, road_flags, level_rules, subtype
            from read_parquet('{seg_glob}') semi join g using(id)"""
    ).df()
    return tags, seg


def _plain(v):
    from crosswalk.utils.physical import _plain as p

    return p(v)


if __name__ == "__main__":
    main()
