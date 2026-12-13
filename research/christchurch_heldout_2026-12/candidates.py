"""Blocking-only candidate pairs for nz_christchurch_streets (no features, no model, no labels).

    candidates.py <target.parquet> <overture_segments.parquet> <out.parquet>

crosswalk.blocking.spatial_index.generate_candidates with the default search radius.
"""

import sys

import geopandas as gpd
import pandas as pd

from crosswalk.blocking.spatial_index import generate_candidates
from crosswalk.config import settings

target = gpd.read_parquet(sys.argv[1])
ref = gpd.read_parquet(sys.argv[2])
batch = generate_candidates(ref, target, target_id_column="id")
out = pd.DataFrame(
    {
        "gers_id": batch.ref_ids.astype(str),
        "target_id": batch.target_ids.astype(str),
        "distance_m": batch.distances,
        "heading_diff": batch.heading_diffs,
    }
).sort_values(["target_id", "gers_id"], ignore_index=True)
out.to_parquet(sys.argv[3], index=False)
per = out.groupby("target_id").size()
print(
    {
        "buffer_distance_m": settings.buffer_distance_m,
        "pairs": len(out),
        "targets_with_candidates": int(per.size),
        "targets": len(target),
        "gers_ids": int(out["gers_id"].nunique()),
        "pairs_per_target_median": float(per.median()),
    }
)
