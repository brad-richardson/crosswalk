"""Build the labeled stitch edge table + per-group jev states."""

import os
from pathlib import Path

from crosswalk.resolver.train import _build_combined_table, _discover_specs

HERE = os.path.dirname(__file__)
specs = [s for s in _discover_specs(Path("."), Path("labels/stitching")) if s[1].exists()]
df, _, _ = _build_combined_table(specs)
print("edges", len(df), "groups", df["group_id"].nunique(), "datasets", df["dataset_id"].nunique())
print("available cols:", sorted(df.columns.tolist()))
df.to_parquet(os.path.join(HERE, "stitch_edges.parquet"))
