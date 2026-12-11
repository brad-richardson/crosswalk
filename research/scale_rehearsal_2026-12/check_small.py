"""Small-stage checks: two runs agree, tiled link picking equals one call, Spark equals pandas.

Usage: check_small.py <run1 dir> <run2 dir> [--sample 5000]

1. pairs, scored and links of the two runs are identical, row for row (sorted by id and
   base_id; probabilities compared bit for bit).
2. links.pick_links over the whole area in one call (keep_dropped) gives the same
   drop_reason and group for every row as spark.pick_links_by_tile.
3. scoring.score_pairs in pandas, on a random sample of pairs, gives the same scores as
   spark.score_nearby_pairs.
Run with the engine importable (PYTHONPATH=<engine zip>).
"""

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

KEY = ["id", "base_id"]


def load(path, columns=None):
    return pd.read_parquet(path, columns=columns).sort_values(KEY).reset_index(drop=True)


def same(path_a: str, path_b: str) -> str:
    """Whether two outputs hold the same rows, compared as Arrow tables sorted by key."""
    a, b = (pq.read_table(p).sort_by([(k, "ascending") for k in KEY]) for p in (path_a, path_b))
    if a.num_rows != b.num_rows:
        return f"rows {a.num_rows} vs {b.num_rows}"
    differ = [c for c in a.column_names if not a.column(c).equals(b.column(c))]
    return f"columns differ: {differ}" if differ else f"identical ({a.num_rows} rows)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run1")
    p.add_argument("run2")
    p.add_argument("--sample", type=int, default=5000)
    args = p.parse_args()
    found = {}

    for name in ("pairs", "scored", "links"):
        why = same(f"{args.run1}/{name}", f"{args.run2}/{name}")
        found[f"repeat_{name}"] = why
        print(name, why, flush=True)

    from crosswalk_engine.links import pick_links
    from crosswalk_engine.model import MatchModel
    from crosswalk_engine.scoring import score_pairs

    scored = load(f"{args.run1}/scored")
    tiled = load(f"{args.run1}/links")
    t = time.time()
    one = pick_links(scored, 0.5, keep_dropped=True).sort_values(KEY).reset_index(drop=True)
    found["untiled_s"] = round(time.time() - t, 1)
    reason_same = (one["drop_reason"].fillna("link") == tiled["drop_reason"].fillna("link")).all()
    group_same = (one["group"].fillna("") == tiled["group"].fillna("")).all()
    found["tiled_vs_one_call"] = {
        "rows": len(one),
        "links_one_call": int(one["drop_reason"].isna().sum()),
        "links_tiled": int(tiled["drop_reason"].isna().sum()),
        "drop_reason_differs": int(
            (one["drop_reason"].fillna("link") != tiled["drop_reason"].fillna("link")).sum()
        ),
        "group_differs": int((one["group"].fillna("") != tiled["group"].fillna("")).sum()),
        "identical": bool(reason_same and group_same),
    }
    print(found["tiled_vs_one_call"], flush=True)

    pairs = load(f"{args.run1}/pairs")
    sample = pairs.sample(min(args.sample, len(pairs)), random_state=0).sort_values(KEY)
    local = score_pairs(sample, MatchModel.load_bundled()).reset_index(drop=True)
    spark = scored.merge(sample[KEY], on=KEY).sort_values(KEY).reset_index(drop=True)
    cols = ["probability", "raw_score", "start", "end", "base_start", "base_end"]
    diff = {
        c: float(np.nanmax(np.abs(local[c].to_numpy(float) - spark[c].to_numpy(float))))
        for c in cols
    }
    nan_same = all((local[c].isna() == spark[c].isna()).all() for c in cols)
    found["spark_vs_pandas_sample"] = {
        "pairs": len(sample),
        "max_abs_diff": diff,
        "nan_same": nan_same,
    }
    print(found["spark_vs_pandas_sample"], flush=True)
    json.dump(found, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
