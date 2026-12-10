"""Concatenate the per-area source-linked and ref-chain tables. Usage: merge_sets.py <data dir>"""

import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1])
allf = sorted(d.glob("src_*.parquet"))
for chains, out in ((True, "pairs_chain.parquet"), (False, "pairs_source.parquet")):
    files = [f for f in allf if f.stem.endswith("_chains") == chains]
    P = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    P.to_parquet(d / out)
    print(out, len(files), "areas", P.groupby("why").size().to_dict())
