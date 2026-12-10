"""Collect the experiment's results, how far path stretches move, and runtime into one JSON.

Usage: summarize.py <data dir> <out json>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from crosswalk_engine.contract import FEATURE_NAMES
from shipped import score

F = list(FEATURE_NAMES)


def stretch_stats(D: pd.DataFrame) -> dict:
    D = D[D.y >= 0]
    P = D[D.on_path]
    moved = np.maximum(
        (np.abs(P.e0_t0 - P.n1_t0) + np.abs(P.e0_t1 - P.n1_t1)) * P.target_length_m,
        (np.abs(P.e0_b0 - P.n1_b0) + np.abs(P.e0_b1 - P.n1_b1)) * P.base_length_m,
    )
    p0 = score(D[[f"e0_{f}" for f in F]].to_numpy())
    p1 = score(D[[f"n1_{f}" for f in F]].to_numpy())
    flip = (p0 >= 0.5) != (p1 >= 0.5)
    targets = D.drop_duplicates("tkey")
    return {
        "pairs": len(D),
        "targets": len(targets),
        "median_candidates_per_target": float(targets.n_candidates.median()),
        "on_path_share_of_matches": float(D[D.y == 1].on_path.mean()),
        "on_path_share_of_non_matches": float(D[D.y == 0].on_path.mean()),
        "stretch_moved_m_p50_p90_p99": [float(x) for x in np.nanpercentile(moved, [50, 90, 99])],
        "stretch_moved_over_5m_share": float((moved > 5).mean()),
        "shipped_decisions_changed_e0_to_n1": int(flip.sum()),
        "of_which_now_right": int((flip & ((p1 >= 0.5) == (D.y == 1))).sum()),
    }


def main():
    d, out = Path(sys.argv[1]), sys.argv[2]
    R = json.loads((d / "results.json").read_text())
    R["stretches"] = {
        s: stretch_stats(pd.read_parquet(d / f"{s}.parquet"))
        for s in ("city", "thrissur", "drift", "chain")
    }
    R["runtime"] = {
        s: json.loads((d / f"runtime_{s}.json").read_text())
        for s in ("city", "drift", "thrissur")
        if (d / f"runtime_{s}.json").exists()
    }
    Path(out).write_text(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    main()
