"""What deciding one connected component costs, against deciding many in one call.

Spark's pick_links_by_tile decides rules 4 to 6 with applyInPandas grouped by component:
one pandas call of links.decide_links per component. This screens an area's scored pairs
once (links.screen_links), then times decide_links over all its candidates in one call,
and over a sample of its components one call each (as the Spark task makes them), and
checks both give the same answers.

Usage: profile_decide.py <scored parquet> [--sample 3000]   (PYTHONPATH=<engine zip>)
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from crosswalk_engine.links import MEASURED_COLUMNS, decide_links, screen_links
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scored")
    p.add_argument("--sample", type=int, default=3000)
    args = p.parse_args()
    scored = pd.read_parquet(args.scored)
    start = time.time()
    screened = screen_links(scored, 0.5)
    screen_s = time.time() - start
    candidates = screened[screened["drop_reason"].isna()].reset_index(drop=True)
    read = ["id", "base_id", *(["oneway"] if "oneway" in candidates else []), "drop_reason"]
    candidates = candidates[[*read, *MEASURED_COLUMNS]]
    roads, ri = np.unique(candidates["id"].astype(str), return_inverse=True)
    segments, si = np.unique(candidates["base_id"].astype(str), return_inverse=True)
    n = len(roads) + len(segments)
    graph = coo_matrix((np.ones(len(ri)), (ri, len(roads) + si)), shape=(n, n))
    label = connected_components(graph, directed=False)[1][ri]

    start = time.time()
    together = decide_links(candidates, 0.5, keep_dropped=True)
    together_s = time.time() - start

    rng = np.random.default_rng(0)
    labels = np.unique(label)
    chosen = rng.choice(labels, size=min(args.sample, len(labels)), replace=False)
    rows = {k: np.flatnonzero(label == k) for k in chosen}
    start = time.time()
    alone = []
    for k in chosen:
        frame = candidates.iloc[rows[k]].reset_index(drop=True)
        every = decide_links(frame, 0.5, keep_dropped=True)
        linked = every["drop_reason"].isna()
        every["_label"] = (
            ("r" + every["id"].astype(str))[linked]
            .groupby(every["component"][linked])
            .transform("min")
        )
        alone.append(every)
    alone_s = time.time() - start
    alone = pd.concat(alone)
    mine = together.iloc[np.concatenate([rows[k] for k in chosen])]
    same = (
        mine["drop_reason"].fillna("link").to_numpy()
        == alone["drop_reason"].fillna("link").to_numpy()
    ).all() and (mine["group"].fillna("").to_numpy() == alone["group"].fillna("").to_numpy()).all()
    print(
        json.dumps(
            {
                "pairs": len(scored),
                "screen_s": round(screen_s, 1),
                "candidates": len(candidates),
                "components": int(len(labels)),
                "decide_all_in_one_call_s": round(together_s, 2),
                "components_timed_alone": int(len(chosen)),
                "decide_alone_ms_per_component": round(1000 * alone_s / len(chosen), 2),
                "decide_alone_extrapolated_s": round(alone_s / len(chosen) * len(labels), 1),
                "same_answers": bool(same),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
