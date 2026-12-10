"""Runtime per 1,000 targets: today's features for every blocking candidate (E0), against the
network alignment plus features with the path's stretches (N1), on one core.

Samples up to 1,000 labelled targets per set and scores every candidate within 50 m of each,
as the engine would. Usage: runtime.py <city|drift|thrissur> <out json>
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import shapely
from build import BLOCK_M, _lonlat_area, _osm_area, city_areas, osm_areas, thrissur_areas
from crosswalk_engine.features import Roads, compute_features
from netalign import Params, align_to_network, compute_features_with, to_alignment


def areas(which):
    if which == "city":
        for ds, tf, sf, L in city_areas():
            yield _lonlat_area(tf, sf, L, ds)
    elif which == "thrissur":
        for ds, tf, sf, L in thrissur_areas():
            yield _lonlat_area(tf, sf, L, ds)
    else:
        for a in osm_areas(which):
            yield _osm_area(*a)


def main():
    which, out = sys.argv[1], sys.argv[2]
    rng = np.random.default_rng(0)
    all_t = [(a, T, S, tk) for a, T, S, L in areas(which) for tk in T.tkey]
    pick = rng.choice(len(all_t), size=min(1000, len(all_t)), replace=False)
    by_area: dict[str, list] = {}
    for k in pick:
        a, T, S, tk = all_t[k]
        by_area.setdefault(a, [T, S, []])[2].append(tk)
    t_e0 = t_hmm = t_n1 = 0.0
    n_pairs = n_t = 0
    for T, S, tks in by_area.values():
        tree = shapely.STRtree(S.geom.to_numpy())
        tg = T.set_index("tkey")
        for tk in tks:
            t = tg.at[tk, "geom"]
            cand = tree.query(t, predicate="dwithin", distance=BLOCK_M)
            if not len(cand):
                continue
            lines = list(S.geom.to_numpy()[cand])
            ref = Roads(lines, list(S.names.to_numpy()[cand]), list(S["class"].to_numpy()[cand]))
            tgt = Roads([t] * len(cand), [tg.at[tk, "names"]] * len(cand),
                        [tg.at[tk, "class"]] * len(cand))  # fmt: skip
            a = time.perf_counter()
            compute_features(ref, tgt)
            b = time.perf_counter()
            res = align_to_network(t, lines, Params())
            c = time.perf_counter()
            over = [
                to_alignment(res.stretches[i], t.length, lines[i].length)
                if i in res.stretches
                else None
                for i in range(len(cand))
            ]
            compute_features_with(ref, tgt, over)
            d = time.perf_counter()
            t_e0, t_hmm, t_n1 = t_e0 + b - a, t_hmm + c - b, t_n1 + d - c
            n_pairs, n_t = n_pairs + len(cand), n_t + 1
    per_k = 1000 / n_t
    res = {
        "set": which,
        "targets": n_t,
        "pairs": n_pairs,
        "e0_features_s_per_1000_targets": t_e0 * per_k,
        "network_alignment_s_per_1000_targets": t_hmm * per_k,
        "n1_features_s_per_1000_targets": t_n1 * per_k,
        "n1_total_over_e0": (t_hmm + t_n1) / t_e0,
    }
    print(res)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
