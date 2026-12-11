"""Where one Python worker's scoring time goes: features (alignment included) vs the model.

Usage: profile_scoring.py <pairs parquet dir> [--n 50000]
Single process, single thread (run with NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1). Run with
the engine importable (PYTHONPATH=<engine zip>).
"""

import argparse
import cProfile
import pstats
import time

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pairs")
    p.add_argument("--n", type=int, default=50_000)
    args = p.parse_args()
    from crosswalk_engine.model import MatchModel
    from crosswalk_engine.scoring import pair_features, score_pairs

    pairs = pd.read_parquet(args.pairs).sample(args.n, random_state=0).reset_index(drop=True)
    model = MatchModel.load_bundled()
    score_pairs(pairs.head(200), model)  # compile
    t = time.perf_counter()
    score_pairs(pairs, model)
    total = time.perf_counter() - t
    t = time.perf_counter()
    pair_features(pairs)
    features = time.perf_counter() - t
    print(
        f"{args.n} pairs: score_pairs {total:.1f} s ({1000 * total / args.n:.3f} ms/pair), "
        f"pair_features {features:.1f} s ({100 * features / total:.0f}%)"
    )
    prof = cProfile.Profile()
    prof.enable()
    score_pairs(pairs.head(20_000), model)
    prof.disable()
    pstats.Stats(prof).sort_stats("tottime").print_stats(12)


if __name__ == "__main__":
    main()
