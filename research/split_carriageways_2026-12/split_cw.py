"""Split carriageways and centrelines in link picking: sizing (E0) and prototypes (E2, E3).

Steps, each cached under ``out/`` (gitignored). Run from the repository root, after #574's
``picker_reeval.py`` has filled its ``out/`` (see README.md):

    python research/split_carriageways_2026-12/split_cw.py prep
    python research/split_carriageways_2026-12/split_cw.py e0
    python research/split_carriageways_2026-12/split_cw.py sample
    python research/split_carriageways_2026-12/split_cw.py e3
    python research/split_carriageways_2026-12/split_cw.py e2
    python research/split_carriageways_2026-12/split_cw.py siblings

Nothing here changes the engine, a model or a label.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from common import (
    CANDIDATE_MIN_P,
    OUT,
    PROFILE_POINTS,
    SEEDS,
    cities,
    join_nodes,
    load_engine,
    load_networks,
    load_pairs,
    log,
    profiles,
    project,
    segment_oneway,
    test_tile_roads,
    top_probability,
)

# --- prep ----------------------------------------------------------------------------------


def prep_city(dataset: str) -> str:
    """Candidates some seed scores >= 0.1, with spans in metres, travel and offset profiles."""
    from crosswalk_engine import links as L

    roads, segments = load_networks(dataset)
    road_lines, segment_lines = project(roads, segments)
    pairs = load_pairs(dataset)
    top = top_probability(dataset)
    rows = np.flatnonzero(top >= CANDIDATE_MIN_P)
    sub = pairs.iloc[rows]
    R = L._Lines.build(L.Network(list(roads["id"]), road_lines, roads["class"].to_numpy(object)))
    S = L._Lines.build(
        L.Network(list(segments["id"]), segment_lines, segments["class"].to_numpy(object))
    )
    road_travel = L._directions_of_travel(sub, "oneway")
    seg_travel = L._directions_of_travel(sub, "base_oneway")
    road = L._make_side(
        R, R.find(sub["id"].to_numpy()), sub[["start", "end"]].to_numpy(float), road_travel
    )
    seg = L._make_side(
        S,
        S.find(sub["base_id"].to_numpy()),
        sub[["base_start", "base_end"]].to_numpy(float),
        seg_travel,
    )
    same_way, left_mid = L._compare_lines(seg, road)
    prof, beyond = profiles(road_lines[road.row], road.start, road.end, segment_lines[seg.row])
    out = pd.DataFrame(
        {
            "row": rows,
            "id": sub["id"].to_numpy(),
            "base_id": sub["base_id"].to_numpy(),
            "road_row": road.row,
            "seg_row": seg.row,
            "t0": road.start,
            "t1": road.end,
            "s0": seg.start,
            "s1": seg.end,
            "road_len": road.length,
            "seg_len": seg.length,
            "road_travel": road_travel,
            "seg_travel": seg_travel,
            "travel": seg_travel * np.where(same_way, 1, -1),
            "left_mid": left_mid,
            "road_class": R.classes[road.row],
            "seg_class": S.classes[seg.row],
        }
    )
    for k in range(PROFILE_POINTS):
        out[f"l{k}"] = prof[:, k]
        out[f"b{k}"] = beyond[:, k]
    for seed in SEEDS:
        e = load_engine(dataset, seed).iloc[rows]
        out[f"p{seed}"] = e["probability"].to_numpy()
        out[f"r{seed}"] = e["drop_reason"].fillna("linked").to_numpy()
    test = test_tile_roads(dataset, roads)
    out["test_tile"] = test[road.row]
    folder = OUT / "prep"
    folder.mkdir(parents=True, exist_ok=True)
    out.to_parquet(folder / f"{dataset}.parquet")
    travel = segment_oneway(segments)
    joins = join_nodes(segment_lines, travel, S.classes)
    np.save(folder / f"{dataset}_joins.npy", joins)
    np.save(folder / f"{dataset}_segment_travel.npy", travel)
    np.save(folder / f"{dataset}_road_test.npy", test)
    return (
        f"{dataset}: {len(out)} candidates >= {CANDIDATE_MIN_P}, {len(joins)} joins, "
        f"{int(test.sum())} of {len(test)} roads in test tiles"
    )


def cmd_prep(args: argparse.Namespace) -> None:
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for message in pool.map(prep_city, args.cities):
            log(message)


def load_prep(dataset: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / "prep" / f"{dataset}.parquet")


def profile_of(c: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return (
        c[[f"l{k}" for k in range(PROFILE_POINTS)]].to_numpy(float),
        c[[f"b{k}" for k in range(PROFILE_POINTS)]].to_numpy(bool),
    )


# --- main ----------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("step")
    parser.add_argument("cities", nargs="*")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--variant", default="profile_slip", help="diffs: the variant")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data"), help="e5_tag: a checkout's data/"
    )
    parser.add_argument("--n", type=int, default=6, help="diffs: links drawn per change")
    args = parser.parse_args()
    args.cities = args.cities or cities()
    import e5
    import review
    import steps

    fn = {"prep": cmd_prep, **steps.STEPS, **e5.STEPS, **review.STEPS}[args.step]
    fn(args)


if __name__ == "__main__":
    main()
