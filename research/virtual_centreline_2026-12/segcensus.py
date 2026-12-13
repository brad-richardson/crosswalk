"""Census of today's exception links against the segment-pairing runs.

The same census as ``chains.census_city`` (whose per-city pair tables in ``out/census/`` it
reads): of the carriageway pairs arm A links on both sides, the share a run owns, by count
and metres, and the labelled matches on exception links that fall outside every run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def city(dataset: str, tag: str = "v3") -> dict:
    import segruns
    from common import SEEDS
    from linking import city_context

    f = segruns.city_runs(dataset, tag=tag)
    R = f["runs"]
    o = segruns.owned_pairs(R, f["members"], f["tapers"], f["length"], R["accepted"])
    own_set = set(zip(o["a"], o["b"]))
    pairs = pd.read_parquet(OUT / "census" / f"{dataset}_pairs.parquet")
    own = np.array([(a, b) in own_set for a, b in zip(pairs["seg_a"], pairs["seg_b"])], dtype=bool)
    lab = city_context(dataset)["labels"]
    match = set(lab["row"][lab["label"] == "match"])
    rows = []
    for s in SEEDS:
        reason = pd.read_parquet(OUT / "arm_a" / dataset / f"base_{s}.parquet")["reason"].to_numpy()
        both = (reason[pairs["row_a"]] == "linked") & (reason[pairs["row_b"]] == "linked")
        both &= pairs["dev"].to_numpy(bool)
        state: dict = {}
        for ra, rb, ow, b in zip(pairs["row_a"], pairs["row_b"], own, both):
            if b:
                for x in (ra, rb):
                    state[x] = state.get(x, False) or ow
        rows.append(
            {
                "dataset": dataset,
                "seed": s,
                "pairs": int(both.sum()),
                "owned": int((both & own).sum()),
                "m": float(pairs["shared_m"][both].sum()),
                "owned_m": float(pairs["shared_m"][both & own].sum()),
                "lab_on": sum(x in match for x in state),
                "lab_out": sum(x in match and not v for x, v in state.items()),
                "lab_out_rows": sorted(int(x) for x, v in state.items() if x in match and not v),
            }
        )
    return {"dataset": dataset, "rows": rows}


def report(cities: list[str], folder: Path) -> None:
    T = pd.DataFrame([r for d in cities for r in city(d)["rows"]])
    folder.mkdir(parents=True, exist_ok=True)
    T.drop(columns="lab_out_rows").to_csv(folder / "census.csv", index=False)
    g = T.groupby("seed")[["pairs", "owned", "m", "owned_m", "lab_on", "lab_out"]].sum()
    print(
        "share by count",
        round((g["owned"] / g["pairs"]).mean(), 3),
        "by metres",
        round((g["owned_m"] / g["m"]).mean(), 3),
        "labelled matches on",
        g["lab_on"].mean(),
        "outside",
        g["lab_out"].mean(),
    )
    by = T.groupby("dataset")[["pairs", "owned", "m", "owned_m", "lab_out"]].mean()
    by["share"] = (by["owned"] / by["pairs"]).round(3)
    print(by.round(1).to_string())
    print(T[T["lab_out"] > 0][["dataset", "seed", "lab_out_rows"]].to_string())
