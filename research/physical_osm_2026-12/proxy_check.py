"""Do the physical deltas act as an "is this an OSM pair" switch on city labels?

Leave-one-region-out as experiment.py (r = 1, 3 seeds). City rows are split by whether the
dataset declares a physical domain (so the row carries a physical value). For arm C each city
row is scored as-is and with its physical values forced to NaN; arm B is the reference.
Usage: proxy_check.py <data dir> <out json>
"""

import json
import sys
from pathlib import Path

import numpy as np
from experiment import SEEDS, _fold, load, metrics
from joblib import Parallel, delayed


def main():
    d, out = Path(sys.argv[1]), sys.argv[2]
    D = load(d)
    regions = sorted(D.region.dropna().unique())
    res = Parallel(n_jobs=4)(
        delayed(_fold)(D, a, 1.0, s, r) for a in ("B", "C", "Cm") for s in SEEDS for r in regions
    )
    P = {k: np.zeros((len(SEEDS), len(D))) for k in ("B", "C", "C_nan", "Cm", "Cm_nan")}
    for arm, _, seed, te, p, pn in res:
        P[arm][SEEDS.index(seed), te] = p
        if pn is not None:
            P[f"{arm}_nan"][SEEDS.index(seed), te] = pn
    city = (D.set == "city").to_numpy()
    has = (
        D[["bridge_fraction_delta", "tunnel_fraction_delta", "vertical_nonzero_fraction_delta"]]
        .notna()
        .any(axis=1)
        .to_numpy()
    )
    informative = (
        (
            D[
                [
                    "bridge_fraction_delta",
                    "tunnel_fraction_delta",
                    "vertical_nonzero_fraction_delta",
                    "vertical_sign_delta",
                ]
            ]
            > 0
        )
        .any(axis=1)
        .to_numpy()
    )
    out_ = {}
    for name, m in (
        ("city_with_physical", city & has),
        ("city_with_physical_nonzero_delta", city & informative),
        ("city_without_physical", city & ~has),
    ):
        out_[name] = {k: metrics(D.y[m], v.mean(axis=0)[m]) for k, v in P.items()}
        out_[name]["datasets"] = D.dataset[m].value_counts().to_dict()
    Path(out).write_text(json.dumps(out_, indent=1, default=float))
    for k, v in out_.items():
        print(k, v["datasets"])
        for a in P:
            x = v[a]
            print(
                f"  {a:6s} n={x['n']} FM={x['false_matches']} missed={x['missed_matches']} f1={x['f1']}"
            )


if __name__ == "__main__":
    main()
