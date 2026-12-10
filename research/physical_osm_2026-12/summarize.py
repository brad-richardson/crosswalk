"""Join arm P to the engine arms and write the small results JSON plus markdown tables.

Arm P is the production model (Feb 2026, 28 features), scored outside this repository into
<data>/prod_out.parquet (pair_id, prod_probability, prod_join_pass, prod_prefilter_pass).
"P" is the model alone at 0.5; "P+prefilter" also requires production's own candidate join
and prefilter, as it runs today.
Usage: summarize.py <data dir> <results json>
"""

import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from canary import evaluate, load_cases
from experiment import DRIFT, load, metrics, readouts


def readouts_plus(D, p):
    """experiment.readouts plus the looser "conflict" negatives (any overlap, end touches too)."""
    out = readouts(D, p)
    loose = D.conflict & ~D.stacked & (D.y == 0)
    for name, m in (
        ("drift_conflict_not_stacked_neg", D.set.isin(DRIFT) & loose),
        ("ref_chain_conflict_not_stacked_neg", (D.set == "ref_chain") & loose),
        ("source_conflict_not_stacked_neg", (D.set == "source_linked") & loose),
    ):
        if m.any():
            out[name] = metrics(D.y[m], p[m.to_numpy()])
    return out


READS = [
    "ref_chain",
    "ref_chain_stacked_neg",
    "ref_chain_conflict_not_stacked_neg",
    "drift",
    "drift_examples",
    "drift_new",
    "drift_stacked_neg",
    "drift_conflict_not_stacked_neg",
    "city",
    "source_linked",
    "source_stacked_neg",
    "source_conflict_not_stacked_neg",
]


def main():
    d, out = Path(sys.argv[1]), sys.argv[2]
    E = json.loads((d / "experiment.json").read_text())
    D = load(d)
    E["counts"]["stacked_negatives"] = {
        s: int(n) for s, n in D[D.stacked & (D.y == 0)].groupby("set").size().items()
    }
    E["counts"]["conflict_negatives_not_stacked"] = {
        s: int(n) for s, n in D[D.conflict & ~D.stacked & (D.y == 0)].groupby("set").size().items()
    }
    res = {"counts": E["counts"], "readouts": {}, "sensitivity": {}, "proxy": {}, "canary": {}}
    po = d / "prod_out.parquet"
    if po.exists():
        Q = pd.read_parquet(po).set_index("pair_id")
        p = Q.prod_probability.reindex(D.key).to_numpy()
        gate = (Q.prod_join_pass.fillna(False) & Q.prod_prefilter_pass.fillna(False)).reindex(D.key)
        pf = np.where(gate.fillna(False).to_numpy(), p, np.where(np.isfinite(p), 0.0, np.nan))
        res["readouts"]["P"] = readouts_plus(D, p)
        res["readouts"]["P+prefilter"] = readouts_plus(D, pf)
    oof = pd.read_parquet(d / "oof.parquet").set_index("key").reindex(D.key)
    for k in ("A@1.0", "A2@1.0", "B@1.0", "C@1.0", "C6@1.0", "Cm@1.0"):
        res["readouts"][k.split("@")[0]] = readouts_plus(D, oof[k].to_numpy())
    res["sensitivity"] = {
        k: {r: v.get(r) for r in ("city", "drift", "ref_chain")} for k, v in E["oof"].items()
    }
    res["proxy"] = {
        k: {r: v.get(r) for r in ("city", "drift", "ref_chain", "drift_stacked_neg")}
        for k, v in E["proxy"].items()
    }
    res["city_per_seed_f1"] = {
        k: [round(m["f1"], 4) for m in v] for k, v in E["oof_per_seed_city"].items()
    }
    # Critical cases.
    cases = load_cases(d / "critical" / "cases")
    known = set(tomllib.loads((d / "critical" / "known_failures.toml").read_text()))
    canary = {
        a: {c: v >= 0.5 for c, v in r.items()} for a, r in E["canary"].items()
    }  # majority of seeds
    canary_frac = E["canary"]
    if po.exists():
        C = pd.read_parquet(d / "canary_pairs.parquet")
        pc = Q.prod_probability.reindex([f"canary:{i}" for i in C.index]).to_numpy()
        canary["P"] = {c: ok for c, (ok, _) in evaluate(cases, C, pc).items()}
    for a, r in canary.items():
        fails = {c for c, ok in r.items() if not ok}
        res["canary"][a] = {
            "road_cases": len(r),
            "pass": len(r) - len(fails),
            "newly_fail": sorted(fails - known),
            "newly_pass": sorted(known - fails),
            "seed_agreement": None
            if a == "P"
            else {c: canary_frac[a][c] for c in r if 0 < canary_frac[a][c] < 1},
        }
    res["importance_total_gain_share"] = E["importance_total_gain_share"]
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    cols = ["n", "matches", "false_matches", "false_match_rate", "precision", "recall", "f1", "auc"]
    for r in READS:
        rows = {a: v[r] for a, v in res["readouts"].items() if r in v}
        if rows:
            print(f"\n### {r}\n")
            print(pd.DataFrame(rows).T.reindex(columns=cols).round(4).to_string())
    print("\n### sensitivity (OSM weight ratio)\n")
    print(
        pd.DataFrame(
            {
                k: {f"{r} {m}": (v[r] or {}).get(m) for r in v for m in ("false_matches", "f1")}
                for k, v in res["sensitivity"].items()
            }
        )
        .T.round(4)
        .to_string()
    )
    print("\n### proxy\n")
    print(
        pd.DataFrame(
            {
                k: {f"{r} {m}": (v[r] or {}).get(m) for r in v for m in ("false_matches", "f1")}
                for k, v in res["proxy"].items()
            }
        )
        .T.round(4)
        .to_string()
    )
    print("\n### canary\n")
    print(json.dumps(res["canary"], indent=1))
    print(json.dumps(res["importance_total_gain_share"], indent=1))
    print(json.dumps(res["city_per_seed_f1"]))


if __name__ == "__main__":
    main()
