"""Arms A, A2, B, C, C6 (engine model family, shipped engine parameters), out of region.

Leave-one-region-out over city and OSM rows jointly: for each region R, a model trained on
every training row outside R scores every row in R (city labels, drift pairs, source-linked
pairs, ref chains). OSM pairs never come from the held-out region, so an OSM area near a
city can't leak into its fold.

Arms (training sets): A city; A2 city + committed OSM-drift examples; B city + drift (committed
and new) + source-linked; C = B + 4 physical deltas; C6 = B + 6 physical primitives.
OSM weight: total OSM weight = r x city weight (r in 0.25, 1, 4); in B/C it is split evenly
between drift and source-linked pairs. Ref chains are never trained on.
Final models (all regions, r = 1) are calibrated (isotonic on 5-fold segment-grouped OOF over
city rows, as the shipped model) and scored on the critical cases.
Usage: experiment.py <data dir> <out json> [workers]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from canary import evaluate, load_cases
from common import PHYS_ALL, PHYS_DELTAS, stacked
from crosswalk_engine.contract import FEATURE_NAMES
from joblib import Parallel, delayed
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from crosswalk.config import SPARK_PORTABLE_XGB_PARAMS

BASE = list(FEATURE_NAMES)
ARMS = {
    "A": ((), BASE),
    "A2": (("drift_examples",), BASE),
    "B": (("drift_examples", "drift_new", "source_linked"), BASE),
    "C": (("drift_examples", "drift_new", "source_linked"), BASE + list(PHYS_DELTAS)),
    "C6": (("drift_examples", "drift_new", "source_linked"), BASE + list(PHYS_ALL)),
    # Cm: as C, but half the OSM training rows have their physical values hidden (NaN), so the
    # model keeps a geometry-only rule for targets that carry no physical domain.
    "Cm": (("drift_examples", "drift_new", "source_linked"), BASE + list(PHYS_DELTAS)),
}
MASK_SHARE = 0.5


def features(D, arm, seed):
    """The arm's feature matrix; for Cm, physical values hidden on half the OSM rows."""
    X = D[ARMS[arm][1]].to_numpy(np.float32)
    if arm == "Cm":
        rng = np.random.default_rng(1000 + seed)
        hide = (D.set != "city").to_numpy() & (rng.random(len(D)) < MASK_SHARE)
        X[hide, len(BASE) :] = np.nan
    return X


RATIOS = (0.25, 1.0, 4.0)
SEEDS = (0, 1, 2)
DRIFT = ("drift_examples", "drift_new")
STACK_HAUSDORFF_M, STACK_MIN_OVERLAP_M, STACK_MIN_COVERAGE = 10.0, 20.0, 0.2


def load(d: Path) -> pd.DataFrame:
    city = pd.read_parquet(d / "city.parquet")
    parts = [city.assign(set="city", key=[f"city:{i}" for i in city.index])]
    for name, f in (
        ("drift_examples", "pairs_drift_examples.parquet"),
        ("drift_new", "pairs_drift_new.parquet"),
        ("source_linked", "pairs_source.parquet"),
        ("ref_chain", "pairs_chain.parquet"),
    ):
        if not (d / f).exists():
            print("missing", f)
            continue
        P = pd.read_parquet(d / f)
        P["key"] = [f"{name}:{i}" for i in P.index]
        if "why" in P:  # source-linked and ref chains: drop ambiguous pairs
            P = P[P.truth >= 0]
            P["y"] = P.truth.astype(int)
        parts.append(P.assign(set=name))
    cols = ["key", "set", "y", "region", "dataset", "area", "kind", "seg_group", *BASE, *PHYS_ALL]  # noqa: E501
    D = pd.concat([p.reindex(columns=cols) for p in parts], ignore_index=True)
    # A physical conflict: bridge, tunnel or vertical state differs over half the overlap.
    D["conflict"] = [stacked(r) for r in D[list(PHYS_DELTAS)].to_dict("records")]
    D.loc[D.set == "city", "conflict"] = False
    # Stacked: a conflict between lines that really lie one over the other in plan, not two
    # consecutive pieces of a road touching at a junction.
    D["stacked"] = D.conflict & (
        (D.mean_hausdorff_distance_m <= STACK_HAUSDORFF_M)
        & (D.aligned_length_m >= STACK_MIN_OVERLAP_M)
        & (D.min_coverage >= STACK_MIN_COVERAGE)
    )
    D["y"] = D.y.astype(int)
    return D


def weights(D: pd.DataFrame, train: np.ndarray, sets, r: float) -> np.ndarray:
    w = np.zeros(len(D))
    city = train & (D.set == "city").to_numpy()
    w[city] = 1.0
    groups = []
    if "source_linked" in sets:
        groups = [
            D.set.isin([s for s in sets if s in DRIFT]).to_numpy(),
            (D.set == "source_linked").to_numpy(),
        ]
    elif sets:
        groups = [D.set.isin(sets).to_numpy()]
    for g in groups:
        m = train & g
        if m.any():
            w[m] = r * city.sum() / len(groups) / m.sum()
    return w


def fit(X, y, w, seed):
    pos = (w * y).sum()
    params = {
        **SPARK_PORTABLE_XGB_PARAMS,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": seed,
        "n_jobs": 1,
        "tree_method": "hist",
        "scale_pos_weight": float((w * (1 - y)).sum() / pos) if pos else 1.0,
    }
    m = xgb.XGBClassifier(**params)
    m.fit(X, y, sample_weight=w, verbose=False)
    return m


def _fold(D, arm, r, seed, region):
    sets, feats = ARMS[arm]
    reg = D.region.to_numpy()
    train = (reg != region) & D.set.isin(("city", *sets)).to_numpy()
    w = weights(D, train, sets, r)
    tr = np.flatnonzero(w > 0)
    te = np.flatnonzero(reg == region)
    m = fit(features(D, arm, seed)[tr], D.y.to_numpy()[tr], w[tr], seed)
    Xte = D[feats].to_numpy(np.float32)[te]
    p = m.predict_proba(Xte)[:, 1]
    pn = None
    if arm in ("C", "C6", "Cm"):
        Xn = Xte.copy()
        Xn[:, len(BASE) :] = np.nan
        pn = m.predict_proba(Xn)[:, 1]
    return arm, r, seed, te, p, pn


def metrics(y, p, thr=0.5):
    y, p = np.asarray(y), np.asarray(p)
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    pred = p >= thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    neg, n = int((y == 0).sum()), len(y)
    out = {
        "n": n,
        "matches": int(y.sum()),
        "false_matches": fp,
        "missed_matches": fn,
        "false_match_rate": fp / neg if neg else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }
    out["f1"] = (
        2 * out["precision"] * out["recall"] / (out["precision"] + out["recall"])
        if out["precision"] and out["recall"]
        else None
    )
    if 0 < y.sum() < n:
        out["auc"] = roc_auc_score(y, p)
        out["logloss"] = log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))
    return out


def readouts(D, p):
    sel = {
        "city": D.set == "city",
        "drift": D.set.isin(DRIFT),
        "drift_examples": D.set == "drift_examples",
        "drift_new": D.set == "drift_new",
        "drift_stacked_neg": D.set.isin(DRIFT) & D.stacked & (D.y == 0),
        "ref_chain": D.set == "ref_chain",
        "ref_chain_stacked_neg": (D.set == "ref_chain") & D.stacked & (D.y == 0),
        "source_linked": D.set == "source_linked",
        "source_stacked_neg": (D.set == "source_linked") & D.stacked & (D.y == 0),
    }
    return {k: metrics(D.y[m], p[m.to_numpy()]) for k, m in sel.items() if m.any()}


def final_models(D, arm, seed, r=1.0):
    """All-region model plus an isotonic map from city OOF (segment-grouped 5-fold)."""
    sets, feats = ARMS[arm]
    X, y = features(D, arm, seed), D.y.to_numpy()
    train = D.set.isin(("city", *sets)).to_numpy()
    city = np.flatnonzero((D.set == "city").to_numpy())
    oof = np.full(len(D), np.nan)
    for _, te_c in GroupKFold(5).split(city, groups=D.seg_group.to_numpy()[city]):
        tr = train.copy()
        tr[city[te_c]] = False
        w = weights(D, tr, sets, r)
        idx = np.flatnonzero(w > 0)
        oof[city[te_c]] = fit(X[idx], y[idx], w[idx], seed).predict_proba(X[city[te_c]])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(oof[city], y[city])
    w = weights(D, train, sets, r)
    idx = np.flatnonzero(w > 0)
    return fit(X[idx], y[idx], w[idx], seed), iso, feats


def main():
    d, out = Path(sys.argv[1]), sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    D = load(d)
    print(D.groupby(["set", "y"]).size().unstack().to_string())
    print("stacked negatives:", D[D.stacked & (D.y == 0)].groupby("set").size().to_dict())
    regions = sorted(D.region.dropna().unique())
    jobs = [("A", 1.0)] + [(a, r) for a in ("A2", "B", "C", "C6", "Cm") for r in RATIOS]
    res = Parallel(n_jobs=workers, verbose=5)(
        delayed(_fold)(D, a, r, s, reg) for a, r in jobs for s in SEEDS for reg in regions
    )
    P, PN = {}, {}
    for arm, r, seed, te, p, pn in res:
        P.setdefault((arm, r), np.zeros((len(SEEDS), len(D))))[SEEDS.index(seed), te] = p
        if pn is not None:
            PN.setdefault((arm, r), np.zeros((len(SEEDS), len(D))))[SEEDS.index(seed), te] = pn
    results = {"counts": {}, "oof": {}, "oof_per_seed_f1_city": {}, "proxy": {}, "canary": {}}
    for k, v in P.items():
        name = f"{k[0]}@{k[1]}"
        results["oof"][name] = readouts(D, v.mean(axis=0))
        results["oof_per_seed_city"] = results.get("oof_per_seed_city", {})
        results["oof_per_seed_city"][name] = [
            metrics(D.y[D.set == "city"], v[i][(D.set == "city").to_numpy()])
            for i in range(len(SEEDS))
        ]
    for k, v in PN.items():
        results["proxy"][f"{k[0]}@{k[1]}_physical_forced_nan"] = readouts(D, v.mean(axis=0))
    oof = pd.DataFrame({f"{a}@{r}": v.mean(axis=0) for (a, r), v in P.items()})
    oof["key"], oof["set"], oof["y"] = D.key, D.set, D.y
    oof.to_parquet(d / "oof.parquet")

    # Critical cases and importance: all-region models, r = 1.
    cases = load_cases(d / "critical" / "cases")
    C = pd.read_parquet(d / "canary_pairs.parquet")
    imp = {}
    for arm in ARMS:
        runs = []
        for seed in SEEDS:
            m, iso, feats = final_models(D, arm, seed)
            prob = iso.predict(m.predict_proba(C[feats].to_numpy(np.float32))[:, 1])
            runs.append({k: v[0] for k, v in evaluate(cases, C, prob).items()})
            g = m.get_booster().get_score(importance_type="total_gain")
            tot = sum(g.values())
            imp.setdefault(arm, []).append(
                {f: g.get(f"f{i}", g.get(f, 0.0)) / tot for i, f in enumerate(feats)}
            )
        results["canary"][arm] = {cid: sum(r[cid] for r in runs) / len(runs) for cid in runs[0]}
    results["importance_total_gain_share"] = {
        a: pd.DataFrame(v).mean().sort_values(ascending=False).head(12).round(4).to_dict()
        for a, v in imp.items()
    }
    results["counts"] = {
        "by_set_label": {
            f"{s}|{y}": int(n) for (s, y), n in D.groupby(["set", "y"]).size().items()
        },
        "stacked_negatives": {
            s: int(n) for s, n in D[D.stacked & (D.y == 0)].groupby("set").size().items()
        },
        "by_region_set": {
            f"{r}|{s}": int(n) for (r, s), n in D.groupby(["region", "set"]).size().items()
        },
    }
    Path(out).write_text(json.dumps(results, indent=1, default=float))
    print("done")


if __name__ == "__main__":
    main()
