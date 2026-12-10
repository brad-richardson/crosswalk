"""Arms and readouts for the network-alignment experiment.

Feature variants (from build.py / canary.py): e0 = the engine's pair alignment (today);
n1 = the network path's stretch where the segment is on the path, e0 elsewhere; ns = n1 with
the target cut to its stretch ("sliced").

Arms:
- E0: the shipped engine model on e0 (today's engine).
- N1 / NS: the shipped model on n1 / ns (no retraining).
- E0r, N2, NS2: the shipped model's parameters retrained on city development labels
  (feature-study holdout and reserved datasets excluded) with e0, n1 or ns features.
- E0r+path (ablation): E0r plus one bit, whether the segment is on the target's path, to see
  how much of a gain is the path's membership rather than its stretches.

City labels are read out of region: per region, a model trained on the other regions scores
it (3 seeds, mean probability, raw score at 0.5, as the physical experiment). For "x on
e0-trained" the e0-trained fold model scores n1 / ns features (the no-retrain analogue).
The OSM pair sets, Thrissur and the canaries use calibrated probabilities at 0.5: the
shipped model as shipped, and the retrained arms as all-city models with an isotonic map
fitted on 5-fold segment-grouped out-of-fold city scores (as the shipped model is).

Usage: experiment.py <data dir> <cases dir> <out json> [workers]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from canary import evaluate, load_cases
from crosswalk_engine.contract import FEATURE_NAMES
from joblib import Parallel, delayed
from shipped import score as shipped_score
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

from crosswalk.config import SPARK_PORTABLE_XGB_PARAMS

FEATS = list(FEATURE_NAMES)
SEEDS = (0, 1, 2)
VARIANTS = ("e0", "n1", "ns")


def X(D, v):
    """Feature matrix of a variant; ``e0p`` is e0 plus the on-path bit (an ablation)."""
    if v == "e0p":
        return np.column_stack([X(D, "e0"), D.on_path.to_numpy(np.float32)])
    return D[[f"{v}_{f}" for f in FEATS]].to_numpy(np.float32)


def fit(Xtr, y, seed):
    pos = y.sum()
    m = xgb.XGBClassifier(
        **SPARK_PORTABLE_XGB_PARAMS,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
        tree_method="hist",
        scale_pos_weight=float((1 - y).sum() / pos),
    )
    m.fit(Xtr, y, verbose=False)
    return m


def metrics(y, p, thr=0.5):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    pred = p >= thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    neg = int((y == 0).sum())
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    return {
        "n": int(len(y)),
        "matches": int(y.sum()),
        "non_matches": neg,
        "wrong_matches": fp,
        "missed_matches": fn,
        "false_match_rate": fp / neg if neg else None,
        "recall": rec,
        "precision": prec,
        "f1": 2 * prec * rec / (prec + rec) if prec and rec else None,
    }


def _fold(D, train_v, test_vs, seed, region):
    reg = D.region.to_numpy()
    tr, te = np.flatnonzero(reg != region), np.flatnonzero(reg == region)
    m = fit(X(D, train_v)[tr], D.y.to_numpy()[tr], seed)
    return train_v, seed, te, {v: m.predict_proba(X(D, v)[te])[:, 1] for v in test_vs}


def city_loro(D, workers):
    regions = sorted(D.region.unique())
    jobs = [("e0", VARIANTS), ("n1", ("n1",)), ("ns", ("ns",)), ("e0p", ("e0p",))]
    res = Parallel(n_jobs=workers)(
        delayed(_fold)(D, tv, vs, s, r) for tv, vs in jobs for s in SEEDS for r in regions
    )
    P = {}
    for tv, seed, te, ps in res:
        for v, p in ps.items():
            P.setdefault((tv, v), np.zeros((len(SEEDS), len(D))))[SEEDS.index(seed), te] = p
    names = {("e0", "e0"): "E0r", ("e0", "n1"): "N1 (e0-trained)", ("e0", "ns"): "NS (e0-trained)",
             ("n1", "n1"): "N2", ("ns", "ns"): "NS2", ("e0p", "e0p"): "E0r + on-path bit"}  # fmt: skip
    out, probs = {}, {}
    for k, v in P.items():
        p = v.mean(axis=0)
        probs[names[k]] = p
        out[names[k]] = {
            "all": metrics(D.y, p),
            "per_seed_f1": [metrics(D.y, v[i])["f1"] for i in range(len(SEEDS))],
            "by_type": {t: metrics(D.y[g], p[g.to_numpy()]) for t, g in
                        ((t, D.type_group == t) for t in sorted(D.type_group.dropna().unique()))},
        }  # fmt: skip
    for v in VARIANTS:
        probs[f"shipped:{v}"] = shipped_score(X(D, v).astype(float))
        out[f"shipped on {v} (in-sample)"] = {"all": metrics(D.y, probs[f"shipped:{v}"])}
    return out, probs


def final_model(D, v, seed):
    """All-city model plus isotonic map from 5-fold segment-grouped OOF scores."""
    Xv, y = X(D, v), D.y.to_numpy()
    oof = np.zeros(len(D))
    for tr, te in GroupKFold(5).split(Xv, groups=D.seg_group.to_numpy()):
        oof[te] = fit(Xv[tr], y[tr], seed).predict_proba(Xv[te])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(oof, y)
    return fit(Xv, y, seed), iso


def _final(D, v, seed):
    return v, seed, final_model(D, v, seed)


def main():
    d, cases_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    t0 = time.time()
    city = pd.read_parquet(d / "city.parquet")
    results = {"counts": {}, "city_loro": {}, "sets": {}, "canary": {}}
    results["city_loro"], city_probs = city_loro(city, workers)
    print("city done", time.time() - t0, flush=True)

    finals = Parallel(n_jobs=workers)(
        delayed(_final)(city, v, s) for v in (*VARIANTS, "e0p") for s in SEEDS
    )
    models = {}
    for v, _s, mi in finals:
        models.setdefault(v, []).append(mi)

    def retrained(F, v):
        return np.mean(
            [iso.predict(m.predict_proba(X(F, v))[:, 1]) for m, iso in models[v]], axis=0
        )

    arms = {
        "E0": lambda F: shipped_score(X(F, "e0").astype(float)),
        "N1": lambda F: shipped_score(X(F, "n1").astype(float)),
        "NS": lambda F: shipped_score(X(F, "ns").astype(float)),
        "E0r": lambda F: retrained(F, "e0"),
        "N2": lambda F: retrained(F, "n1"),
        "NS2": lambda F: retrained(F, "ns"),
        "E0r+path": lambda F: retrained(F, "e0p"),
    }
    arm_variant = {
        "E0": "e0",
        "N1": "n1",
        "NS": "ns",
        "E0r": "e0",
        "N2": "n1",
        "NS2": "ns",
        "E0r+path": "e0",
    }
    per_pair = {}
    for name in ("thrissur", "drift", "chain"):
        F = pd.read_parquet(d / f"{name}.parquet")
        if name == "thrissur":
            F = F.sort_values("case").reset_index(drop=True)
        lab = F[F.y >= 0]
        results["counts"][name] = {"pairs": len(lab), "targets": int(lab.tkey.nunique()),
                                   "matches": int(lab.y.sum()),
                                   "on_path_matches": float(lab[lab.y == 1].on_path.mean()),
                                   "on_path_non_matches": float(lab[lab.y == 0].on_path.mean())}  # fmt: skip
        results["sets"][name] = {}
        for arm, fn in arms.items():
            p = fn(F)
            per_pair[(name, arm)] = p
            m = F.y.to_numpy() >= 0
            results["sets"][name][arm] = metrics(F.y[m], p[m])
            if name == "thrissur":
                results["sets"][name][arm]["per_case"] = {
                    c: round(float(x), 4) for c, x in zip(F.case, p, strict=True)
                }
            if name == "drift":
                results["sets"][name][arm]["by_kind"] = {
                    k: metrics(F.y[g & m], p[(g & m).to_numpy()])
                    for k, g in ((k, F.kind == k) for k in sorted(F.kind.dropna().unique()))
                }
    # Canaries: readout only.
    cases = load_cases(cases_dir)
    C = pd.read_parquet(d / "canary.parquet")
    for arm, fn in arms.items():
        r = evaluate(cases, C, fn(C), arm_variant[arm])
        results["canary"][arm] = {"pass": int(sum(r.values())), "of": len(r),
                                  "failing": sorted(k for k, v in r.items() if not v)}  # fmt: skip
    results["elapsed_s"] = time.time() - t0
    Path(out).write_text(json.dumps(results, indent=1, default=float))
    # Per-pair probabilities for diagnosis (data dir, not committed).
    pd.DataFrame({f"{a}": p for a, p in city_probs.items()}).assign(
        key=city.dataset + "|" + city.tkey + "|" + city.sid, y=city.y
    ).to_parquet(d / "city_probs.parquet")
    for name in ("thrissur", "drift", "chain"):
        pd.DataFrame({a: per_pair[(name, a)] for a in arms}).to_parquet(d / f"{name}_probs.parquet")
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
