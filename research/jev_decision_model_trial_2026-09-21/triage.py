"""Cold-start (leave-one-dataset-out) and triage value of jev."""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from xgboost import XGBClassifier

from crosswalk.matching.ml import DEFAULT_XGB_PARAMS, MLMatcher

HERE = os.path.dirname(__file__)
df = pd.read_parquet(os.path.join(HERE, "eval_df.parquet")).reset_index(drop=True)
matcher = MLMatcher()
X, y = matcher._extract_features_and_labels(df, binary=True)
X = matcher._cap_infinities(X)
ds = df["dataset"].values
p_xgb_oof = np.load(os.path.join(HERE, "p_xgb.npy"))

# ---------- A. cold start: train on all OTHER datasets, test on held-out dataset ----------
rows = []
for d in sorted(pd.Series(ds).value_counts().index):
    te = ds == d
    tr = ~te
    if te.sum() < 40 or y[te].nunique() if hasattr(y[te], "nunique") else len(np.unique(y[te])) < 2:
        pass
    if te.sum() < 40 or len(np.unique(y[te])) < 2:
        continue
    spw = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
    m = XGBClassifier(**DEFAULT_XGB_PARAMS, scale_pos_weight=spw, random_state=42, n_jobs=-1)
    m.fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    rows.append(
        {
            "dataset": d,
            "n": int(te.sum()),
            "xgb_coldstart_AUC": roc_auc_score(y[te], p),
            "jev_AUC": roc_auc_score(y[te], df["p_match"].values[te]),
            "xgb_F1": f1_score(y[te], (p >= 0.5).astype(int)),
            "jev_F1": f1_score(y[te], (df["choice"].values[te] == "match").astype(int)),
        }
    )
cs = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print("=== A. Cold start: XGBoost trained on 32 OTHER datasets vs jev zero-shot ===")
print(cs.sort_values("jev_AUC").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(
    f"\nmean  xgb_coldstart_AUC={cs.xgb_coldstart_AUC.mean():.4f}  jev_AUC={cs.jev_AUC.mean():.4f}"
)
print(
    f"datasets where jev beats cold-start XGBoost: {(cs.jev_AUC > cs.xgb_coldstart_AUC).sum()}/{len(cs)}"
)

# ---------- B. does jev flag XGBoost's mistakes? ----------
xgb_pred = (p_xgb_oof >= 0.5).astype(int)
wrong = (xgb_pred != y).astype(int)
print("\n=== B. Does jev disagreement/confidence flag XGBoost errors? ===")
print(f"XGBoost OOF error rate: {wrong.mean():.4f} ({wrong.sum()} of {len(y)})")
disagree = xgb_pred != (df["choice"].values == "match").astype(int)
print(f"jev disagrees with XGBoost on {disagree.sum()} pairs ({disagree.mean():.1%})")
print(f"  XGBoost error rate WHERE jev disagrees: {wrong[disagree].mean():.4f}")
print(f"  XGBoost error rate WHERE jev agrees:    {wrong[~disagree].mean():.4f}")
print(f"  lift: {wrong[disagree].mean() / max(wrong[~disagree].mean(), 1e-9):.1f}x")
print(
    f"AUC of jev-disagreement as an error detector: {roc_auc_score(wrong, disagree.astype(int)):.4f}"
)
lowconf = df["confidence"].values < 0.6
print(f"  XGBoost error rate where jev conf<0.6: {wrong[lowconf].mean():.4f} (n={lowconf.sum()})")

# ---------- C. can jev auto-label the easy cases? ----------
print("\n=== C. jev precision at high confidence (auto-label potential) ===")
for t in [0.5, 0.7, 0.8, 0.9, 0.95]:
    for side, mask in [
        ("match", (df["p_match"].values >= t)),
        (
            "no_match",
            (df["probs"].apply(lambda p: (p or {}).get("no_match", 0)).values >= t)
            if "probs" in df
            else None,
        ),
    ]:
        if mask is None or mask.sum() == 0:
            continue
        acc = (y[mask] == (1 if side == "match" else 0)).mean()
        print(f"  P({side})>={t}: n={mask.sum():5d} ({mask.mean():5.1%})  purity={acc:.4f}")
