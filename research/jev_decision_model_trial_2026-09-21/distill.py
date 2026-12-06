"""Does cheap jev pseudo-labeling buy XGBoost anything under label scarcity?

Simulates the real regime: few human labels, unlimited unlabeled candidate pairs.
For a held-out test fold, train on N human labels vs N human + jev-pseudo-labeled rest.
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from crosswalk.matching.ml import DEFAULT_XGB_PARAMS, MLMatcher, create_segment_groups

HERE = os.path.dirname(__file__)
SEED = 42
rng = np.random.default_rng(SEED)

df = pd.read_parquet(os.path.join(HERE, "eval_df.parquet")).reset_index(drop=True)
matcher = MLMatcher()
X, y = matcher._extract_features_and_labels(df, binary=True)
X = matcher._cap_infinities(X)
groups = create_segment_groups(df).values
jev_choice = df["choice"].values
jev_pm = df["p_match"].values.astype(float)
jev_conf = df["confidence"].values.astype(float)


def fit(Xtr, ytr, w=None):
    n_neg, n_pos = (ytr == 0).sum(), (ytr == 1).sum()
    spw = n_neg / max(n_pos, 1)
    m = XGBClassifier(**DEFAULT_XGB_PARAMS, scale_pos_weight=spw, random_state=SEED, n_jobs=-1)
    m.fit(Xtr, ytr, sample_weight=w)
    return m


gkf = GroupKFold(n_splits=5)
BUDGETS = [250, 500, 1000, 2000]
rows = []

for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
    # keep folds segment-disjoint; sample human budget by segment group to stay honest
    tr_groups = np.unique(groups[tr])
    for budget in BUDGETS:
        perm = rng.permutation(tr_groups)
        sel, taken = [], 0
        for g in perm:
            idx = tr[groups[tr] == g]
            if taken >= budget:
                break
            sel.append(idx)
            taken += len(idx)
        human_idx = np.concatenate(sel)[:budget]
        rest_idx = np.setdiff1d(tr, human_idx)

        # (a) human only
        m_h = fit(X[human_idx], y[human_idx])
        p_h = m_h.predict_proba(X[te])[:, 1]

        # (b) human + jev pseudo-labels on the rest (jev never sees the human label)
        keep = jev_choice[rest_idx] != "unsure"
        ps_idx = rest_idx[keep]
        y_ps = (jev_choice[ps_idx] == "match").astype(int)
        Xtr = np.vstack([X[human_idx], X[ps_idx]])
        ytr = np.concatenate([y[human_idx], y_ps])
        w = np.concatenate([np.ones(len(human_idx)), np.full(len(ps_idx), 0.3)])
        m_p = fit(Xtr, ytr, w)
        p_p = m_p.predict_proba(X[te])[:, 1]

        # (c) human + jev pseudo-labels, confidence-gated (only confident pseudo-labels)
        hi = ps_idx[jev_conf[ps_idx] >= 0.75]
        y_hi = (jev_choice[hi] == "match").astype(int)
        Xtr2 = np.vstack([X[human_idx], X[hi]])
        ytr2 = np.concatenate([y[human_idx], y_hi])
        w2 = np.concatenate([np.ones(len(human_idx)), np.full(len(hi), 0.3)])
        m_c = fit(Xtr2, ytr2, w2)
        p_c = m_c.predict_proba(X[te])[:, 1]

        # (d) human only + jev score as an extra feature (no pseudo-labels)
        extra = np.column_stack([jev_pm, jev_conf])
        Xf = np.hstack([X, extra])
        m_f = fit(Xf[human_idx], y[human_idx])
        p_f = m_f.predict_proba(Xf[te])[:, 1]

        for name, p, n_extra in [
            ("human only", p_h, 0),
            ("+ jev pseudo (all)", p_p, len(ps_idx)),
            ("+ jev pseudo (conf>=.75)", p_c, len(hi)),
            ("+ jev score as feature", p_f, 0),
        ]:
            rows.append(
                {
                    "fold": fold,
                    "budget": budget,
                    "variant": name,
                    "AUC": roc_auc_score(y[te], p),
                    "F1": f1_score(y[te], (p >= 0.5).astype(int)),
                    "n_pseudo": n_extra,
                }
            )

res = pd.DataFrame(rows)
agg = res.groupby(["budget", "variant"])[["AUC", "F1", "n_pseudo"]].mean().reset_index()
pd.set_option("display.width", 200)
print("=== Label-scarcity distillation (mean over 5 segment-disjoint folds) ===")
for b in BUDGETS:
    sub = agg[agg.budget == b].sort_values("AUC", ascending=False)
    print(f"\n-- human budget = {b} labels")
    print(
        sub[["variant", "AUC", "F1", "n_pseudo"]].to_string(
            index=False, float_format=lambda v: f"{v:.4f}"
        )
    )
res.to_csv(os.path.join(HERE, "distill_results.csv"), index=False)
