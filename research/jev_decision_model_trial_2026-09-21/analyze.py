"""Fair comparison: out-of-fold XGBoost (repo machinery) vs zero-shot jev, and jev-as-feature."""

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from crosswalk.matching.ml import DEFAULT_XGB_PARAMS, MLMatcher, create_segment_groups

HERE = os.path.dirname(__file__)
SEED, FOLDS = 42, 5

corpus = pd.read_parquet(os.path.join(HERE, "corpus.parquet"))
jev = pd.DataFrame([json.loads(l) for l in open(os.path.join(HERE, "jev_results.jsonl"))])  # noqa: E741, SIM115
jev["p_match"] = jev["probs"].apply(lambda p: (p or {}).get("match", np.nan))
jev["p_unsure"] = jev["probs"].apply(lambda p: (p or {}).get("unsure", np.nan))
jev = jev.drop_duplicates("key")[
    ["dataset", "gers_id", "target_id", "noul", "choice", "p_match", "p_unsure", "confidence"]
]

df = corpus.merge(jev, on=["dataset", "gers_id", "target_id"], how="inner").reset_index(drop=True)
print(f"evaluated pairs: {len(df)}  ({df['label'].value_counts().to_dict()})")

matcher = MLMatcher()
X, y = matcher._extract_features_and_labels(df, binary=True)
X = matcher._cap_infinities(X)
groups = create_segment_groups(df).values
gkf = GroupKFold(n_splits=FOLDS)


def oof(Xm):
    p = np.zeros(len(y), dtype=float)
    for tr, te in gkf.split(Xm, y, groups):
        spw = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
        m = XGBClassifier(**DEFAULT_XGB_PARAMS, scale_pos_weight=spw, random_state=SEED, n_jobs=-1)
        m.fit(Xm[tr], y[tr])
        p[te] = m.predict_proba(Xm[te])[:, 1]
    return p


def report(name, prob, thresh=0.5):
    pred = (prob >= thresh).astype(int)
    return {
        "model": name,
        "AUC": roc_auc_score(y, prob),
        "acc": accuracy_score(y, pred),
        "F1": f1_score(y, pred),
        "prec": precision_score(y, pred, zero_division=0),
        "rec": recall_score(y, pred, zero_division=0),
    }


rows = []
p_xgb = oof(X)
rows.append(report("XGBoost (out-of-fold, 83 feats)", p_xgb))
rows.append(report("jev zero-shot P(match)", df["p_match"].values))
rows.append(report("jev zero-shot noul", df["noul"].values))
jev_pred = (df["choice"] == "match").astype(int).values
rows.append(
    {
        "model": "jev zero-shot choice (argmax)",
        "AUC": np.nan,
        "acc": accuracy_score(y, jev_pred),
        "F1": f1_score(y, jev_pred),
        "prec": precision_score(y, jev_pred, zero_division=0),
        "rec": recall_score(y, jev_pred, zero_division=0),
    }
)

# jev as extra features for XGBoost
jev_feats = df[["noul", "p_match", "p_unsure", "confidence"]].values.astype(float)
X_aug = np.hstack([X, jev_feats])
p_aug = oof(X_aug)
rows.append(report("XGBoost + 4 jev features", p_aug))

# jev features ALONE through XGBoost (is it just a better-calibrated jev?)
p_jonly = oof(jev_feats)
rows.append(report("XGBoost on jev features only", p_jonly))

res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("\n=== Discrimination on 5.5k human-labeled pairs (segment-grouped 5-fold CV) ===")
print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

np.save(os.path.join(HERE, "p_xgb.npy"), p_xgb)
np.save(os.path.join(HERE, "p_aug.npy"), p_aug)
np.save(os.path.join(HERE, "y.npy"), y)
df.to_parquet(os.path.join(HERE, "eval_df.parquet"))
print("\nsaved arrays for triage analysis")
