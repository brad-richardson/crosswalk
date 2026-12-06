"""Mechanism check (scale_pos_weight) + leave-one-dataset-out generalization."""

import os

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold

from crosswalk.resolver.features import feature_matrix, featurize

HERE = os.path.dirname(__file__)
df = pd.read_parquet(os.path.join(HERE, "stitch_eval.parquet")).reset_index(drop=True)
y = df["keep"].astype(int).values
gid = df["group_id"].values
ds = df["dataset_id"].values
opt = df["selected"].astype(int).values
X_base = np.nan_to_num(feature_matrix(featurize(df.copy())), nan=0.0, posinf=1e9, neginf=-1e9)
X_opt = np.hstack([X_base, opt.reshape(-1, 1).astype(float)])

print(f"class balance: keep={y.mean():.1%} (positives DOMINATE)")
print(
    f"shipped scale_pos_weight = n_neg/n_pos = {(y == 0).sum()}/{y.sum()} = {(y == 0).sum() / y.sum():.3f}  (<1 downweights the majority KEEP class)\n"
)


def model(spw, seed=0):
    return xgb.XGBClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2,
        reg_lambda=1.5,
        scale_pos_weight=spw,
        eval_metric="logloss",
        n_jobs=1,
        random_state=seed,
    )


def oof(Xm, spw_mode):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(Xm, y, gid):
        spw = ((y[tr] == 0).sum() / max(y[tr].sum(), 1)) if spw_mode == "shipped" else 1.0
        m = model(spw)
        m.fit(Xm[tr], y[tr])
        p[te] = m.predict_proba(Xm[te])[:, 1]
    return p


print("=== H1 mechanism: is the threshold gap caused by scale_pos_weight? ===")
print(f"{'variant':46s} {'P':>6} {'R':>6} {'F1@.5':>7} {'bestF1':>7} {'@thr':>5}")
for name, Xm, mode in [
    ("resolver, shipped spw", X_base, "shipped"),
    ("resolver, spw=1", X_base, "none"),
    ("+optimizer, shipped spw", X_opt, "shipped"),
    ("+optimizer, spw=1", X_opt, "none"),
]:
    p = oof(Xm, mode)
    pred = (p >= 0.5).astype(int)
    ths = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, (p >= t).astype(int)) for t in ths]
    bi = int(np.argmax(f1s))
    print(
        f"{name:46s} {precision_score(y, pred):6.3f} {recall_score(y, pred):6.3f} {f1_score(y, pred):7.4f} {f1s[bi]:7.4f} {ths[bi]:5.2f}"
    )
print(
    f"{'optimizer heuristic (reference)':46s} {precision_score(y, opt):6.3f} {recall_score(y, opt):6.3f} {f1_score(y, opt):7.4f}"
)

print("\n=== leave-one-dataset-out (does +optimizer generalize to unseen datasets?) ===")
rows = []
for d in pd.unique(ds):
    te = ds == d
    tr = ~te
    if te.sum() < 20 or len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
        continue
    r = {"dataset": d, "n": int(te.sum()), "optimizer": f1_score(y[te], opt[te])}
    for name, Xm in [("resolver", X_base), ("+optimizer", X_opt)]:
        m = model(1.0)
        m.fit(Xm[tr], y[tr])
        p = m.predict_proba(Xm[te])[:, 1]
        r[name] = f1_score(y[te], (p >= 0.5).astype(int))
    rows.append(r)
L = pd.DataFrame(rows).sort_values("optimizer")
print(L.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(
    f"\nmean: optimizer={L.optimizer.mean():.4f}  resolver={L.resolver.mean():.4f}  +optimizer={L['+optimizer'].mean():.4f}"
)
print(f"datasets where +optimizer >= optimizer: {(L['+optimizer'] >= L.optimizer).sum()}/{len(L)}")

print("\n=== where does +optimizer deviate from the heuristic, and is it right? ===")
p = oof(X_opt, "none")
pred = (p >= 0.5).astype(int)
dev = pred != opt
print(f"  deviates on {dev.sum()} of {len(y)} edges ({dev.mean():.1%})")
print(
    f"  of those: model right {(pred[dev] == y[dev]).sum()}, optimizer right {(opt[dev] == y[dev]).sum()}"
    f"  -> net {(pred[dev] == y[dev]).sum() - (opt[dev] == y[dev]).sum():+d} edges"
)
