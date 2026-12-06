"""Why does the learned resolver trail the heuristic optimizer?

Tests three hypotheses:
  H1 threshold   - the gap is a decision-threshold artifact, not capability
  H2 data volume - it needs more labeled groups (the standing assumption)
  H3 framing     - it relearns the job from scratch instead of correcting the optimizer
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from crosswalk.resolver.evaluate import _make_model
from crosswalk.resolver.features import feature_matrix, featurize

HERE = os.path.dirname(__file__)
df = pd.read_parquet(os.path.join(HERE, "stitch_eval.parquet")).reset_index(drop=True)
y = df["keep"].astype(int).values
gid = df["group_id"].values
opt = df["selected"].astype(int).values

d2 = featurize(df.copy())
X_base = np.nan_to_num(feature_matrix(d2), nan=0.0, posinf=1e9, neginf=-1e9)

# H3 variant: give the model the optimizer's decision (available at inference: optimizer runs first)
X_opt = np.hstack([X_base, opt.reshape(-1, 1).astype(float)])

# richer geometry already present in the edge table but absent from RF
EXTRA = [
    c
    for c in [
        "hausdorff_distance_m",
        "heading_delta",
        "ref_coverage",
        "target_coverage",
        "lateral_offset_m",
        "name_jaro_winkler",
        "class_similarity",
        "aligned_length_m",
        "min_length_m",
        "has_parallel_sibling_ref",
        "likely_representation_mismatch",
        "crossing_angle_min_ref",
        "crossing_angle_min_target",
        "interior_connector_jaccard",
        "shared_endpoint_count",
        "buffer_iou_5m",
        "buffer_iou_15m",
        "collinear_gap_ratio",
        "degree_match_score",
        "endpoint_heading_divergence",
        "coverage_ratio",
        "max_coverage",
    ]
    if c in df.columns
]
X_rich = np.hstack(
    [X_base, np.nan_to_num(df[EXTRA].to_numpy(dtype=float), nan=0.0, posinf=1e9, neginf=-1e9)]
)
X_rich_opt = np.hstack([X_rich, opt.reshape(-1, 1).astype(float)])


def oof(Xm, splits=5):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=splits).split(Xm, y, gid):
        m = _make_model(int(y[tr].sum()), int((y[tr] == 0).sum()), seed=0)
        m.fit(Xm[tr], y[tr])
        p[te] = m.predict_proba(Xm[te])[:, 1]
    return p


VARIANTS = {
    "resolver (25 feats, as shipped)": X_base,
    "+ richer geometry (%d extra)" % len(EXTRA): X_rich,  # noqa: UP031
    "+ optimizer decision": X_opt,
    "+ richer geometry + optimizer decision": X_rich_opt,
}
probs = {k: oof(v) for k, v in VARIANTS.items()}

print("=== H1/H3: variants at threshold 0.5, and at each variant's best threshold ===")
print(f"{'model':42s} {'P':>6} {'R':>6} {'F1@.5':>7} {'AUC':>6} {'bestF1':>7} {'@thr':>5}")
print(
    f"{'optimizer heuristic (reference)':42s} {precision_score(y, opt):6.3f} {recall_score(y, opt):6.3f} "
    f"{f1_score(y, opt):7.4f} {'—':>6} {'—':>7} {'—':>5}"
)
for k, p in probs.items():
    pred = (p >= 0.5).astype(int)
    ths = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, (p >= t).astype(int)) for t in ths]
    bi = int(np.argmax(f1s))
    print(
        f"{k:42s} {precision_score(y, pred):6.3f} {recall_score(y, pred):6.3f} "
        f"{f1_score(y, pred):7.4f} {roc_auc_score(y, p):6.3f} {f1s[bi]:7.4f} {ths[bi]:5.2f}"
    )

# exact-group match at best threshold
print("\n=== exact-group match ===")
print(
    f"  {'optimizer':40s} {pd.DataFrame({'g': gid, 'c': opt == y}).groupby('g')['c'].all().mean():.4f}"
)
for k, p in probs.items():
    ths = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, (p >= t).astype(int)) for t in ths]
    t = ths[int(np.argmax(f1s))]
    ok = pd.DataFrame({"g": gid, "c": (p >= t).astype(int) == y}).groupby("g")["c"].all().mean()
    print(f"  {k:40s} {ok:.4f}  (thr {t:.2f})")

# ---------- H2: learning curve by number of labeled GROUPS ----------
print("\n=== H2: learning curve — does it just need more labeled groups? ===")
ug = pd.unique(gid)
rng = np.random.default_rng(0)
rows = []
for n_groups in [40, 80, 120, 160, 200, 240]:
    for seed in range(6):
        perm = rng.permutation(ug)
        tr_g, te_g = set(perm[:n_groups]), set(perm[n_groups:])
        tr = np.isin(gid, list(tr_g))
        te = np.isin(gid, list(te_g))
        if y[tr].sum() == 0 or (y[tr] == 0).sum() == 0:
            continue
        for name, Xm in [("resolver", X_base), ("+optimizer decision", X_opt)]:
            m = _make_model(int(y[tr].sum()), int((y[tr] == 0).sum()), seed=seed)
            m.fit(Xm[tr], y[tr])
            p = m.predict_proba(Xm[te])[:, 1]
            rows.append(
                {"n_groups": n_groups, "model": name, "F1": f1_score(y[te], (p >= 0.5).astype(int))}
            )
        rows.append({"n_groups": n_groups, "model": "optimizer", "F1": f1_score(y[te], opt[te])})
lc = pd.DataFrame(rows).groupby(["n_groups", "model"])["F1"].mean().unstack()
print(lc.to_string(float_format=lambda v: f"{v:.4f}"))
