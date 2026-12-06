"""Compare: optimizer heuristic vs learned resolver (OOF) vs jev (blind/informed)."""

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from crosswalk.resolver.evaluate import _make_model
from crosswalk.resolver.features import feature_matrix, featurize

HERE = os.path.dirname(__file__)
df = pd.read_parquet(os.path.join(HERE, "stitch_edges.parquet")).reset_index(drop=True)

for arm in ("blind", "informed"):
    recs = [json.loads(l) for l in open(os.path.join(HERE, f"stitch_jev_{arm}.jsonl"))]  # noqa: E741, SIM115
    rows = [
        {
            "group_id": r["group_id"],
            "ref_id": e["ref_id"],
            "target_id": e["target_id"],
            f"jev_{arm}": e["noul"],
        }
        for r in recs
        for e in r["edges"]
    ]
    j = pd.DataFrame(rows).drop_duplicates(["group_id", "ref_id", "target_id"])
    df = df.merge(j, on=["group_id", "ref_id", "target_id"], how="left")

print(f"edges {len(df)}  groups {df.group_id.nunique()}  datasets {df.dataset_id.nunique()}")
print(
    f"jev coverage: blind {df.jev_blind.notna().mean():.1%}  informed {df.jev_informed.notna().mean():.1%}"
)

y = df["keep"].astype(int).values

# learned resolver, out-of-fold, grouped by group_id (same discipline as repo CV)
d2 = featurize(df.copy())
X = feature_matrix(d2)
X = np.nan_to_num(X, nan=0.0, posinf=1e9, neginf=-1e9)
gkf = GroupKFold(n_splits=5)
p_res = np.zeros(len(y))
for tr, te in gkf.split(X, y, df["group_id"].values):
    m = _make_model(int(y[tr].sum()), int((y[tr] == 0).sum()), seed=0)
    m.fit(X[tr], y[tr])
    p_res[te] = m.predict_proba(X[te])[:, 1]


def row(name, pred, prob=None):
    return {
        "model": name,
        "P": precision_score(y, pred, zero_division=0),
        "R": recall_score(y, pred, zero_division=0),
        "edge_F1": f1_score(y, pred),
        "AUC": roc_auc_score(y, prob) if prob is not None else np.nan,
    }


out = [
    row("optimizer heuristic (production)", df["selected"].astype(int).values),
    row("learned resolver XGB (out-of-fold)", (p_res >= 0.5).astype(int), p_res),
    row(
        "jev blind",
        (df["jev_blind"].fillna(0.5) >= 0.5).astype(int).values,
        df["jev_blind"].fillna(0.5).values,
    ),
    row(
        "jev informed (sees optimizer)",
        (df["jev_informed"].fillna(0.5) >= 0.5).astype(int).values,
        df["jev_informed"].fillna(0.5).values,
    ),
]

# sliver-filtered view (the gate's actual metric)
ns = ~df["is_sliver"].fillna(False).astype(bool).values


def rowf(name, pred, prob=None):
    return {
        "model": name + " [no-sliver]",
        "P": precision_score(y[ns], pred[ns], zero_division=0),
        "R": recall_score(y[ns], pred[ns], zero_division=0),
        "edge_F1": f1_score(y[ns], pred[ns]),
        "AUC": roc_auc_score(y[ns], prob[ns]) if prob is not None else np.nan,
    }


out += [
    rowf("optimizer", df["selected"].astype(int).values),
    rowf("resolver", (p_res >= 0.5).astype(int), p_res),
    rowf(
        "jev blind",
        (df["jev_blind"].fillna(0.5) >= 0.5).astype(int).values,
        df["jev_blind"].fillna(0.5).values,
    ),
    rowf(
        "jev informed",
        (df["jev_informed"].fillna(0.5) >= 0.5).astype(int).values,
        df["jev_informed"].fillna(0.5).values,
    ),
]

pd.set_option("display.width", 200)
print("\n=== Edge-level keep/drop vs human stitching labels (319 groups, 1813 edges) ===")
print(pd.DataFrame(out).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# exact-group match (the stricter gate metric)
print("\n=== Exact group match (all edges in group correct) ===")
g = df.groupby("group_id")
for name, col in [
    ("optimizer", df["selected"].astype(int).values),
    ("resolver OOF", (p_res >= 0.5).astype(int)),
    ("jev blind", (df["jev_blind"].fillna(0.5) >= 0.5).astype(int).values),
    ("jev informed", (df["jev_informed"].fillna(0.5) >= 0.5).astype(int).values),
]:
    ok = pd.DataFrame({"g": df["group_id"], "c": (col == y)}).groupby("g")["c"].all()
    print(f"  {name:14s} {ok.mean():.4f}  ({ok.sum()}/{len(ok)} groups)")

# can jev improve the optimizer where it is wrong?
print("\n=== Does jev fix the optimizer's mistakes? ===")
opt = df["selected"].astype(int).values
opt_wrong = opt != y
for arm in ("blind", "informed"):
    jp = (df[f"jev_{arm}"].fillna(0.5) >= 0.5).astype(int).values
    dis = jp != opt
    print(
        f"  jev {arm}: disagrees with optimizer on {dis.sum()} edges; "
        f"of those {(jp[dis] == y[dis]).sum()} jev right / {(opt[dis] == y[dis]).sum()} optimizer right"
        f"  -> net {(jp[dis] == y[dis]).sum() - (opt[dis] == y[dis]).sum():+d} edges"
    )
df.to_parquet(os.path.join(HERE, "stitch_eval.parquet"))
np.save(os.path.join(HERE, "p_res.npy"), p_res)
