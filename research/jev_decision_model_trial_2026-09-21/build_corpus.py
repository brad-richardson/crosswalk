"""Join human labels + features + raw attributes into one corpus for the jev trial."""

import glob
import os

import pandas as pd

from crosswalk.labeling.label_store import LabelStore

OUT = os.path.join(os.path.dirname(__file__), "corpus.parquet")

# Since 2026-12-10 the loader's default leaves out the feature-study holdout and the
# reserved datasets (crosswalk.evaluation.holdout); the committed results predate it.
df = LabelStore.load_all()
df = df[df["label"].isin(["match", "no_match"])].copy()  # drop 30 'unsure'

# raw attributes (names/classes) live in the data store, keyed by (gers_id, target_id)
ATTRS = [
    "ref_names",
    "target_names",
    "ref_class",
    "target_class",
    "ref_subclass",
    "target_subclass",
    "ref_is_intersection",
    "target_is_intersection",
    "ref_is_dead_end",
    "target_is_dead_end",
]
parts = []
for f in glob.glob("labels/data/dataset=*/data.parquet"):
    ds = f.split("dataset=")[1].split("/")[0]
    d = pd.read_parquet(f)
    keep = ["gers_id", "target_id"] + [c for c in ATTRS if c in d.columns]
    d = d[keep].copy()
    d["dataset"] = ds
    parts.append(d)
attrs = pd.concat(parts, ignore_index=True).drop_duplicates(["dataset", "gers_id", "target_id"])

merged = df.merge(attrs, on=["dataset", "gers_id", "target_id"], how="left")
merged = merged.drop_duplicates(["dataset", "gers_id", "target_id"])
print("corpus rows:", len(merged))
print("label dist:", merged["label"].value_counts().to_dict())
cov = merged["ref_names"].notna().mean() if "ref_names" in merged else 0
print(f"attribute join coverage: {cov:.1%}")
print("datasets:", merged["dataset"].nunique())
merged.to_parquet(OUT)
print("wrote", OUT)
