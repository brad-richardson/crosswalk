"""City development labels (the v1.0 feature-study holdout excluded) with the 34 engine features and
physical deltas where the city dataset declares the domain.

Physical evidence uses the July experiment's own sourcing
(``scripts/physical_feature_experiment.py::add_physical_features``): the label's stored
alignment fractions, Overture rules from the snapshot the labels were computed on, and target
rules only for domains the dataset YAML declares (``target_flag_domains`` provenance); every
other dataset stays NaN.
Usage: city_frame.py <snapshot dir, e.g. data/snapshots/S1> <out parquet>
"""

import sys
from pathlib import Path

from common import PHYS_ALL
from crosswalk_engine.contract import FEATURE_NAMES

from crosswalk.evaluation.harness import load_eval_frame
from crosswalk.evaluation.holdout import V1_READ_DATASETS, v1_read_holdout
from crosswalk.labeling.label_store import LabelStore

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from physical_feature_experiment import add_physical_features  # noqa: E402


def main():
    snap, out = Path(sys.argv[1]), sys.argv[2]
    # The v1.0 holdout rejoined development on 2026-12-11; leave it out as this frame did.
    with v1_read_holdout():
        fr = load_eval_frame("labels", list(FEATURE_NAMES))
    meta = fr.meta.copy()
    meta[list(FEATURE_NAMES)] = fr.X
    lab = LabelStore.load_all("labels", skip_errors=False, exclude_datasets=V1_READ_DATASETS)
    lab["gers_id"], lab["target_id"] = lab.gers_id.astype(str), lab.target_id.astype(str)
    cols = ["ref_start_pct", "ref_end_pct", "target_start_pct", "target_end_pct"]
    meta = meta.merge(
        lab[["dataset", "gers_id", "target_id", *cols]].drop_duplicates(
            ["dataset", "gers_id", "target_id"], keep="last"
        ),
        on=["dataset", "gers_id", "target_id"],
        how="left",
        validate="1:1",
    )
    assert not set(meta.dataset) & V1_READ_DATASETS
    meta = add_physical_features(meta, snap)
    meta = meta.drop(
        columns=[c for c in meta.columns if c.startswith("physical_") and c not in PHYS_ALL]
    )
    meta["y"] = fr.y
    meta["source"] = "city"
    meta.to_parquet(out)
    act = meta[list(PHYS_ALL)].notna().any(axis=1)
    print(len(meta), "rows;", int(act.sum()), "with a physical value; by dataset:")
    print(meta[act].groupby("dataset").size().to_dict())
    inf = (meta[list(PHYS_ALL[:4])] > 0).any(axis=1) | (meta[list(PHYS_ALL[4:])] > 0).any(axis=1)
    print("informative (nonzero delta or positive match):", int(inf.sum()))


if __name__ == "__main__":
    main()
