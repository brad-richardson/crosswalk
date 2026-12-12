"""The shipping gate's OSM readouts, with the production training path (arm C, as shipped).

For each region R, an engine model is trained the way ``crosswalk eval --scheme loro
--feature-set spark`` trains a fold (city development labels outside R, the v1.0 holdout
excluded as at the time: ``v1_read_holdout()``,
plus the engine's OSM rows outside R: ``labeling.osm_physical``, weighted, physical hidden
on half) and scores, inside R: the city labels, every drift pair (committed examples and the
study's), the source-linked pairs and the ref chains, all with their physical values. Mean
of 3 seeds, raw probability at 0.5, as in this study's README; a stacked pair
(``physical_conflict``) counts as no match, as ``pick_links`` never links it.

The ref chains are scored with the study's own physical values (see ``frames``).
Usage: ship_readout.py <data dir of run_all.sh> <out json> [workers]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from crosswalk_engine.physical import physical_conflict
from experiment import STACK_HAUSDORFF_M, STACK_MIN_COVERAGE, STACK_MIN_OVERLAP_M, metrics
from joblib import Parallel, delayed

from crosswalk.config import (
    ENGINE_MODEL_FEATURES,
    ENGINE_PHYSICAL_FEATURES,
    ENGINE_SCALE_POS_WEIGHT,
    FEATURE_COLUMNS,
    SPARK_PORTABLE_XGB_PARAMS,
)
from crosswalk.evaluation.harness import _xgb_params, load_eval_frame
from crosswalk.evaluation.holdout import v1_read_holdout
from crosswalk.labeling.osm_physical import load_engine_osm_examples, osm_weights

SEEDS = (0, 1, 2)
FEATURES = list(ENGINE_MODEL_FEATURES)


def frames(data: Path, labels: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(training rows, readout rows), each with FEATURES, y, region and set."""
    # The v1.0 holdout rejoined development on 2026-12-11; leave it out as the readout did.
    with v1_read_holdout():
        city = load_eval_frame(labels, [*FEATURE_COLUMNS, *ENGINE_PHYSICAL_FEATURES])
    c = pd.DataFrame(city.X[:, city.columns(FEATURES)], columns=FEATURES)
    c["y"], c["region"], c["set"], c["group"] = city.y, city.meta["region"].to_numpy(), "city", ""
    # As the committed results ran: before the test tiles (2026-12-12), every OSM row.
    train_osm = load_engine_osm_examples(
        labels, exclude_test_tiles=False
    )  # physical hidden on half
    shown = load_engine_osm_examples(labels, mask=False, exclude_test_tiles=False)
    t = (
        train_osm[FEATURES]
        .astype(float)
        .assign(
            y=(train_osm.label == "match").astype(int),
            region=train_osm.region,
            set=np.where(train_osm.dataset == "osm_drift", "drift", train_osm.get("set")),
            group=train_osm.osm_group,
        )
    )
    r = (
        shown[FEATURES]
        .astype(float)
        .assign(y=(shown.label == "match").astype(int), region=shown.region, set=t.set.to_numpy())
    )
    r["stacked_ok"] = shown[["mean_hausdorff_distance_m", "aligned_length_m", "min_coverage"]].pipe(
        lambda g: (
            (g.iloc[:, 0] <= STACK_HAUSDORFF_M)
            & (g.iloc[:, 1] >= STACK_MIN_OVERLAP_M)
            & (g.iloc[:, 2] >= STACK_MIN_COVERAGE)
        )
    )
    # A ref chain is several ways, each with its own tags along the chain, which the
    # engine's whole-road tags can't express: its physical values are the study's own,
    # compared by range along the chain with the same code.
    chains = pd.read_parquet(data / "pairs_chain.parquet")
    chains = chains[chains.truth >= 0].reset_index(drop=True)
    ch = chains[FEATURES].astype(float).assign(y=chains.truth.astype(int), region=chains.region)
    ch["set"] = "ref_chain"
    ch["stacked_ok"] = (
        (ch.mean_hausdorff_distance_m <= STACK_HAUSDORFF_M)
        & (ch.aligned_length_m >= STACK_MIN_OVERLAP_M)
        & (ch.min_coverage >= STACK_MIN_COVERAGE)
    )
    c["stacked_ok"] = False
    readout = pd.concat([c, r, ch], ignore_index=True)
    stacked = (readout[ENGINE_PHYSICAL_FEATURES] >= 0.5).any(axis=1) & readout.stacked_ok
    readout["stacked"] = stacked & (readout.set != "city")
    train = pd.concat([c, t], ignore_index=True)
    return train, readout


def fold(train, readout, region, seed):
    import xgboost as xgb

    tr = train[train.region != region]
    human = (tr.set == "city").to_numpy()
    w = np.ones(len(tr), np.float32)
    w[~human] = osm_weights(tr.group.to_numpy()[~human], int(human.sum()))
    y = tr.y.to_numpy()
    params = _xgb_params(dict(SPARK_PORTABLE_XGB_PARAMS), seed, y)
    # The shipped engine model's pinned class weight, not this fold's label ratio
    # (config.ENGINE_SCALE_POS_WEIGHT: label corrections must not move it).
    params["scale_pos_weight"] = ENGINE_SCALE_POS_WEIGHT
    m = xgb.XGBClassifier(**params)
    m.fit(tr[FEATURES].to_numpy(np.float32), y, sample_weight=w, verbose=False)
    te = np.flatnonzero((readout.region == region).to_numpy())
    prob = m.predict_proba(readout[FEATURES].to_numpy(np.float32)[te])[:, 1]
    # As a consumer sees it: pick_links never links stacked ways (physical_conflict), so
    # they count as no match whatever the model's probability, which the engine leaves as is.
    stacked = physical_conflict(readout[ENGINE_PHYSICAL_FEATURES].to_numpy()[te])
    return te, np.where(stacked, 0.0, prob)


def main() -> None:
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    train, readout = frames(data, Path("labels"))
    regions = sorted(set(readout.region.dropna()))
    res = Parallel(n_jobs=workers)(
        delayed(fold)(train, readout, r, s) for r in regions for s in SEEDS
    )
    p, n = np.zeros(len(readout)), np.zeros(len(readout))
    for te, prob in res:
        p[te] += prob
        n[te] += 1
    p = np.where(n > 0, p / np.maximum(n, 1), np.nan)
    sets = {
        "city": readout.set == "city",
        "drift": readout.set == "drift",
        "drift_stacked_neg": (readout.set == "drift") & readout.stacked & (readout.y == 0),
        "ref_chain": readout.set == "ref_chain",
        "ref_chain_stacked_neg": (readout.set == "ref_chain") & readout.stacked & (readout.y == 0),
        "source_linked": readout.set == "source_linked",
        "source_stacked_neg": (readout.set == "source_linked") & readout.stacked & (readout.y == 0),
    }
    result = {k: metrics(readout.y[m], p[m.to_numpy()]) for k, m in sets.items()}
    out.write_text(json.dumps(result, indent=1, default=float))
    for k, v in result.items():
        print(
            f"{k:24s} n={v['n']:6d} wrong={v['false_matches']:5d} missed={v['missed_matches']:5d} "
            f"recall={v['recall'] or 0:.3f} f1={v['f1'] or 0:.4f}"
        )


if __name__ == "__main__":
    main()
