"""Write the engine's automatic OSM training examples (``labels/auto/osm_physical``).

Arm C of this study, productionized: the new drift-style pairs and the source-linked pairs
become training rows of the engine model, and the committed OSM-drift examples
(``labels/auto/osm_drift``) get their physical values. Every feature is recomputed here
with the engine itself (``crosswalk_engine.features.compute_features`` with the physical
inputs). At the study's feature version they must equal the study's own values (the 34
exactly, the 4 physical deltas to 1e-9); after a FEATURE_VERSION bump the differences are
only reported. The committed drift examples' 34 must equal theirs in labels/auto/osm_drift
either way, so refresh those first (research/osm_drift_examples_2026-12/refresh_features.py).

Usage: build_training_set.py <data dir of run_all.sh> <labels dir> [workers]
Writes <labels dir>/auto/osm_physical/{data.parquet,drift_examples.parquet}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from crosswalk_engine.contract import FEATURE_NAMES, PHYSICAL_DOMAINS, PHYSICAL_FEATURE_NAMES
from crosswalk_engine.features import Roads, compute_features
from joblib import Parallel, delayed

from crosswalk.config import FEATURE_VERSION

PHYS = list(PHYSICAL_FEATURE_NAMES)
STUDY_FEATURE_VERSION = "2026-12-06.1"  # the version run_all.sh computed the study's values at
OSM_DOMAINS = list(PHYSICAL_DOMAINS)


def _loads(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return json.loads(value) if isinstance(value, str) else value


def _raw_flags(lr: str | None):
    """The study's gap-filled flag rules, back in Overture's own shape (``values``)."""
    rules = _loads(lr)
    if rules is None:
        return None
    return [{"values": r["value"], "between": r["between"]} for r in rules]


def _tag(value):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else value


def _chunk(df: pd.DataFrame) -> pd.DataFrame:
    ref = shapely.from_wkb(df.ref_wkb.to_numpy())
    tgt = shapely.from_wkb(df.target_wkb.to_numpy())
    result = compute_features(
        Roads(
            ref,
            [_loads(n) for n in df.ref_names],
            list(df.ref_class),
            list(df.ref_subclass),
            road_flags=list(df.base_road_flags),
            level_rules=list(df.base_level_rules),
        ),
        Roads(
            tgt,
            [None if pd.isna(n) else n for n in df.target_name],
            list(df.target_class),
            list(df.target_subclass),
            bridge=[_tag(v) for v in df.osm_bridge],
            tunnel=[_tag(v) for v in df.osm_tunnel],
            layer=[_tag(v) for v in df.osm_layer],
            physical_domains=[OSM_DOMAINS] * len(df),
        ),
    )
    return pd.DataFrame(result.model_matrix, columns=[*FEATURE_NAMES, *PHYS], index=df.index)


def engine_features(df: pd.DataFrame, workers: int) -> pd.DataFrame:
    parts = [df.iloc[i : i + 1000] for i in range(0, len(df), 1000)]
    return pd.concat(Parallel(n_jobs=workers)(delayed(_chunk)(p) for p in parts)).loc[df.index]


def check(name: str, study: pd.DataFrame, ours: pd.DataFrame) -> None:
    for cols, tol in ((list(FEATURE_NAMES), 0.0), (PHYS, 1e-9)):
        a, b = study[cols].to_numpy(float), ours[cols].to_numpy(float)
        same = np.isclose(a, b, rtol=0, atol=tol, equal_nan=True) | (a == b)
        bad = ~same.all(axis=1)
        print(f"{name}: {len(a) - bad.sum()}/{len(a)} rows equal on {len(cols)} columns")
        if FEATURE_VERSION == STUDY_FEATURE_VERSION:
            assert not bad.any(), study.loc[bad, cols].head()


def main() -> None:
    data, labels = Path(sys.argv[1]), Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    out = labels / "auto" / "osm_physical"
    out.mkdir(parents=True, exist_ok=True)

    # The study's drift-style pairs (every pair) and source-linked pairs (ambiguous dropped).
    new = pd.read_parquet(data / "pairs_drift_new.parquet")
    new["base_road_flags"] = [_raw_flags(v) for v in new.ref_flags_lr]
    new["base_level_rules"] = [_loads(v) for v in new.ref_level_lr]
    new["set"] = "drift"
    src = pd.read_parquet(data / "pairs_source.parquet")
    src = src[src.truth >= 0].copy()
    src["label"] = np.where(src.truth == 1, "match", "no_match")
    src["kind"] = "source_" + src.why
    src["base_road_flags"] = [_loads(v) for v in src.ref_road_flags_raw]
    src["base_level_rules"] = [_loads(v) for v in src.ref_level_rules_raw]
    src["set"] = "source_linked"
    keep = [
        "set", "kind", "area", "country", "region", "way_id", "gers_id", "label", "epsg",
        "ref_wkb", "target_wkb", "ref_names", "ref_class", "ref_subclass", "target_name",
        "target_class", "target_subclass", "osm_bridge", "osm_tunnel", "osm_layer",
        "base_road_flags", "base_level_rules",
    ]  # fmt: skip
    study = pd.concat([new, src], ignore_index=True)
    pairs = study[keep].copy()
    ours = engine_features(pairs, workers)
    check("drift + source-linked", study, ours)
    pairs[[*FEATURE_NAMES, *PHYS]] = ours
    pairs["target_id"] = "osm_way_" + pairs.way_id.astype("int64").astype(str)
    pairs["gers_id"] = pairs.gers_id.astype(str)
    for col in ("base_road_flags", "base_level_rules"):
        pairs[col] = [None if v is None else json.dumps(v) for v in pairs[col]]
    for col in ("osm_bridge", "osm_tunnel", "osm_layer"):
        pairs[col] = pairs[col].astype("string")
    pairs["feature_version"] = FEATURE_VERSION
    # 70 pairs are in both sets with the same verdict; keep the drift copy only.
    twice = pairs.duplicated(["gers_id", "target_id"], keep="first")
    assert (pairs.loc[twice, "set"] == "source_linked").all()
    pairs = pairs[~twice].reset_index(drop=True)
    print(f"{int(twice.sum())} source-linked pairs dropped: also drift pairs")
    pairs.to_parquet(out / "data.parquet", index=False, compression="zstd")
    print(pairs.groupby(["set", "label"]).size().to_dict())

    # The committed drift examples: their physical values, and which ones the study left out
    # (within 10 km of a canary case or 50 km of a holdout city).
    committed = pd.read_parquet(labels / "auto" / "osm_drift" / "data.parquet")
    ex = pd.read_parquet(data / "pairs_drift_examples.parquet")
    ex["base_road_flags"] = [_raw_flags(v) for v in ex.ref_flags_lr]
    ex["base_level_rules"] = [_loads(v) for v in ex.ref_level_lr]
    ex_ours = engine_features(ex, workers)
    check("committed drift examples", ex, ex_ours)
    stored = committed.set_index(["target_id", "gers_id"]).loc[
        list(zip(ex.target_id, ex.gers_id, strict=True)), list(FEATURE_NAMES)
    ]
    assert np.allclose(stored.to_numpy(float), ex_ours[list(FEATURE_NAMES)], equal_nan=True)
    side = ex[["target_id", "gers_id", "region", "osm_bridge", "osm_tunnel", "osm_layer"]].copy()
    side[PHYS] = ex_ours[PHYS].to_numpy()
    for col in ("osm_bridge", "osm_tunnel", "osm_layer"):
        side[col] = side[col].astype("string")
    side["excluded"] = pd.Series(pd.NA, index=side.index, dtype="string")
    left_out = committed.merge(side[["target_id", "gers_id"]], how="left", indicator=True)
    left_out = left_out[left_out["_merge"] == "left_only"][["target_id", "gers_id", "country"]]
    from common import COUNTRY_REGION  # noqa: PLC0415

    left_out = left_out.assign(
        region=left_out.country.map(COUNTRY_REGION), excluded="near a canary case or holdout city"
    ).drop(columns="country")
    side = pd.concat([side, left_out], ignore_index=True)
    assert len(side) == len(committed) and not side.duplicated(["target_id", "gers_id"]).any()
    side.to_parquet(out / "drift_examples.parquet", index=False, compression="zstd")
    print(f"drift examples: {len(side)}, {int(side.excluded.notna().sum())} left out")


if __name__ == "__main__":
    main()
