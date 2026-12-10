"""The engine's physical inputs (bridge, tunnel, layer) for crosswalk's datasets.

The engine compares a segment's Overture ``road_flags`` and ``level_rules`` with the road's
own ``bridge``, ``tunnel`` and ``layer`` over the aligned stretch, and only where the road
declares the domain (``crosswalk_engine.physical``). A city dataset declares a domain only
through its YAML fetch config (``bridge_column``, ``tunnel_column``, ``level_column``): the
provenance, never inferred from the values. A dataset without any gets no physical columns,
so its pairs score as before.

Both the engine path (``evaluation.engine_stitch``) and the label backfill
(:func:`backfill_label_physical`) build their inputs here, and compute the features with
the engine's own ``pair_features``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

#: The engine's road-side physical columns.
ROAD_COLUMNS = ("bridge", "tunnel", "layer", "physical_domains")
#: The engine's segment-side physical columns (Overture's own).
SEGMENT_COLUMNS = ("road_flags", "level_rules")


def declared_domains(dataset_id: str) -> frozenset[str]:
    """The physical domains a dataset's YAML declares: ``bridge``, ``tunnel``, ``layer``."""
    from ..datasets.schema import get_dataset_config

    config = get_dataset_config(dataset_id)
    fetch = config.fetch if config is not None else None
    if fetch is None:
        return frozenset()
    domains = {"bridge" if f == "is_bridge" else "tunnel" for f in fetch.physical_flag_domains()}
    if fetch.level_column:
        domains.add("layer")
    return frozenset(domains)


def target_physical_columns(dataset_id: str, targets: pd.DataFrame) -> pd.DataFrame | None:
    """``bridge``, ``tunnel``, ``layer`` and ``physical_domains`` for a dataset's lines.

    None when the dataset declares no domain. A line whose declared value is missing (an
    unknown level, or no flag fields) leaves that domain out of its ``physical_domains``,
    so the engine treats it as unknown rather than as ground or no bridge.
    """
    from ..fetch.target import backfill_physical_lr_from_source_tags

    declared = declared_domains(dataset_id)
    if not declared:
        return None
    from ..datasets.schema import get_dataset_config

    fetch = get_dataset_config(dataset_id).fetch
    lines = backfill_physical_lr_from_source_tags(targets, fetch)
    flags_lr = lines["road_flags_lr"] if "road_flags_lr" in lines else [None] * len(lines)
    level_lr = lines["level_lr"] if "level_lr" in lines else [None] * len(lines)
    rows = []
    for flags_rules, level_rules in zip(flags_lr, level_lr, strict=True):
        domains: list[str] = []
        flags = _whole_line_value(flags_rules)
        bridge = tunnel = layer = None
        if flags is not None:
            flags = {str(f) for f in _plain(flags)}
            if "bridge" in declared:
                domains.append("bridge")
                bridge = "is_bridge" in flags
            if "tunnel" in declared:
                domains.append("tunnel")
                tunnel = "is_tunnel" in flags
        level = _whole_line_value(level_rules) if "layer" in declared else None
        if level is not None and not (isinstance(level, float) and math.isnan(level)):
            domains.append("layer")
            layer = int(level)
        rows.append((bridge, tunnel, layer, ",".join(domains) or None))
    return pd.DataFrame(rows, columns=list(ROAD_COLUMNS), index=targets.index)


def add_engine_physical_columns(
    pairs: pd.DataFrame,
    dataset_id: str,
    targets: pd.DataFrame,
    segments: pd.DataFrame,
    target_index: np.ndarray,
    segment_index: np.ndarray,
) -> pd.DataFrame:
    """Add the engine's physical columns to ``pairs`` (positions into the two tables).

    Nothing is added for a dataset that declares no domain.
    """
    road = target_physical_columns(dataset_id, targets)
    if road is None:
        return pairs
    for column in ROAD_COLUMNS:
        pairs[column] = road[column].to_numpy(dtype=object)[target_index]
    for column in SEGMENT_COLUMNS:
        # Without Overture's column the engine leaves the features it feeds missing; a
        # column of None would read as "no flag, level 0".
        if column in segments:
            pairs[f"base_{column}"] = segments[column].to_numpy(dtype=object)[segment_index]
    return pairs


def backfill_label_physical(
    labels_dir: Path, snapshot_dir: Path, datasets: list[str] | None = None
) -> dict[str, dict[str, Any]]:
    """Write the engine's physical features into ``labels/features`` for declared datasets.

    For each labelled dataset whose YAML declares a domain, every stored pair is rebuilt
    from the snapshot's own files and scored for features by the engine (as
    ``score_pairs`` would, physical columns included). Only the four physical columns are
    written; the 83 stored features and the snapshot marker are left alone. Datasets that
    declare nothing get no columns, and values left from an earlier declaration are cleared.
    """
    import geopandas as gpd
    import shapely
    from crosswalk_engine.contract import FEATURE_NAMES, PHYSICAL_FEATURE_NAMES
    from crosswalk_engine.scoring import pair_features

    from ..labeling.snapshot import load_snapshot
    from ..utils.geometry import filter_to_linestrings

    manifest = load_snapshot(snapshot_dir)
    report: dict[str, dict[str, Any]] = {}
    for path in sorted((Path(labels_dir) / "features").glob("dataset=*/data.parquet")):
        ds = path.parent.name.removeprefix("dataset=")
        if datasets and ds not in datasets:
            continue
        if not declared_domains(ds):
            stored = pd.read_parquet(path)
            present = [c for c in PHYSICAL_FEATURE_NAMES if c in stored]
            if present and stored[present].notna().any(axis=None):
                # The dataset no longer declares a domain: its old values must not train.
                stored[present] = np.nan
                stored.to_parquet(path, index=False)
                report[ds] = {"cleared": len(stored), "domains": []}
                logger.info(f"{ds}: declares no domain, cleared its physical values")
            continue
        if ds not in manifest.datasets:
            raise ValueError(f"{ds} declares physical domains but isn't in the snapshot")
        entry = manifest.datasets[ds]
        segments = filter_to_linestrings(
            gpd.read_parquet(Path(snapshot_dir) / entry["overture"]), source_name="reference"
        ).to_crs(4326)
        targets = filter_to_linestrings(
            gpd.read_parquet(Path(snapshot_dir) / entry["target"]), source_name="target"
        ).to_crs(4326)
        for frame in (segments, targets):
            frame["id"] = frame["id"].astype(str)
        segments = segments.drop_duplicates("id").reset_index(drop=True)
        targets = targets.drop_duplicates("id").reset_index(drop=True)

        stored = pd.read_parquet(path)
        seg_pos = pd.Series(np.arange(len(segments)), index=segments["id"])
        tgt_pos = pd.Series(np.arange(len(targets)), index=targets["id"])
        keys = stored[["gers_id", "target_id"]].astype(str)
        found = keys["gers_id"].isin(seg_pos.index) & keys["target_id"].isin(tgt_pos.index)
        si = seg_pos.reindex(keys.loc[found, "gers_id"]).to_numpy()
        ti = tgt_pos.reindex(keys.loc[found, "target_id"]).to_numpy()
        pairs = pd.DataFrame(
            {
                "id": keys.loc[found, "target_id"].to_numpy(),
                "base_id": keys.loc[found, "gers_id"].to_numpy(),
                "geometry": shapely.to_wkb(targets.geometry.to_numpy()[ti]),
                "base_geometry": shapely.to_wkb(segments.geometry.to_numpy()[si]),
            }
        )
        for prefix, frame, index in (("", targets, ti), ("base_", segments, si)):
            for column in ("names", "class", "subclass"):
                if column in frame.columns:
                    pairs[f"{prefix}{column}"] = frame[column].to_numpy()[index]
        pairs = add_engine_physical_columns(pairs, ds, targets, segments, ti, si)
        result = pair_features(pairs)

        physical = np.full((len(stored), len(PHYSICAL_FEATURE_NAMES)), np.nan)
        physical[found.to_numpy()] = result.physical
        for k, name in enumerate(PHYSICAL_FEATURE_NAMES):
            stored[name] = physical[:, k]
        stored.to_parquet(path, index=False)

        # The engine recomputes the 34 from the same files; how close the stored ones are.
        same = np.isclose(
            result.matrix,
            stored.loc[found, list(FEATURE_NAMES)].to_numpy(float),
            rtol=1e-4,
            atol=1e-4,
            equal_nan=True,
        ).all(axis=1)
        values = physical[~np.isnan(physical).all(axis=1)]
        report[ds] = {
            "pairs": len(stored),
            "missing_from_snapshot": int((~found).sum()),
            "with_a_physical_value": len(values),
            "with_a_nonzero_delta": int((np.nan_to_num(values) > 0).any(axis=1).sum()),
            "engine_34_equal_to_stored": round(float(same.mean()), 4) if len(same) else None,
            "domains": sorted(declared_domains(ds)),
        }
        logger.info(f"{ds}: {report[ds]}")
    return report


def _plain(value: Any) -> Any:
    return value.tolist() if hasattr(value, "tolist") else value


def _whole_line_value(rules: Any) -> Any:
    """The value of a rule list that covers the whole line with one value, else None."""
    rules = _plain(rules)
    if not isinstance(rules, list) or len(rules) != 1 or not isinstance(rules[0], dict):
        return None
    between = _plain(rules[0].get("between", [0.0, 1.0]))
    if between is None or [float(b) for b in between] != [0.0, 1.0]:
        return None
    return rules[0].get("value")
