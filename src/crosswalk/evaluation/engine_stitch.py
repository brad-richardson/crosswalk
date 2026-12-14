"""Run the engine path that ships on one dataset, in the shape the stitch gate scores.

The engine path is what the platform runs: pair each road with the Overture segments near
it, score the pairs with ``crosswalk_engine.scoring.score_pairs`` and the shipped
38-feature model, then pick links with ``crosswalk_engine.links.pick_links``. Nothing from
the lab's matcher (83-feature model, grouping optimizer, prunes) takes part.

:func:`to_groups` turns the picked links into the groups format the stitch metrics read
(:mod:`crosswalk.evaluation.stitch_metrics`), the same shape as the lab's groups sidecar:

- one group per ``pick_links`` group, with the lab's 8-digit id of its segments and roads
  as ``group_id`` (``crosswalk.matching.optimizer.compute_group_id``, as the lab's sidecar
  has it), so a label's verbatim group id still matches when the membership is the same;
- ``edges``: the group's links (``selected``) plus every other scored pair between its
  segments and roads with a probability of at least :data:`RECOVERY_MIN_PROBABILITY`
  (not selected). Predictions are only the links; the others are there so junction
  slivers can be filtered from the labels too;
- ``candidate_edges``: every scored pair between its segments and roads;
- ``rejected_edges``: other scored pairs (at least :data:`RECOVERY_MIN_PROBABILITY`) that
  touch one of its lines and aren't a link anywhere. They only help find which group a
  label's edges went to;
- WGS84 GeoJSON geometries and classes of its lines, for the sliver rule.

Single-link groups are groups too, so every link can be found by its labels.
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from loguru import logger
from shapely.geometry import mapping

#: Pairs at least this likely help map labels to groups (the lab's sidecar uses the same
#: floor). They never count as predictions.
RECOVERY_MIN_PROBABILITY = 0.1
_CHUNK = 5_000
_OPTIONAL = ("names", "class", "subclass")


@dataclass
class EngineRun:
    """The engine path's output for one dataset."""

    links: pd.DataFrame  # pick_links rows: id, base_id, probability, spans, group, component
    scored: pd.DataFrame  # every scored pair (id, base_id, probability, spans)
    roads: gpd.GeoDataFrame  # the dataset's lines, WGS84
    segments: gpd.GeoDataFrame  # the Overture segments, WGS84


def load_networks(dataset: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """The dataset's roads and its Overture road segments, LineStrings in WGS84.

    Raises:
        FileNotFoundError: If either file isn't under ``data/raw``.
    """
    from ..datasets.loader import DatasetLoader
    from ..utils.geometry import filter_to_linestrings

    loader = DatasetLoader()
    paths = loader.find_target_path(dataset), loader.find_reference_path(dataset)
    if paths[0] is None or paths[1] is None:
        raise FileNotFoundError(f"No target or Overture file for {dataset!r} in data/raw")
    frames = []
    for path, name in zip(paths, ("target", "reference"), strict=True):
        frame = gpd.read_parquet(path)
        frame = frame[~frame.geometry.isna()]
        frame = filter_to_linestrings(frame, source_name=name).to_crs(4326)
        frames.append(frame.reset_index(drop=True))
    roads, segments = frames
    if "subtype" in segments.columns:  # the engine takes road segments only
        segments = segments[segments["subtype"].fillna("road") == "road"].reset_index(drop=True)
    for frame in (roads, segments):
        frame["id"] = frame["id"].astype(str)
    logger.info(f"{dataset}: {len(roads)} roads, {len(segments)} Overture segments")
    return roads, segments


def find_pairs(
    roads: gpd.GeoDataFrame, segments: gpd.GeoDataFrame, radius_m: float
) -> pd.DataFrame:
    """Every road and segment within ``radius_m`` of each other, in the engine's columns."""
    from crosswalk_engine.projection import project_area_to_metres

    road_lines, segment_lines = project_area_to_metres(
        roads.geometry.to_numpy(), segments.geometry.to_numpy()
    )
    tree = shapely.STRtree(segment_lines)
    road_index, segment_index = tree.query(road_lines, predicate="dwithin", distance=radius_m)
    pairs = pd.DataFrame(
        {
            "id": roads["id"].to_numpy()[road_index],
            "base_id": segments["id"].to_numpy()[segment_index],
            "geometry": shapely.to_wkb(roads.geometry.to_numpy()[road_index]),
            "base_geometry": shapely.to_wkb(segments.geometry.to_numpy()[segment_index]),
        }
    )
    for prefix, frame, index in (("", roads, road_index), ("base_", segments, segment_index)):
        for column in _OPTIONAL:
            if column in frame.columns:
                pairs[f"{prefix}{column}"] = frame[column].to_numpy()[index]
    logger.info(f"{len(pairs)} pairs within {radius_m:g} m")
    return pairs


_worker_model: Any = None


def _load_model() -> Any:
    from crosswalk_engine.model import MatchModel

    from ..spark import spark_manifest, spark_model_json

    return MatchModel.load(spark_model_json().encode(), spark_manifest())


def _init_worker() -> None:
    global _worker_model
    _worker_model = _load_model()


def _score_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    from crosswalk_engine.scoring import score_pairs

    return score_pairs(chunk, _worker_model)


def _chunks(pairs: pd.DataFrame) -> Iterator[pd.DataFrame]:
    for start in range(0, len(pairs), _CHUNK):
        yield pairs.iloc[start : start + _CHUNK]


def score(pairs: pd.DataFrame, workers: int) -> pd.DataFrame:
    """``score_pairs`` with the shipped engine model, over ``workers`` processes."""
    if workers <= 1 or len(pairs) <= _CHUNK:
        _init_worker()
        parts = [_score_chunk(chunk) for chunk in _chunks(pairs)]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            parts = list(pool.map(_score_chunk, _chunks(pairs)))
    if not parts:
        raise ValueError("No pairs to score: no road is within the radius of a segment")
    return pd.concat(parts)


def _directions(
    frame: gpd.GeoDataFrame, ids: pd.Series, start: pd.Series, end: pd.Series
) -> list[Any] | None:
    """Each line's one-way value along its overlap, from ``oneway_lr`` (None without it)."""
    from ..config import ONEWAY_LR_COLUMN
    from ..utils.linear_ref import extract_lr_value

    if ONEWAY_LR_COLUMN not in frame.columns:
        return None
    values = dict(zip(frame["id"], frame[ONEWAY_LR_COLUMN].to_numpy(), strict=True))
    # A missing fraction is the line's start or end, as in pick_links.
    start_, end_ = start.to_numpy(dtype=float), end.to_numpy(dtype=float)
    start_, end_ = np.nan_to_num(start_, nan=0.0), np.nan_to_num(end_, nan=1.0)
    low, high = np.minimum(start_, end_), np.maximum(start_, end_)
    return [
        extract_lr_value(values.get(i), a, b) if values.get(i) is not None else None
        for i, a, b in zip(ids, low, high, strict=True)
    ]


def run_engine(
    dataset: str,
    radius_m: float,
    min_probability: float,
    workers: int | None = None,
) -> EngineRun:
    """Pair, score and pick links on one dataset the way the platform would.

    Link picking reads the dataset's declared ``network_kind`` (its YAML; roads if none).
    """
    from ..datasets.schema import network_kind_of

    roads, segments = load_networks(dataset)
    return run_on_networks(
        roads,
        segments,
        radius_m,
        min_probability,
        workers,
        network_kind=network_kind_of(dataset),
    )


def run_on_networks(
    roads: gpd.GeoDataFrame,
    segments: gpd.GeoDataFrame,
    radius_m: float,
    min_probability: float,
    workers: int | None = None,
    network_kind: str = "roads",
) -> EngineRun:
    """Pair, score and pick links between two networks (WGS84, string ``id``).

    ``network_kind`` is what the roads' network holds (``pick_links``' rule 3b).
    """
    from crosswalk_engine.links import pick_links

    workers = workers or min(8, os.cpu_count() or 1)
    pairs = find_pairs(roads, segments, radius_m)
    scored = score(pairs, workers)
    table = pairs.join(scored.drop(columns=["id", "base_id"]))
    for name, frame, ids, prefix in (
        ("oneway", roads, table["id"], ""),
        ("base_oneway", segments, table["base_id"], "base_"),
    ):
        directions = _directions(frame, ids, table[f"{prefix}start"], table[f"{prefix}end"])
        if directions is not None:
            table[name] = pd.Series(directions, index=table.index, dtype=object)
    networks = [
        pd.DataFrame(
            {
                "id": frame["id"],
                "geometry": shapely.to_wkb(frame.geometry.to_numpy()),
                **({"class": frame["class"]} if "class" in frame.columns else {}),
            }
        )
        for frame in (roads, segments)
    ]
    links = pick_links(
        table,
        min_probability=min_probability,
        roads=networks[0],
        segments=networks[1],
        network_kind=network_kind,
    )
    logger.info(
        f"{len(links)} links in {links['component'].nunique() if len(links) else 0} groups "
        f"(min_probability={min_probability:g}, network_kind={network_kind})"
    )
    keep = ["id", "base_id", "probability", "start", "end", "base_start", "base_end"]
    return EngineRun(links=links, scored=table[keep], roads=roads, segments=segments)


def _edge(row: Any, selected: bool) -> dict[str, Any]:
    def fraction(value: Any) -> float | None:
        return None if pd.isna(value) else float(value)

    return {
        "ref_id": row.base_id,
        "target_id": row.id,
        "confidence": fraction(row.probability),
        "gers_start_frac": fraction(row.base_start),
        "gers_end_frac": fraction(row.base_end),
        "local_start_frac": fraction(row.start),
        "local_end_frac": fraction(row.end),
        "selected": selected,
    }


def to_groups(run: EngineRun) -> tuple[pd.DataFrame, list[dict]]:
    """The links as a bridge (``ref_id``, ``target_id``, ``match_type``) and groups.

    See the module docstring for what each group holds.
    """
    links, scored = run.links, run.scored
    selected = set(zip(links["base_id"], links["id"], strict=True))
    likely = scored[scored["probability"].fillna(0.0) >= RECOVERY_MIN_PROBABILITY]
    by_segment: dict[str, list[Any]] = defaultdict(list)
    by_road: dict[str, list[Any]] = defaultdict(list)
    # Most likely row first, ties by their spans, so a pair repeated in the input (duplicate
    # ids) takes the row pick_links would choose.
    ordered = scored.sort_values(
        ["probability", "start", "end", "base_start", "base_end"],
        ascending=[False, True, True, True, True],
        kind="stable",
        na_position="last",
    )
    for row in ordered.itertuples(index=False):
        by_segment[row.base_id].append(row)
        by_road[row.id].append(row)
    likely_pairs = set(zip(likely["base_id"], likely["id"], strict=True))
    road_geometry = dict(zip(run.roads["id"], run.roads.geometry, strict=True))
    segment_geometry = dict(zip(run.segments["id"], run.segments.geometry, strict=True))
    road_class, segment_class = (
        {
            i: (c if isinstance(c, str) else None)  # NaN would be invalid JSON
            for i, c in zip(frame["id"], frame.get("class", pd.Series(dtype=object)))
        }
        for frame in (run.roads, run.segments)
    )

    from ..matching.optimizer import compute_group_id

    groups: list[dict] = []
    match_type: dict[tuple[str, str], str] = {}
    used_ids: set[str] = set()
    for _, members in links.groupby("component", sort=True):
        segment_ids = set(members["base_id"])
        road_ids = set(members["id"])
        # The lab's labels key groups by compute_group_id's 8 hex digits. The engine's own
        # group id hashes its members another way (crosswalk_engine.links.group_key), so
        # the lab's id is computed from the same members here. Hashes can collide in
        # principle; the component number always tells groups apart.
        group_id = compute_group_id(segment_ids, road_ids)
        if group_id in used_ids:
            group_id = f"{group_id}:{members['component'].iloc[0]}"
        used_ids.add(group_id)
        kind = (
            "1:1"
            if len(members) == 1
            else "1:N"
            if len(segment_ids) == 1
            else "N:1"
            if len(road_ids) == 1
            else "M:N"
        )
        edges, candidates, rejected = [], [], []
        seen: set[tuple[str, str]] = set()
        for row in [r for s in sorted(segment_ids) for r in by_segment[s]] + [
            r for t in sorted(road_ids) for r in by_road[t]
        ]:
            pair = (row.base_id, row.id)
            if pair in seen:
                continue
            seen.add(pair)
            inside = row.base_id in segment_ids and row.id in road_ids
            if inside:
                candidates.append({"ref_id": row.base_id, "target_id": row.id})
                if pair in selected or pair in likely_pairs:
                    edges.append(_edge(row, pair in selected))
            elif pair in likely_pairs and pair not in selected:
                rejected.append({"ref_id": row.base_id, "target_id": row.id})
        for pair in zip(members["base_id"], members["id"], strict=True):
            match_type[pair] = kind
        groups.append(
            {
                "group_id": group_id,
                "match_type": kind,
                "edges": edges,
                "candidate_edges": candidates,
                "rejected_edges": rejected,
                "ref_geometries": {s: mapping(segment_geometry[s]) for s in sorted(segment_ids)},
                "target_geometries": {t: mapping(road_geometry[t]) for t in sorted(road_ids)},
                "ref_classes": {s: segment_class.get(s) for s in sorted(segment_ids)},
                "target_classes": {t: road_class.get(t) for t in sorted(road_ids)},
            }
        )
    bridge = pd.DataFrame(
        {
            "ref_id": links["base_id"].astype(str).to_numpy(),
            "target_id": links["id"].astype(str).to_numpy(),
            "confidence": links["probability"].to_numpy(dtype=float),
        }
    )
    bridge["match_type"] = [match_type[p] for p in zip(bridge["ref_id"], bridge["target_id"])]
    return bridge, groups


def save_run_files(bridge: pd.DataFrame, groups: list[dict], directory: Path) -> None:
    """Write the bridge and groups for inspection (``bridge.parquet``, ``groups.json``)."""
    import json

    directory.mkdir(parents=True, exist_ok=True)
    bridge.to_parquet(directory / "bridge.parquet", index=False)
    (directory / "groups.json").write_text(json.dumps({"groups": groups}))
