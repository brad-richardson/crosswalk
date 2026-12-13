"""Pick links by interval assignment: each stretch of road gets its best link.

An alternative to ``optimizer.optimize_matches_with_grouping``, used when
``settings.link_assignment`` is ``"interval"``. The rules live in the engine
(``crosswalk_engine.links``); this module turns the pipeline's results and
networks into the engine's table, and the engine's choice back into results.

The reference is the Overture network (the engine's segments, its ``base_``
columns) and the target is the dataset (the engine's roads).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from crosswalk_engine.links import Network, pick_links_in_metres
from loguru import logger

from ..config import CLASS_COLUMN, ONEWAY_LR_COLUMN
from ..utils.linear_ref import extract_lr_value
from .optimizer import _create_group_results, _match_result_rank
from .types import MatchDecision, MatchResult, MatchType

MIN_CONFIDENCE = 0.5
# The Overture segments' subclass (sidewalk, crosswalk, ...), which rule 3b reads.
SUBCLASS_COLUMN = "subclass"


def _network(frame: gpd.GeoDataFrame, id_column: str) -> Network:
    ids = frame[id_column] if id_column in frame.columns else frame.index
    classes = frame[CLASS_COLUMN].to_numpy(dtype=object) if CLASS_COLUMN in frame.columns else None
    return Network(list(ids), frame.geometry.to_numpy(), classes)


def _directions(
    frame: gpd.GeoDataFrame, id_column: str, ids: list[Any], spans: list[tuple]
) -> list[Any] | None:
    """The one-way value of each line along its aligned stretch (None without one-way data)."""
    if ONEWAY_LR_COLUMN not in frame.columns:
        return None
    keys = frame[id_column] if id_column in frame.columns else frame.index
    values = dict(zip(keys, frame[ONEWAY_LR_COLUMN].to_numpy(), strict=True))
    fractions = np.array(spans, dtype=float)  # None becomes NaN: the whole line
    fractions = np.where(np.isnan(fractions), [0.0, 1.0], fractions)
    low, high = fractions.min(axis=1), fractions.max(axis=1)
    return [
        extract_lr_value(values[i], a, b) if i in values else None
        for i, a, b in zip(ids, low, high, strict=True)
    ]


def _tag_groups(links: list[MatchResult], groups: list[int]) -> list[MatchResult]:
    """Give links of one engine group (component) the grouping optimizer's group metadata."""
    members: dict[int, list[MatchResult]] = {}
    for group, link in zip(groups, links, strict=True):
        members.setdefault(group, []).append(link)
    tagged = []
    for group in members.values():
        if len(group) == 1:
            tagged += group
            continue
        one_ref = len({link.ref_id for link in group}) == 1
        one_target = len({link.target_id for link in group}) == 1
        kind = MatchType.ONE_TO_N if one_ref else MatchType.N_TO_ONE if one_target else None
        tagged += _create_group_results(group, kind or MatchType.M_TO_N)
    return [replace(link, decision=MatchDecision.MATCH) for link in tagged]


def assign_links_by_interval(
    results: list[MatchResult],
    reference: gpd.GeoDataFrame,
    target: gpd.GeoDataFrame,
    ref_id_column: str = "id",
    target_id_column: str = "local_id",
    network_kind: str = "roads",
) -> list[MatchResult]:
    """Pick links so that each stretch of road gets its best one.

    Args:
        results: Scored candidates
        reference: Reference lines, in a metric CRS
        target: Target lines, in the same CRS
        ref_id_column: Column name for reference ids
        target_id_column: Column name for target ids
        network_kind: What the target network holds (the engine's ``network_kind``,
            rule 3b): the dataset's declaration (``datasets.schema.network_kind_of``)

    Returns:
        The chosen links, all with decision MATCH and tagged with their group
    """
    if reference.crs is not None and reference.crs.is_geographic:
        raise ValueError("Interval assignment needs lines in a metric CRS")
    # Only these can be links, and of several results for one pair only the one the
    # grouping optimizer ranks first.
    best: dict[tuple[Any, Any], MatchResult] = {}
    for result in sorted(
        (r for r in results if r.confidence >= MIN_CONFIDENCE), key=_match_result_rank
    ):
        best.setdefault((result.ref_id, result.target_id), result)
    candidates = list(best.values())
    ref_ids = [r.ref_id for r in candidates]
    target_ids = [r.target_id for r in candidates]
    ref_spans = [(r.gers_start_frac, r.gers_end_frac) for r in candidates]
    target_spans = [(r.local_start_frac, r.local_end_frac) for r in candidates]

    def column(values: list[Any], dtype: Any = float) -> pd.Series:
        return pd.Series(values, dtype=dtype)

    pairs = pd.DataFrame(
        {
            "id": column(target_ids, object),
            "base_id": column(ref_ids, object),
            "probability": column([r.confidence for r in candidates]),
            "start": column([s for s, _ in target_spans]),
            "end": column([e for _, e in target_spans]),
            "base_start": column([s for s, _ in ref_spans]),
            "base_end": column([e for _, e in ref_spans]),
        }
    )
    for name, frame, id_column, ids, spans in (
        ("oneway", target, target_id_column, target_ids, target_spans),
        ("base_oneway", reference, ref_id_column, ref_ids, ref_spans),
    ):
        if candidates and (directions := _directions(frame, id_column, ids, spans)) is not None:
            pairs[name] = column(directions, object)
    if SUBCLASS_COLUMN in reference.columns:
        keys = reference[ref_id_column] if ref_id_column in reference.columns else reference.index
        subclass = dict(zip(keys, reference[SUBCLASS_COLUMN].to_numpy(), strict=True))
        pairs["base_subclass"] = column([subclass.get(i) for i in ref_ids], object)
    links = pick_links_in_metres(
        pairs,
        _network(target, target_id_column),
        _network(reference, ref_id_column),
        min_probability=MIN_CONFIDENCE,
        network_kind=network_kind,
    )
    logger.info(
        f"  Interval assignment: {len(candidates)} candidates at or above {MIN_CONFIDENCE}, "
        f"{len(links)} links chosen"
    )
    return _tag_groups([candidates[i] for i in links.index], links["component"].tolist())
