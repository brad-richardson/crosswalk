"""Run the engine's ``pick_links`` on #574's candidates with research variants, and measure.

A variant may replace rule 4's conflict test (``crosswalk_engine.links._find_conflicts``,
swapped in for the call and restored after: the engine's code isn't edited) and may change
the probabilities. Everything else is ``pick_links`` as #574 ran it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import shapely
from common import FLOOR, OUT, PROFILE_POINTS, SEEDS, lateral, load_engine, reeval, reeval_out

# --- rule 4 variants ---------------------------------------------------------------------------

STEADY_SHARE = 0.6  # profile: at least this share of points 2 m or more off ...
TAPER_RHO = 0.8  # ... or the offset grows steadily from one end (rank correlation)
SIDE_SHARE = 0.8  # the side must hold at this share of the points off by 0.5 m or more


def _rank_corr(x: np.ndarray) -> np.ndarray:
    """Spearman correlation of each row with its position (rows of equal length)."""
    k = x.shape[1]
    ranks = np.argsort(np.argsort(x, axis=1), axis=1).astype(float)
    pos = np.arange(k, dtype=float)
    rc = ranks - ranks.mean(axis=1, keepdims=True)
    pc = pos - pos.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rc * pc).sum(axis=1) / np.sqrt((rc**2).sum(axis=1) * (pc**2).sum())


def shared_profiles(segment: Any, road: Any, a: np.ndarray, b: np.ndarray) -> tuple:
    """Offsets of segments a and b at PROFILE_POINTS points of their shared road stretch."""
    s0 = np.maximum(road.start[a], road.start[b])
    s1 = np.minimum(road.end[a], road.end[b])
    frac = np.linspace(0.0, 1.0, PROFILE_POINTS)
    at = (s0[:, None] + (s1 - s0)[:, None] * frac).ravel()
    road_lines = np.repeat(road.lines[road.row[a]], PROFILE_POINTS)
    la, _ = lateral(road_lines, at, np.repeat(segment.lines[segment.row[a]], PROFILE_POINTS))
    lb, _ = lateral(road_lines, at, np.repeat(segment.lines[segment.row[b]], PROFILE_POINTS))
    return la.reshape(-1, PROFILE_POINTS), lb.reshape(-1, PROFILE_POINTS)


def profile_ok(la: np.ndarray, lb: np.ndarray) -> np.ndarray:
    """Rule 4's geometry read along the shared stretch instead of at its middle."""
    from crosswalk_engine.links import CARRIAGEWAY_MIN_OFFSET_M as MIN_OFF

    def side(x: np.ndarray) -> np.ndarray:
        off = np.abs(x) >= 0.5
        left = ((x > 0) & off).sum(axis=1)
        right = ((x < 0) & off).sum(axis=1)
        n = np.maximum(off.sum(axis=1), 1)
        return np.where(left >= right, 1, -1), np.maximum(left, right) / n

    sa, qa = side(la)
    sb, qb = side(lb)
    sides = (sa != sb) & (qa >= SIDE_SHARE) & (qb >= SIDE_SHARE)

    def apart(x: np.ndarray) -> np.ndarray:
        steady = (np.abs(x) >= MIN_OFF).mean(axis=1) >= STEADY_SHARE
        rho = _rank_corr(np.abs(x))
        taper = (np.abs(rho) >= TAPER_RHO) & (np.nanmax(np.abs(x), axis=1) >= MIN_OFF)
        return steady | taper

    return sides & apart(la) & apart(lb)


def make_find_conflicts(profile: bool, slip: bool, stats: dict | None = None) -> Callable:
    """A rule 4 for ``pick_links``: the midpoint test, or the profile, and the slip-lane refusal."""
    from crosswalk_engine import links as L

    def find_conflicts(segment: Any, road: Any, road_oneway_known: bool) -> np.ndarray:
        a, b, compete, _ = L._share_a_stretch(road)
        if road_oneway_known:
            same_way, left = L._compare_lines(segment, road)
            travel = segment.oneway * np.where(same_way, 1, -1)
            base = (road.oneway[a] == 0) & (road.oneway[b] == 0) & (travel[a] * travel[b] < 0)
            midpoint = (left[a] * left[b] < 0) & (
                np.minimum(np.abs(left[a]), np.abs(left[b])) >= L.CARRIAGEWAY_MIN_OFFSET_M
            )
            if profile:
                carriageways = np.zeros(len(a), dtype=bool)
                look = np.flatnonzero(compete & base)
                if len(look):
                    la, lb = shared_profiles(segment, road, a[look], b[look])
                    carriageways[look] = profile_ok(la, lb)
            else:
                carriageways = base & midpoint
            carriageways &= base
            if slip and carriageways.any():
                # A third one-way candidate on the same stretch of the road, on the side of
                # one of the two and travelling its way, makes the pair doubtful: it competes.
                pair_compete = {
                    (int(x), int(y)) for x, y in zip(a[compete], b[compete], strict=True)
                }
                pair_compete |= {(y, x) for x, y in pair_compete}
                by_row: dict[int, list[int]] = {}
                for i, r in enumerate(road.row):
                    by_row.setdefault(int(r), []).append(i)
                for k in np.flatnonzero(carriageways):
                    x, y = int(a[k]), int(b[k])
                    for c in by_row[int(road.row[x])]:
                        if c in (x, y) or travel[c] == 0:
                            continue
                        for z in (x, y):
                            if (
                                (c, z) in pair_compete
                                and travel[c] == travel[z]
                                and np.sign(left[c]) == np.sign(left[z])
                            ):
                                carriageways[k] = False
                                if stats is not None:
                                    stats["slip_refused"] = stats.get("slip_refused", 0) + 1
                                break
                        if not carriageways[k]:
                            break
            if stats is not None:
                stats["exceptions"] = stats.get("exceptions", 0) + int(carriageways.sum())
                stats["midpoint_exceptions"] = stats.get("midpoint_exceptions", 0) + int(
                    (base & midpoint & compete).sum()
                )
            compete = compete & ~carriageways
        return np.stack([a[compete], b[compete]], axis=1)

    return find_conflicts


@contextlib.contextmanager
def swapped_rule4(fn: Callable | None):
    from crosswalk_engine import links as L

    original = L._find_conflicts
    if fn is not None:
        L._find_conflicts = fn
    try:
        yield
    finally:
        L._find_conflicts = original


# --- running ------------------------------------------------------------------------------------


def engine_inputs(dataset: str) -> dict[str, Any]:
    """pick_links' inputs as #574's ``cmd_pick`` builds them."""
    import geopandas as gpd

    folder = reeval_out() / "cands" / dataset
    pairs = pd.read_parquet(
        folder / "pairs.parquet",
        columns=[
            "id",
            "base_id",
            "geometry",
            "base_geometry",
            "start",
            "end",
            "base_start",
            "base_end",
            "physical_conflict",
        ],
    )
    pairs = pairs.join(pd.read_parquet(reeval_out() / "picks" / dataset / "oneway.parquet"))
    roads = gpd.read_parquet(folder / "roads.parquet")
    segments = gpd.read_parquet(folder / "segments.parquet")
    conflict = pd.array(
        np.where(np.isnan(pairs["physical_conflict"]), None, pairs["physical_conflict"] == 1),
        dtype="boolean",
    )
    networks = [
        pd.DataFrame(
            {"id": f["id"], "geometry": shapely.to_wkb(f.geometry.to_numpy()), "class": f["class"]}
        )
        for f in (roads, segments)
    ]
    # #574 passes oneway/base_oneway when the network has a oneway_lr column (all do here).
    cols = [
        "id",
        "base_id",
        "geometry",
        "base_geometry",
        "start",
        "end",
        "base_start",
        "base_end",
        "oneway",
        "base_oneway",
    ]
    return {"table": pairs[cols], "conflict": conflict, "networks": networks}


def run_variant(
    dataset: str,
    name: str,
    rule4: Callable | None,
    probability: dict[int, np.ndarray] | None = None,
    seeds: tuple[int, ...] = SEEDS,
    inputs: dict | None = None,
) -> dict[int, np.ndarray]:
    """Drop reasons ('linked' for links) per seed; cached in out/links/<dataset>/<name>_<seed>."""
    from crosswalk_engine.links import pick_links

    folder = OUT / "links" / dataset
    folder.mkdir(parents=True, exist_ok=True)
    inputs = inputs or engine_inputs(dataset)
    found = {}
    for seed in seeds:
        path = folder / f"{name}_{seed}.parquet"
        if path.exists():
            found[seed] = pd.read_parquet(path)["reason"].to_numpy()
            continue
        table = inputs["table"].copy()
        p = (
            load_engine(dataset, seed)["probability"].to_numpy()
            if probability is None
            else probability[seed]
        )
        table["probability"] = p
        table["physical_conflict"] = inputs["conflict"]
        with swapped_rule4(rule4):
            every = pick_links(
                table,
                FLOOR,
                roads=inputs["networks"][0],
                segments=inputs["networks"][1],
                keep_dropped=True,
            )
        reason = every["drop_reason"].fillna("linked").to_numpy()
        pd.DataFrame({"reason": reason, "probability": p}).to_parquet(path)
        found[seed] = reason
    return found


# --- measuring ----------------------------------------------------------------------------------


_LABELS: dict[str, pd.DataFrame] = {}


def city_context(dataset: str) -> dict[str, Any]:
    """#574's measure inputs: pairs with overlaps, curated links, development labels."""
    pr = reeval()
    if "all" not in _LABELS:
        from crosswalk.labeling.label_store import LabelStore

        _LABELS["all"] = pr.development_labels(LabelStore.load_human_labels(), "current")
    city = pr.city_tables(dataset)
    city["curated"], _ = pr.curated_rows(dataset, city["row_of"])
    labels = _LABELS["all"]
    labels = labels[labels["dataset"] == dataset].copy()
    labels["row"] = [
        city["row_of"].get(k) for k in zip(labels["gers_id"], labels["target_id"], strict=True)
    ]
    city["labels"] = labels.dropna(subset=["row"]).astype({"row": int})
    return city


def measure(reason: np.ndarray, city: dict[str, Any]) -> dict[str, float]:
    links = np.flatnonzero(reason == "linked")
    out = reeval().measure(links, city, city["labels"])
    labels = city["labels"]
    no = labels["row"][labels["label"] == "no_match"].to_numpy()
    out["wrong_rows"] = sorted(int(r) for r in no[reason[no] == "linked"])
    return out
