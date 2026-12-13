"""Shared loading and geometry for the split-carriageway experiments.

Everything here reads the cached outputs of the picker re-evaluation (PR #574,
``research/picker_reeval_2026-12``): its candidates, the leave-one-region-out models and
the five seeds' engine picks. Nothing is recomputed that #574 already has. The script is the
merged ``research/picker_reeval_2026-12/picker_reeval.py``; its outputs are read from
``REEVAL_OUT``, its own ``out/`` unless ``SPLIT_CW_REEVAL_OUT`` names another folder (a checkout
that already ran it).
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import importlib.util  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shapely  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
REEVAL_DIR = HERE.parent / "picker_reeval_2026-12"
_REEVAL_OUT = os.environ.get("SPLIT_CW_REEVAL_OUT")

SEEDS = (42, 43, 44, 45, 46)
FLOOR = 0.5
CANDIDATE_MIN_P = 0.1  # #574's carriageway search: candidates some seed scores this high
PROFILE_POINTS = 11  # samples along a candidate's aligned stretch of the road
END_ZONE_M = 30.0  # "the last 30 m before a join or diverge"
JOIN_SNAP_M = 0.6  # Overture segment ends this close share a connector
JOIN_MAX_ANGLE_DEG = 60.0  # in and out carriageways leave a join on about the same bearing
JOIN_REACH_M = 20.0  # a join counts for a road it is this close to
SPANS = ("start", "end", "base_start", "base_end")


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


@cache
def reeval() -> Any:
    """#574's script as a module (its ``OUT`` is its own ``out/``)."""
    path = REEVAL_DIR / "picker_reeval.py"
    if not path.exists():
        raise SystemExit(f"{path} not found: this needs #574's script (merged on main)")
    spec = importlib.util.spec_from_file_location("picker_reeval", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    if _REEVAL_OUT:
        module.OUT = Path(_REEVAL_OUT).resolve()
    return module


def cities() -> list[str]:
    return list(reeval().CITIES)


def reeval_out() -> Path:
    return reeval().OUT


# --- loading ---------------------------------------------------------------------------------


def load_networks(dataset: str) -> tuple[Any, Any]:
    import geopandas as gpd

    folder = reeval_out() / "cands" / dataset
    return (
        gpd.read_parquet(folder / "roads.parquet"),
        gpd.read_parquet(folder / "segments.parquet"),
    )


def load_pairs(dataset: str, columns: list[str] | None = None) -> pd.DataFrame:
    folder = reeval_out() / "cands" / dataset
    cols = ["id", "base_id", *SPANS] if columns is None else columns
    pairs = pd.read_parquet(folder / "pairs.parquet", columns=cols)
    ow = pd.read_parquet(reeval_out() / "picks" / dataset / "oneway.parquet")
    return pairs.join(ow)


def load_engine(dataset: str, seed: int) -> pd.DataFrame:
    return pd.read_parquet(reeval_out() / "picks" / dataset / f"engine_{seed}.parquet")


def top_probability(dataset: str) -> np.ndarray:
    top = None
    for seed in SEEDS:
        p = load_engine(dataset, seed)["probability"].to_numpy()
        top = p.copy() if top is None else np.fmax(top, p)
    return np.nan_to_num(top)


def project(roads: Any, segments: Any) -> tuple[np.ndarray, np.ndarray]:
    from crosswalk_engine.projection import project_area_to_metres

    return project_area_to_metres(roads.geometry.to_numpy(), segments.geometry.to_numpy())


def test_tile_roads(dataset: str, roads: Any) -> np.ndarray:
    """Roads the audit rule keeps out (in a test tile, or labelled with a stored test tile)."""
    from crosswalk.evaluation.holdout import candidate_lines_in_test_tiles

    return candidate_lines_in_test_tiles(dataset, roads.geometry, target_ids=roads["id"])


def segment_oneway(segments: Any) -> np.ndarray:
    """Each segment's travel over its whole length: 1 along it, -1 against, 0 both/unknown."""
    from crosswalk.utils.linear_ref import extract_lr_value

    out = np.zeros(len(segments), dtype=int)
    if "oneway_lr" not in segments.columns:
        return out
    for i, v in enumerate(segments["oneway_lr"].to_numpy()):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        value = extract_lr_value(v, 0.0, 1.0)
        out[i] = 1 if value == "forward" else -1 if value == "backward" else 0
    return out


# --- geometry --------------------------------------------------------------------------------


def heading_at(lines: np.ndarray, at: np.ndarray, reach: float | np.ndarray = 1.0) -> np.ndarray:
    length = shapely.length(lines)
    ahead = shapely.line_interpolate_point(lines, np.minimum(at + reach, length))
    behind = shapely.line_interpolate_point(lines, np.maximum(at - reach, 0.0))
    return shapely.get_coordinates(ahead) - shapely.get_coordinates(behind)


def lateral(
    road_lines: np.ndarray, at: np.ndarray, other_lines: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Signed offset (left positive) of ``other_lines`` from ``road_lines`` at ``at`` metres,
    square to the road, and whether the nearest point is an end of the other line (the road
    point lies beyond it)."""
    point = shapely.line_interpolate_point(road_lines, at)
    pos = shapely.line_locate_point(other_lines, point)
    near = shapely.line_interpolate_point(other_lines, pos)
    heading = heading_at(road_lines, at)
    offset = shapely.get_coordinates(near) - shapely.get_coordinates(point)
    cross = heading[:, 0] * offset[:, 1] - heading[:, 1] * offset[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        left = cross / np.hypot(heading[:, 0], heading[:, 1])
    length = shapely.length(other_lines)
    beyond = (pos <= 0.05) | (pos >= length - 0.05)
    return left, beyond


def profiles(
    road_lines: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    other_lines: np.ndarray,
    k: int = PROFILE_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Offsets at ``k`` evenly spaced points of each road stretch [t0, t1] (shape (n, k))."""
    n = len(road_lines)
    frac = np.linspace(0.0, 1.0, k)
    at = (t0[:, None] + (t1 - t0)[:, None] * frac[None, :]).ravel()
    left, beyond = lateral(np.repeat(road_lines, k), at, np.repeat(other_lines, k))
    return left.reshape(n, k), beyond.reshape(n, k)


def join_nodes(segment_lines: np.ndarray, travel: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Overture points where a divided road splits or joins (x, y), from one-way flags.

    A join is a segment end where one one-way segment arrives and another leaves, and the
    two leave the point on bearings within ``JOIN_MAX_ANGLE_DEG`` of each other (a carriageway
    that only passes through a junction leaves on the opposite bearing). Foot, cycle and
    service ways are ignored.
    """
    from crosswalk_engine.links import NOT_A_STREET

    keep = (
        (travel != 0) & ~np.isin(classes, list(NOT_A_STREET)) & ~shapely.is_missing(segment_lines)
    )
    rows = np.flatnonzero(keep)
    if len(rows) == 0:
        return np.empty((0, 2))
    lines = segment_lines[rows]
    length = shapely.length(lines)
    ends, bearings, flow = [], [], []
    for last in (False, True):
        at = length if last else np.zeros(len(lines))
        point = shapely.get_coordinates(shapely.get_point(lines, -1 if last else 0))
        inner = shapely.get_coordinates(
            shapely.line_interpolate_point(
                lines, np.clip(at + (-15.0 if last else 15.0), 0, length)
            )
        )
        away = inner - point
        ends.append(point)
        bearings.append(np.arctan2(away[:, 1], away[:, 0]))
        # Travel 1 (forward) leaves the start and arrives at the end.
        outgoing = (travel[rows] == 1) != last
        flow.append(np.where(outgoing, 1, -1))
    xy = np.concatenate(ends)
    bearing = np.concatenate(bearings)
    direction = np.concatenate(flow)
    seg = np.concatenate([rows, rows])
    from scipy.spatial import cKDTree

    tree = cKDTree(xy)
    a, b = tree.query_pairs(JOIN_SNAP_M, output_type="ndarray").T
    if len(a) == 0:
        return np.empty((0, 2))
    diff = np.abs(np.angle(np.exp(1j * (bearing[a] - bearing[b]))))
    hit = (
        (seg[a] != seg[b])
        & (direction[a] != direction[b])
        & (diff < np.radians(JOIN_MAX_ANGLE_DEG))
    )
    points = xy[a[hit]]
    return np.unique(points.round(1), axis=0) if len(points) else np.empty((0, 2))


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str))
