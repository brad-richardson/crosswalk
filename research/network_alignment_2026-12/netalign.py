"""Network alignment: decide where each Overture segment falls along a target line.

For one target line and its blocking candidates (segments within 50 m), an HMM picks the
most likely path of segments along the target:

- Observations: points every ``step_m`` metres along the target, with the target's heading.
- States: each candidate segment in each direction, plus one off-network state.
- Emission cost: ``0.5 * (distance / sigma)^2`` to the segment, plus
  ``heading_weight * (1 - cos)`` of the angle between the target and the segment (in the
  state's direction). The off-network state costs the same as a segment ``off_distance_m``
  away, so offset or absent stretches go off the network instead of snapping.
- Transitions: staying on a segment costs ``|progress along it - progress along the
  target| / beta``; moving to another segment is allowed only through a shared junction
  (an end of one within ``junction_tol_m`` of the other), or through one short candidate
  between two junctions, at ``switch_cost`` plus the same along-track mismatch on the route
  through the junction. Leaving or joining the network costs ``off_switch_cost``; anything
  else (a jump between unconnected segments, a U-turn) has to go off the network.

The best path is cut where it changes state. Each segment on the path gets one stretch:
the target fractions where the path is on it (cut at the junction's projection onto the
target where the path changes segment through a junction, halfway between points
otherwise), and the segment fractions there (exactly the junction end where it leaves
through one). These become ``AlignmentResult`` objects for the engine's feature code;
pairs whose segment isn't on the path keep the engine's own alignment.

Coordinates must be in metres.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from crosswalk_engine import features as engine_features
from crosswalk_engine.alignment import AlignmentResult
from crosswalk_engine.features import PairFeatures, Roads
from numba import njit
from shapely import LineString

INF = 1e18


@dataclass(frozen=True)
class Params:
    step_m: float = 4.0
    max_points: int = 2500
    sigma_m: float = 10.0
    off_distance_m: float = 30.0
    heading_weight: float = 4.0
    beta_m: float = 4.0
    switch_cost: float = 1.0
    off_switch_cost: float = 3.0
    junction_tol_m: float = 1.0
    # Candidates shorter than this many steps may be crossed between two junctions without
    # an observation on them.
    via_steps: float = 3.0


@dataclass
class Stretch:
    """Where one segment lies along the path, in metres on each line."""

    target_lo: float
    target_hi: float
    base_lo: float
    base_hi: float
    reversed: bool
    n_points: int = 0


@dataclass
class PathResult:
    stretches: dict[int, Stretch] = field(default_factory=dict)
    states: np.ndarray | None = None  # per point: candidate index, -1 off the network
    off_fraction: float = 0.0
    n_points: int = 0


# --------------------------------------------------------------------------------------
# Geometry helpers


def sample_points(line: LineString, p: Params) -> np.ndarray:
    """Distances along the line where it is observed: both ends and every step between."""
    length = line.length
    step = max(p.step_m, length / max(p.max_points - 1, 1))
    n = max(int(np.ceil(length / step)), 1)
    return np.linspace(0.0, length, n + 1)


def tangents(line: LineString, at: np.ndarray, half: float = 1.0) -> np.ndarray:
    """Unit direction of the line at each distance, from points ``half`` metres either side."""
    length = line.length
    lo = shapely.line_interpolate_point(line, np.clip(at - half, 0, length))
    hi = shapely.line_interpolate_point(line, np.clip(at + half, 0, length))
    v = shapely.get_coordinates(hi) - shapely.get_coordinates(lo)
    norm = np.hypot(v[:, 0], v[:, 1])
    norm[norm == 0] = 1.0
    return v / norm[:, None]


def find_junctions(lines: list[LineString], tol: float) -> list[tuple[int, int, float, float]]:
    """Where candidates meet: (i, j, metres along i, metres along j), both orders.

    An end of one line within ``tol`` of the other line (its end or its interior) is a
    junction. Two interior crossings are not: Overture splits roads where they connect.
    """
    k = len(lines)
    if k < 2:
        return []
    ends = []
    for i, line in enumerate(lines):
        c = shapely.get_coordinates(line)
        ends.append((i, 0.0, shapely.Point(c[0])))
        ends.append((i, line.length, shapely.Point(c[-1])))
    tree = shapely.STRtree(lines)
    out: set[tuple[int, int, float, float]] = set()
    for i, a_i, pt in ends:
        for j in tree.query(pt, predicate="dwithin", distance=tol):
            j = int(j)
            if j == i:
                continue
            a_j = float(shapely.line_locate_point(lines[j], pt))
            out.add((i, j, round(a_i, 6), round(a_j, 6)))
            out.add((j, i, round(a_j, 6), round(a_i, 6)))
    return sorted(out)


@dataclass
class Junctions:
    """Transitions between candidates, flattened for the compiled Viterbi."""

    frm: np.ndarray
    to: np.ndarray
    a_frm: np.ndarray
    a_to: np.ndarray
    extra: np.ndarray  # metres of a crossed short candidate
    via: np.ndarray  # the crossed candidate, -1 for a direct junction
    via_lo: np.ndarray  # metres along the crossed candidate where the path enters it
    via_hi: np.ndarray  # and leaves it


def build_junctions(lines: list[LineString], p: Params) -> Junctions:
    direct = find_junctions(lines, p.junction_tol_m)
    rows = [(i, j, a, b, 0.0, -1, 0.0, 0.0) for i, j, a, b in direct]
    via_max = p.via_steps * p.step_m
    by_from: dict[int, list[tuple[int, float, float]]] = {}
    for i, j, a, b in direct:
        by_from.setdefault(i, []).append((j, a, b))
    for k, line in enumerate(lines):
        length = line.length
        if length >= via_max:
            continue
        # (i -> k at b_in on k) and (k -> j at a_out on k), entering and leaving at
        # different ends of k.
        into = [(i, a, b) for i, jj, a, b in direct if jj == k]
        for i, a_i, b_in in into:
            for j, a_out, b_j in by_from.get(k, []):
                if j in (i, k) or abs(a_out - b_in) < 0.5 * length:
                    continue
                rows.append((i, j, a_i, b_j, abs(a_out - b_in), k, b_in, a_out))
    if not rows:
        z = np.zeros(0)
        return Junctions(z.astype(np.int64), z.astype(np.int64), z, z, z, z.astype(np.int64), z, z)
    a = np.array(rows, dtype=float)
    return Junctions(
        a[:, 0].astype(np.int64),
        a[:, 1].astype(np.int64),
        a[:, 2],
        a[:, 3],
        a[:, 4],
        a[:, 5].astype(np.int64),
        a[:, 6],
        a[:, 7],
    )


# --------------------------------------------------------------------------------------
# Viterbi


@njit(cache=True)
def _viterbi(emit, pos, dtau, j_frm, j_to, j_afrm, j_ato, j_extra, beta, switch_cost,
             off_cost, route_tol):  # fmt: skip
    """Best state sequence. States 2i (forward on i), 2i+1 (backward on i), 2k (off)."""
    n, n_states = emit.shape
    off = n_states - 1
    cost = emit[0].copy()
    back = np.full((n, n_states), -1, dtype=np.int64)
    via = np.full((n, n_states), -1, dtype=np.int64)
    new = np.empty(n_states)
    for t in range(1, n):
        dt = dtau[t]
        for s in range(n_states):
            new[s] = INF
        # Stay on a segment, in the same direction.
        for s in range(off):
            i = s // 2
            d = 1.0 if s % 2 == 0 else -1.0
            c = cost[s] + abs(d * (pos[t, i] - pos[t - 1, i]) - dt) / beta
            if c < new[s]:
                new[s] = c
                back[t, s] = s
                via[t, s] = -1
        # Off the network.
        if cost[off] < new[off]:
            new[off] = cost[off]
            back[t, off] = off
            via[t, off] = -1
        for s in range(off):
            c = cost[s] + off_cost
            if c < new[off]:
                new[off] = c
                back[t, off] = s
                via[t, off] = -1
            c = cost[off] + off_cost
            if c < new[s]:
                new[s] = c
                back[t, s] = off
                via[t, s] = -1
        # Through a junction.
        for q in range(len(j_frm)):
            i, j = j_frm[q], j_to[q]
            for di in range(2):
                d = 1.0 if di == 0 else -1.0
                r1 = d * (j_afrm[q] - pos[t - 1, i])
                if r1 < -route_tol:
                    continue
                for ei in range(2):
                    e = 1.0 if ei == 0 else -1.0
                    r2 = e * (pos[t, j] - j_ato[q])
                    if r2 < -route_tol:
                        continue
                    route = max(r1, 0.0) + j_extra[q] + max(r2, 0.0)
                    sf, st = 2 * i + di, 2 * j + ei
                    c = cost[sf] + switch_cost + abs(route - dt) / beta
                    if c < new[st]:
                        new[st] = c
                        back[t, st] = sf
                        via[t, st] = q
        for s in range(n_states):
            cost[s] = new[s] + emit[t, s]
    states = np.empty(n, dtype=np.int64)
    junction = np.full(n, -1, dtype=np.int64)
    s = int(np.argmin(cost))
    for t in range(n - 1, -1, -1):
        states[t] = s
        if t > 0:
            junction[t] = via[t, s]
            s = back[t, s]
    return states, junction


def emissions(target: LineString, lines: list[LineString], tau: np.ndarray, p: Params):
    """Emission costs (points x states) and each point's position along each candidate."""
    n, k = len(tau), len(lines)
    pts = shapely.line_interpolate_point(target, tau)
    t_dir = tangents(target, tau, half=max(p.step_m / 2, 1.0))
    emit = np.empty((n, 2 * k + 1))
    pos = np.empty((n, k))
    for i, line in enumerate(lines):
        m = shapely.line_locate_point(line, pts)
        dist = shapely.distance(line, pts)
        cos = (tangents(line, m) * t_dir).sum(axis=1)
        base = 0.5 * (dist / p.sigma_m) ** 2
        emit[:, 2 * i] = base + p.heading_weight * (1 - cos)
        emit[:, 2 * i + 1] = base + p.heading_weight * (1 + cos)
        pos[:, i] = m
    emit[:, -1] = 0.5 * (p.off_distance_m / p.sigma_m) ** 2
    return emit, pos


def align_to_network(
    target: LineString, lines: list[LineString], p: Params = Params(), junctions=None
) -> PathResult:
    """Best path of candidates along the target, as one stretch per candidate on it."""
    if not lines or target is None or target.length == 0:
        return PathResult()
    tau = sample_points(target, p)
    emit, pos = emissions(target, lines, tau, p)
    jn = junctions if junctions is not None else build_junctions(lines, p)
    dtau = np.diff(tau, prepend=0.0)
    states, via = _viterbi(
        emit, pos, dtau, jn.frm, jn.to, jn.a_frm, jn.a_to, jn.extra,
        p.beta_m, p.switch_cost, p.off_switch_cost, max(p.step_m, dtau.max()),
    )  # fmt: skip
    off = 2 * len(lines)
    seg = np.where(states == off, -1, states // 2)
    return PathResult(
        stretches=slice_path(target, lines, tau, pos, states, via, jn, off),
        states=seg,
        off_fraction=float((states == off).mean()),
        n_points=len(tau),
    )


# --------------------------------------------------------------------------------------
# Slicing


def _runs(states: np.ndarray) -> list[tuple[int, int, int]]:
    """(state, first point, last point) of each run of equal states."""
    cut = np.flatnonzero(np.diff(states)) + 1
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut - 1, [len(states) - 1]])
    return [(int(states[a]), int(a), int(b)) for a, b in zip(starts, ends, strict=True)]


def slice_path(target, lines, tau, pos, states, via, jn: Junctions, off: int):
    """Turn a state sequence into one stretch per segment on the path."""
    runs = _runs(states)
    pieces: list[tuple[int, Stretch]] = []

    def locate_on_target(line, at, lo, hi):
        pt = shapely.line_interpolate_point(line, at)
        return float(np.clip(shapely.line_locate_point(target, pt), lo, hi))

    # Boundaries between consecutive runs: target metres, and segment metres on each side.
    bounds = []  # per boundary r (between run r and r+1): (tau_end_r, base_end_r, tau_start, base_start)
    for r in range(len(runs) - 1):
        s0, _, t0_end = runs[r]
        s1, t1_start, _ = runs[r + 1]
        lo, hi = tau[t0_end], tau[t1_start]
        q = int(via[t1_start])
        if q >= 0 and s0 != off and s1 != off:
            i, _j = int(jn.frm[q]), int(jn.to[q])
            if jn.via[q] >= 0:
                k = int(jn.via[q])
                t_in = locate_on_target(lines[k], jn.via_lo[q], lo, hi)
                t_out = locate_on_target(lines[k], jn.via_hi[q], lo, hi)
                t_in, t_out = min(t_in, t_out), max(t_in, t_out)
                pieces.append(
                    (
                        k,
                        Stretch(
                            t_in,
                            t_out,
                            min(jn.via_lo[q], jn.via_hi[q]),
                            max(jn.via_lo[q], jn.via_hi[q]),
                            jn.via_hi[q] < jn.via_lo[q],
                        ),
                    )
                )
                bounds.append((t_in, jn.a_frm[q], t_out, jn.a_to[q]))
            else:
                t_j = locate_on_target(lines[i], jn.a_frm[q], lo, hi)
                bounds.append((t_j, jn.a_frm[q], t_j, jn.a_to[q]))
        else:
            mid = (lo + hi) / 2
            bounds.append((mid, None, mid, None))

    for r, (s, a, b) in enumerate(runs):
        if s == off:
            continue
        i, reversed_ = s // 2, s % 2 == 1
        line = lines[i]
        # A boundary that isn't a junction (an end of the target, or a step off the
        # network) is pulled back to where the segment really ends beside the target: a run
        # can stay on a segment a few points past its end before leaving it.
        if r == 0 or bounds[r - 1][3] is None:
            t_lo = 0.0 if r == 0 else bounds[r - 1][2]
            base_lo = _locate(line, target, t_lo)
            t_lo = max(t_lo, _locate(target, line, base_lo))
        else:
            t_lo, base_lo = bounds[r - 1][2], bounds[r - 1][3]
        if r == len(runs) - 1 or bounds[r][1] is None:
            t_hi = float(tau[-1]) if r == len(runs) - 1 else bounds[r][0]
            base_hi = _locate(line, target, t_hi)
            t_hi = min(t_hi, _locate(target, line, base_hi))
        else:
            t_hi, base_hi = bounds[r][0], bounds[r][1]
        t_hi = max(t_hi, t_lo)
        pieces.append(
            (i, Stretch(t_lo, t_hi, min(base_lo, base_hi), max(base_lo, base_hi), reversed_,
                        b - a + 1))
        )  # fmt: skip

    out: dict[int, Stretch] = {}
    for i, st in pieces:
        if i not in out:
            out[i] = st
            continue
        cur = out[i]
        if cur.reversed != st.reversed:
            # Keep the direction with more of the target; rare (a loop or a doubling back).
            if (st.target_hi - st.target_lo) > (cur.target_hi - cur.target_lo):
                out[i] = st
            continue
        out[i] = Stretch(
            min(cur.target_lo, st.target_lo),
            max(cur.target_hi, st.target_hi),
            min(cur.base_lo, st.base_lo),
            max(cur.base_hi, st.base_hi),
            cur.reversed,
            cur.n_points + st.n_points,
        )
    return out


def _locate(line: LineString, target: LineString, t: float) -> float:
    return float(shapely.line_locate_point(line, shapely.line_interpolate_point(target, t)))


def to_alignment(st: Stretch, target_length: float, base_length: float) -> AlignmentResult:
    """A stretch as the engine's alignment (fractions of each line, start below end)."""

    def frac(x, n):
        return float(np.clip(x / n, 0.0, 1.0)) if n > 0 else 0.0

    return AlignmentResult(
        overture_start_frac=frac(st.base_lo, base_length),
        overture_end_frac=frac(st.base_hi, base_length),
        dataset_start_frac=frac(st.target_lo, target_length),
        dataset_end_frac=frac(st.target_hi, target_length),
        is_reversed=bool(st.reversed),
    )


# --------------------------------------------------------------------------------------
# Features with a given alignment


def compute_features_with(ref: Roads, target: Roads, override: list) -> PairFeatures:
    """The engine's ``compute_features``, with ``override[i]`` as pair i's alignment.

    Pairs whose override is None keep the engine's own alignment. Everything else (the
    features computed from the aligned parts and the whole lines) is the engine's code.
    """
    usable = np.flatnonzero(
        engine_features._is_usable(engine_features._to_line_array(ref.lines))
        & engine_features._is_usable(engine_features._to_line_array(target.lines))
    )
    original = engine_features.align_line_arrays

    def aligned(ref_lines, target_lines):
        own = original(ref_lines, target_lines)
        return [o if override[i] is None else override[i] for i, o in zip(usable, own)]

    engine_features.align_line_arrays = aligned
    try:
        return engine_features.compute_features(ref, target)
    finally:
        engine_features.align_line_arrays = original
