"""Carriageway runs from segment pairing (E6, second detector).

Replaces ``chains.py``'s detector, whose rules cost a third of today's exception links (the
review of PR #581). Overture only: the city network is never read. Four changes:

- **Pair on segments, not chains.** Every eligible segment is sampled at 2.5 m cell centres.
  A sample pairs with its nearest opposing segment: antiparallel within 20 degrees, 4-30 m
  apart, on the dataset's driving side, no third street line between. Paired samples join
  into a run along a segment, across a continuation at a node, across up to 10 m of unpaired
  samples, and to the partner's sample opposite; the partner may change. There is no
  steadiness test over the whole run (the 20-degree test already limits how fast the gap
  changes).
- **Short stretches need a shared node.** A run is *closed* when, within 60 m of its paired
  stretch, one side arrives at a node the other side leaves. Accepted: no name conflict, and
  30 m or more with agreeing names or closure, or under 30 m with closure. Names alone never
  accept a short stretch.
- **Wedge legs.** Within 60 m of a node where one eligible segment arrives and another leaves
  within 45 degrees of turning back (a split or merge), the legs walking back and forward from
  it pair at up to 45 degrees and down to 0.5 m apart, if their names don't conflict.
- **Roundabout guard.** Segments on a small round face of one-way lines are never paired.

The core (``detect``, ``build_runs``, ``accept``) works on plain arrays in metres so the unit
tests can drive it with made-up geometry; ``city_runs`` loads a city and caches the result.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from chains import _angle, _nodes, _rank_table, names_conflict
from common import heading_at

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


@dataclass(frozen=True)
class Options:
    step_m: float = 2.5  # sample cell
    anti_deg: float = 20.0  # antiparallel within this
    gap_min_m: float = 4.0
    gap_max_m: float = 30.0
    between_deg: float = 30.0  # a third street line this close to parallel blocks a sample
    tie_m: float = 0.5  # the nearest partner must be this much nearer than the next
    bridge_m: float = 10.0  # unpaired stretch a run carries across
    turn_deg: float = 30.0  # e continues into f
    rank_step: int = 1
    heading_reach_m: float = 10.0  # headings at a node
    closure_m: float = 60.0  # closure node within this of the paired stretch
    rings: bool = True  # roundabout guard
    ring_perimeter_m: float = 400.0
    ring_compact: float = 0.6  # 4 pi area / perimeter^2
    ring_corner_deg: float = 50.0  # a round face has at most one corner sharper than this
    loops: bool = False  # turning-loop guard (the audit's first revision; see find_loops)
    loops2: bool = False  # also detour loops joined at two nodes (the second revision)
    loop_detour: float = 1.4
    sides2: bool = False  # colour sides through continuations too (E2; see colour_sides)
    loop_perimeter_m: float = 600.0
    wedge: bool = True
    wedge_deg: float = 45.0
    wedge_m: float = 60.0
    wedge_gap_min_m: float = 0.5
    run_min_m: float = 30.0


DEFAULT = Options()
REVISED = Options(loops=True)  # the audit's first revision
REVISED2 = Options(loops=True, loops2=True)  # the audit's second revision
REVISED3 = Options(loops=True, loops2=True, sides2=True)  # E2: sides through continuations


@dataclass
class Network:
    """One city's Overture segments, projected to metres."""

    lines: np.ndarray  # LineStrings in metres (None where missing)
    travel: np.ndarray  # 1 along, -1 against, 0 both ways or unknown
    names: np.ndarray  # normalised primary names ("" when unnamed)
    cls: np.ndarray  # Overture class, lower case
    sub: np.ndarray  # subclass, lower case
    rank: np.ndarray = field(default=None)  # street rank (0 for not a street)

    def __post_init__(self) -> None:
        if self.rank is None:
            ranks = _rank_table()
            self.rank = np.array([ranks.get(c, 0) for c in self.cls], dtype=int)
        self.ok = ~shapely.is_missing(self.lines)
        self.length = np.where(self.ok, np.nan_to_num(shapely.length(self.lines)), 0.0)


# --- roundabout guard ------------------------------------------------------------------------


def find_rings(lines: np.ndarray, use: np.ndarray, o: Options = DEFAULT) -> np.ndarray:
    """Segments on a small round face of the ``use`` lines (a roundabout).

    A face is round when its perimeter is at most 400 m, its compactness at least 0.6 and at
    most one corner of its outline (simplified at 0.5 m) turns by more than 50 degrees. A
    square junction box (four corners) and a lens-shaped island (two) are not round.
    """
    idx = np.flatnonzero(use)
    out = np.zeros(len(lines), dtype=bool)
    if not len(idx):
        return out
    polys = shapely.get_parts(shapely.polygonize(list(lines[idx])))
    if not len(polys):
        return out
    per = shapely.length(polys)
    area = shapely.area(polys)
    small = (per <= o.ring_perimeter_m) & (4 * np.pi * area / per**2 >= o.ring_compact)
    rings = []
    for poly in polys[small]:
        ring = shapely.get_exterior_ring(poly)
        xy = shapely.get_coordinates(shapely.simplify(ring, 0.5))[:-1]
        before = xy - np.roll(xy, 1, axis=0)
        after = np.roll(xy, -1, axis=0) - xy
        if len(xy) >= 6 and (_angle(before, after) > o.ring_corner_deg).sum() <= 1:
            rings.append(ring)
    if not rings:
        return out
    tree = shapely.STRtree(shapely.buffer(np.array(rings, dtype=object), 0.3))
    hit, _ = tree.query(lines[idx], predicate="within")
    out[idx[np.unique(hit)]] = True
    return out


def find_loops(
    lines: np.ndarray,
    travel: np.ndarray,
    use: np.ndarray,
    o: Options = DEFAULT,
    names: np.ndarray | None = None,
) -> np.ndarray:
    """Segments on a turning loop: a face of the ``use`` lines (streets and service ways, any
    direction), at most 600 m round, bounded only by one-way lines, which other lines join at
    one node at most. A lens, a roundabout approach or a T-junction triangle is joined at two
    nodes or more; a loop at a dead end (a drop-off or turning loop) at one.

    With ``loops2``, also a face joined at exactly two nodes whose longer side between them is
    a detour: at least 1.4 times the straight distance between the two nodes and 1.4 times the
    shorter side (a drop-off loop beside a lane's one-way end, where a driveway meets the far
    node), and the two sides circulate (one travels from the first node to the second, the
    other back), and the longer side carries no street name the shorter lacks (a loop is part
    of the lane it ends; a city block of one-way streets goes round other streets). A lens has
    two sides of about the chord's length; a divided bend, two alike; a one-way service road
    beside a carriageway travels the same way, so it isn't a loop.
    """
    from scipy.spatial import cKDTree

    oneway = travel != 0

    idx = np.flatnonzero(use)
    out = np.zeros(len(lines), dtype=bool)
    if not len(idx):
        return out
    polys = shapely.get_parts(shapely.polygonize(list(lines[idx])))
    polys = polys[shapely.length(polys) <= o.loop_perimeter_m] if len(polys) else polys
    if not len(polys):
        return out
    rings = shapely.buffer(shapely.get_exterior_ring(polys), 0.3)
    on, face = shapely.STRtree(rings).query(lines[idx], predicate="within")
    ends = np.concatenate(
        [shapely.get_coordinates(shapely.get_point(lines[idx], k)) for k in (0, -1)]
    )
    owner = np.r_[idx, idx]
    tree = cKDTree(ends)
    for f in np.unique(face):
        bound = idx[on[face == f]]
        if not len(bound) or not oneway[bound].all():
            continue
        bset = set(bound.tolist())
        joined = set()
        for b in bound:
            for k in (0, -1):
                p = shapely.get_coordinates(shapely.get_point(lines[b], k))[0]
                near = owner[tree.query_ball_point(p, 0.6)]
                if any(n not in bset for n in near):
                    joined.add((round(p[0], 0), round(p[1], 0)))
        if len(joined) <= 1 or (
            len(joined) == 2
            and o.loops2
            and _detour(lines, travel, bound, joined, o.loop_detour, names)
        ):
            out[bound] = True
    return out


def _detour(
    lines: np.ndarray,
    travel: np.ndarray,
    bound: np.ndarray,
    joined: set,
    ratio: float,
    names: np.ndarray | None = None,
) -> bool:
    """Whether the face's two sides between its joined nodes circulate and the longer is a
    detour that names no other street."""
    key = lambda p: (round(p[0], 0), round(p[1], 0))  # noqa: E731
    ends = {}
    for b in bound:
        xy = shapely.get_coordinates(lines[b])
        ends[int(b)] = (key(xy[0]), key(xy[-1]), float(shapely.length(lines[b])))
    a, z = sorted(joined)
    sides, ways, called = [], [], []
    for first in [b for b, (p, q, _) in ends.items() if a in (p, q)]:
        total, at, seg, seen, way = 0.0, a, first, set(), set()
        side_names = set()
        while seg is not None and seg not in seen:
            seen.add(seg)
            p, q, length = ends[seg]
            total += length
            if names is not None and names[seg]:
                side_names.add(names[seg])
            # +1 when walking away from ``a`` goes along the segment's travel
            way.add(int(travel[seg]) if p == at else -int(travel[seg]))
            at = q if p == at else p
            if at == z:
                break
            seg = next(
                (b for b, (p2, q2, _) in ends.items() if b not in seen and at in (p2, q2)), None
            )
        if at == z:
            sides.append(total)
            ways.append(way.pop() if len(way) == 1 else 0)
            called.append(side_names)
    if len(sides) != 2 or sorted(ways) != [-1, 1]:
        return False
    chord = float(np.hypot(a[0] - z[0], a[1] - z[1]))
    j = int(np.argmax(sides))
    longer, shorter = sides[j], sides[1 - j]
    if called[j] - called[1 - j]:
        return False
    return longer >= ratio * max(chord, 1e-9) and longer >= ratio * shorter


# --- pairing ---------------------------------------------------------------------------------


def _by_node(nodes: np.ndarray) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for i, k in enumerate(nodes):
        out.setdefault(int(k), []).append(i)
    return out


def detect(net: Network, o: Options = DEFAULT) -> dict:
    """Pair every sample of every eligible segment with its opposing segment.

    Eligible: one-way over the whole length, a street class, not subclass ``link``, not on a
    roundabout. Returns the sample table and what ``build_runs`` needs.
    """
    oneway = (net.travel != 0) & net.ok & (net.length > 0)
    street = (net.rank > 0) & (net.sub != "link")
    elig = oneway & street
    ring = np.zeros(len(net.travel), dtype=bool)
    if o.rings:
        ring = find_rings(net.lines, oneway & ((net.rank > 0) | (net.cls == "service")), o)
        elig &= ~ring
    loop = np.zeros(len(net.travel), dtype=bool)
    if o.loops:
        loop = find_loops(
            net.lines,
            np.where(oneway, net.travel, 0),
            net.ok & ((net.rank > 0) | (net.cls == "service")),
            o,
            net.names,
        )
        elig &= ~loop
    seg = np.flatnonzero(elig)
    n = len(seg)
    lines = net.lines[seg].copy()
    back = net.travel[seg] < 0
    lines[back] = shapely.reverse(lines[back])  # every line now runs along its travel
    L = shapely.length(lines) if n else np.zeros(0)
    start = shapely.get_coordinates(shapely.get_point(lines, 0)) if n else np.zeros((0, 2))
    end = shapely.get_coordinates(shapely.get_point(lines, -1)) if n else np.zeros((0, 2))
    node = _nodes(np.concatenate([start, end])) if n else np.zeros(0, dtype=int)
    s_node, e_node = node[:n], node[n:]
    reach = np.minimum(o.heading_reach_m, L)
    h_out = shapely.get_coordinates(shapely.line_interpolate_point(lines, reach)) - start
    h_in = end - shapely.get_coordinates(shapely.line_interpolate_point(lines, L - reach))
    names = net.names[seg]

    # samples at cell centres
    nc = np.maximum(np.ceil(L / o.step_m).astype(int), 1)
    owner = np.repeat(np.arange(n), nc)
    first = np.cumsum(nc) - nc
    k = np.arange(owner.size) - first[owner]
    w = (L / nc)[owner]
    t = (k + 0.5) * w
    pts = shapely.line_interpolate_point(lines[owner], t)
    xy = shapely.get_coordinates(pts) if len(pts) else np.zeros((0, 2))
    hP = heading_at(lines[owner], t, reach=2.5)

    si, qj = shapely.STRtree(lines).query(pts, predicate="dwithin", distance=o.gap_max_m)
    keep = qj != owner[si]
    si, qj = si[keep], qj[keep]
    Q = lines[qj]
    u = shapely.line_locate_point(Q, pts[si])
    xy_f = shapely.get_coordinates(shapely.line_interpolate_point(Q, u)).reshape(-1, 2)
    off = xy_f - xy[si]
    gap = np.hypot(off[:, 0], off[:, 1])
    beyond = (u <= 0.05) | (u >= L[qj] - 0.05)  # the foot is the other line's end
    ang = _angle(hP[si], -heading_at(Q, u, reach=2.5))
    left = (hP[si, 0] * off[:, 1] - hP[si, 1] * off[:, 0]) > 0
    base = (ang <= o.anti_deg) & ~beyond & (gap >= o.gap_min_m) & (gap <= o.gap_max_m)

    by_start, by_end = _by_node(s_node), _by_node(e_node)

    # Continuations: f leaves where e arrives, turning 30 degrees or less, class ranks within
    # one, names not in conflict.
    ee, ff = [], []
    for e in range(n):
        for f in by_start.get(int(e_node[e]), ()):
            if f != e:
                ee.append(e)
                ff.append(f)
    ee, ff = np.array(ee, dtype=int), np.array(ff, dtype=int)
    if len(ee):
        turn = _angle(h_in[ee], h_out[ff])
        valid = (turn <= o.turn_deg) & (
            np.abs(net.rank[seg[ee]] - net.rank[seg[ff]]) <= o.rank_step
        )
        valid &= np.array([not names_conflict(names[x], names[y]) for x, y in zip(ee, ff)], bool)
        ee, ff = ee[valid], ff[valid]

    # Wedge legs: e arrives at a node and f leaves it, turning back within 45 degrees. The
    # segments walked back from e and forward from f (by turns of 30 degrees or less, within
    # 60 m) may pair at up to 45 degrees and 0.5 m, near that node.
    wedge = np.zeros(len(si), dtype=bool)
    if o.wedge and n:

        def preds(y):
            return [
                z
                for z in by_end.get(int(s_node[y]), ())
                if z != y and _angle(h_in[[z]], h_out[[y]])[0] <= o.turn_deg
            ]

        def succs(y):
            return [
                z
                for z in by_start.get(int(e_node[y]), ())
                if z != y and _angle(h_in[[y]], h_out[[z]])[0] <= o.turn_deg
            ]

        def walk(x, step):
            dist = {x: 0.0}
            todo = [x]
            while todo:
                y = todo.pop()
                for z in step(y):
                    if z in dist or dist[y] + L[y] > o.wedge_m:
                        continue
                    dist[z] = dist[y] + L[y]
                    todo.append(z)
            return dist

        keys: set[int] = set()
        split_nodes = []
        for e in range(n):
            for f in by_start.get(int(e_node[e]), ()):
                if f == e or _angle(-h_in[[e]], h_out[[f]])[0] > o.wedge_deg:
                    continue
                if names_conflict(names[e], names[f]):
                    continue
                split_nodes.append(end[e])
                for x in walk(e, preds):
                    for y in walk(f, succs):
                        keys.add(x * n + y)
                        keys.add(y * n + x)
        if keys:
            from scipy.spatial import cKDTree

            wedge = np.isin(owner[si].astype(np.int64) * n + qj, np.fromiter(keys, np.int64))
            near, _ = cKDTree(np.array(split_nodes)).query(xy[si])
            wedge &= near <= o.wedge_m
            base |= (
                wedge
                & (ang <= o.wedge_deg)
                & ~beyond
                & (gap >= o.wedge_gap_min_m)
                & (gap <= o.gap_max_m)
            )

    # Nothing between: no third street line crossing 10-90% of the connector within 30
    # degrees of parallel to the sample's travel.
    streets = np.flatnonzero((net.rank > 0) & net.ok)
    look = np.flatnonzero(base)
    blocked = np.zeros(len(si), dtype=bool)
    if len(look) and len(streets):
        a = xy[si[look]] + 0.1 * off[look]
        b = xy[si[look]] + 0.9 * off[look]
        conn = shapely.linestrings(np.stack([a, b], axis=1))
        ci, sj = shapely.STRtree(net.lines[streets]).query(conn, predicate="intersects")
        if len(ci):
            other = streets[sj]
            row = look[ci]
            third = (other != seg[owner[si[row]]]) & (other != seg[qj[row]])
            mid = shapely.line_interpolate_point(conn[ci], 0.5, normalized=True)
            at = shapely.line_locate_point(net.lines[other], mid)
            an = _angle(heading_at(net.lines[other], at), hP[si[row]])
            parallel = np.minimum(an, 180 - an) <= o.between_deg
            np.logical_or.at(blocked, row[third & parallel], True)
    cand = base & ~blocked
    left_share = float(left[cand].mean()) if cand.any() else np.nan
    hand_left = bool(left_share >= 0.5)
    paired = cand & (left == hand_left)

    # Each sample keeps its nearest partner, unless the next is within 0.5 m of it.
    S = pd.DataFrame({"s": si, "q": qj, "u": u, "gap": gap})[paired].sort_values(["s", "gap"])
    if len(S):
        s_arr, g_arr = S["s"].to_numpy(), S["gap"].to_numpy()
        lead = np.r_[True, s_arr[1:] != s_arr[:-1]]
        has_next = np.r_[s_arr[1:] == s_arr[:-1], False]
        nxt = np.where(has_next, np.r_[g_arr[1:], np.inf], np.inf)
        S = S[lead & ((nxt - g_arr) > o.tie_m)]
    ns = owner.size
    part = np.full(ns, -1)
    pu = np.full(ns, np.nan)
    pg = np.full(ns, np.nan)
    part[S["s"].to_numpy()] = S["q"].to_numpy()
    pu[S["s"].to_numpy()] = S["u"].to_numpy()
    pg[S["s"].to_numpy()] = S["gap"].to_numpy()
    sel = pd.DataFrame({"s": si, "q": qj, "ang": ang, "wedge": wedge})
    sel = sel[part[sel["s"].to_numpy()] == sel["q"].to_numpy()].drop_duplicates("s")
    pang = np.full(ns, np.nan)
    pang[sel["s"].to_numpy()] = sel["ang"].to_numpy()

    mutual = _back_to(part, pu, owner, first, nc, L) >= 0
    return {
        "o": o,
        "seg": seg,
        "lines": lines,
        "L": L,
        "s_node": s_node,
        "e_node": e_node,
        "nc": nc,
        "first": first,
        "owner": owner,
        "t": t,
        "w": w,
        "xy": xy,
        "part": part,
        "pu": pu,
        "pg": pg,
        "pang": pang,
        "mutual": mutual,
        "cont": (ee, ff),
        "hand_left": hand_left,
        "left_share": left_share,
        "ring": ring,
        "loop": loop,
        "names": names,
    }


def _back_to(part, pu, owner, first, nc, L) -> np.ndarray:
    """For each paired sample, the partner's sample at its foot (or within two cells, nearest
    first) that pairs back with the sample's segment; -1 where there is none (not mutual)."""
    isp = np.flatnonzero(part >= 0)
    back = np.full(len(part), -1)
    if len(isp):
        qq = part[isp]
        kq = np.clip((pu[isp] / (L[qq] / nc[qq])).astype(int), 0, nc[qq] - 1)
        for dk in (0, -1, 1, -2, 2):
            ss = first[qq] + np.clip(kq + dk, 0, nc[qq] - 1)
            hit = (part[ss] == owner[isp]) & (back[isp] < 0)
            back[isp[hit]] = ss[hit]
    return back


# --- runs ------------------------------------------------------------------------------------


def colour_sides(facing, same=()) -> tuple[dict, int]:
    """Two-colour a run's segments: facing pairs take opposite sides, ``same`` pairs (one
    continuing the other) the same side. Without ``same`` each group of facing pairs is
    coloured on its own, so two groups of one run can be coloured the other way round; with
    it the run's sides carry on along each carriageway. Returns the colours and the number
    of pairs the colouring contradicts (an odd cycle; first colour wins)."""
    nb: dict = {}
    for x, y in facing:
        nb.setdefault(x, []).append((y, 1))
        nb.setdefault(y, []).append((x, 1))
    for x, y in same:
        if x == y:
            continue
        nb.setdefault(x, []).append((y, 0))
        nb.setdefault(y, []).append((x, 0))
    col: dict = {}
    bad = 0
    for s0 in nb:
        if s0 in col:
            continue
        col[s0] = 0
        todo = [s0]
        while todo:
            x = todo.pop()
            for y, flip in nb[x]:
                want = col[x] ^ flip
                if y not in col:
                    col[y] = want
                    todo.append(y)
                elif col[y] != want:
                    bad += 1
    return col, bad // 2


def build_runs(net: Network, D: dict) -> tuple[pd.DataFrame, ...]:
    """Join mutual paired samples into runs.

    Returns ``runs`` (one row per run: metres, gap, names, closure, wedge share), ``members``
    (each pair of segments facing in a run, with the metres they face over), ``tapers``
    (segment pairs that meet at a closure node beyond the paired stretch), ``samples`` and
    ``sides`` (each run's segments, coloured 0 or 1 by side).
    Segment numbers in ``members`` and ``tapers`` (``a``, ``b``) are rows of the network.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    o = D["o"]
    part = np.where(D["mutual"], D["part"], -1)
    owner, t, w, L, seg = D["owner"], D["t"], D["w"], D["L"], D["seg"]
    ns = len(owner)
    idx = np.flatnonzero(part >= 0)
    footxy = np.full((ns, 2), np.nan)
    if len(idx):
        footxy[idx] = shapely.get_coordinates(
            shapely.line_interpolate_point(D["lines"][part[idx]], D["pu"][idx])
        )

    def feet_close(a, b, along):  # feet stay continuous
        return np.hypot(*(footxy[a] - footxy[b]).T) <= 3 * along + 5

    ea, eb = [], []
    # along a segment, across up to 10 m unpaired
    if len(idx) > 1:
        a, b = idx[:-1], idx[1:]
        along = t[b] - t[a]
        ok = (owner[a] == owner[b]) & (along - w[b] <= o.bridge_m + 1e-6) & feet_close(a, b, along)
        ea += list(a[ok])
        eb += list(b[ok])
    # across a continuation
    firstp, lastp = {}, {}
    for s in idx:
        firstp.setdefault(owner[s], s)
        lastp[owner[s]] = s
    for e, f in zip(*D["cont"]):
        if e in lastp and f in firstp:
            a, b = lastp[e], firstp[f]
            de = L[e] - t[a] - w[a] / 2
            df = t[b] - w[b] / 2
            if de + df <= o.bridge_m + 1e-6 and feet_close(a, b, de + df + (w[a] + w[b]) / 2):
                ea.append(a)
                eb.append(b)
    # to the partner's sample opposite
    back = _back_to(part, D["pu"], owner, D["first"], D["nc"], L)[idx]
    ea += list(idx[back >= 0])
    eb += list(back[back >= 0])
    graph = coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(ns, ns))
    comp_of = connected_components(graph, directed=False)[1]
    names = D["names"]
    T = pd.DataFrame(
        {
            "s": idx,
            "comp": comp_of[idx],
            "p": owner[idx],
            "q": part[idx],
            "w": w[idx],
            "gap": D["pg"][idx],
            "ang": D["pang"][idx],
        }
    )
    pairs = list(zip(names[T["p"]], names[T["q"]]))
    conflict = {key: names_conflict(*key) for key in set(pairs)}
    T["conf"] = [conflict[key] for key in pairs]
    T["agree"] = np.array([bool(x and y) for x, y in pairs], dtype=bool) & ~T["conf"].to_numpy(bool)
    T["unnamed"] = np.array([not x and not y for x, y in pairs], dtype=bool)
    T["wide"] = T["ang"] > o.anti_deg

    M = T.groupby(["comp", "p", "q"], sort=False)["w"].sum().reset_index()
    M["a"] = seg[M["p"]]
    M["b"] = seg[M["q"]]
    g = T.groupby("comp", sort=False)
    wsum = lambda col: T["w"].where(T[col], 0.0).groupby(T["comp"]).sum() / 2  # noqa: E731
    R = pd.DataFrame(
        {
            "metres": g["w"].sum() / 2,
            "gap": g["gap"].median(),
            "gap_q25": g["gap"].quantile(0.25),
            "gap_q75": g["gap"].quantile(0.75),
            "gap_min": g["gap"].min(),
            "gap_max": g["gap"].max(),
            "angle": g["ang"].mean(),
            "agree_m": wsum("agree"),
            "conf_m": wsum("conf"),
            "unnamed_m": wsum("unnamed"),
            "wide_m": wsum("wide"),
            "nseg": g["p"].nunique(),
        }
    )
    R["spread"] = (R["gap_q75"] - R["gap_q25"]) / R["gap"]

    # Closure: colour the run's segments in two sides, carry each side on by continuations
    # (forward from one, backward from the other, up to 60 m), and look for a node where one
    # side arrives and the other leaves.
    s_node, e_node = D["s_node"], D["e_node"]
    nxt, prv = {}, {}
    for e, f in zip(*D["cont"]):
        nxt.setdefault(e, []).append(f)
        prv.setdefault(f, []).append(e)
    closed, tapers, sides = {}, [], []
    for c, mm in M.groupby("comp", sort=False):
        adj: dict[int, set] = {}
        for p_, q_ in zip(mm["p"], mm["q"]):
            adj.setdefault(p_, set()).add(q_)
            adj.setdefault(q_, set()).add(p_)
        facing = list(zip(mm["p"], mm["q"]))
        conts = [(x, y) for x in adj for y in nxt.get(x, ()) if y in adj] if o.sides2 else []
        col, _ = colour_sides(facing, conts)
        sides += [(c, int(seg[x]), side) for x, side in col.items()]

        def carry(members, table, col=col):
            out = {x: 0.0 for x in members}
            todo = list(members)
            while todo:
                x = todo.pop()
                for y in table.get(x, ()):
                    d = out[x] + L[y]
                    if y not in out and y not in col and d <= o.closure_m:
                        out[y] = d
                        todo.append(y)
            return out

        n_closed = 0
        for side in (0, 1):
            fwd = carry([x for x in col if col[x] == side], nxt)
            bwd = carry([x for x in col if col[x] != side], prv)
            arrive: dict[int, list[int]] = {}
            for x in fwd:
                arrive.setdefault(int(e_node[x]), []).append(x)
            hit = False
            for y in bwd:
                for x in arrive.get(int(s_node[y]), ()):
                    hit = True
                    tapers.append((c, int(seg[x]), int(seg[y]), int(e_node[x])))
            n_closed += hit
        closed[c] = n_closed
    R["closed"] = pd.Series(closed).reindex(R.index).fillna(0).astype(int)
    TP = pd.DataFrame(tapers, columns=["comp", "a", "b", "node"])
    SD = pd.DataFrame(sides, columns=["comp", "seg", "side"])
    return R, M, TP, T, SD


def accept(R: pd.DataFrame, o: Options = DEFAULT, short_names: bool = False) -> pd.Series:
    """No name conflict over half the run, and: 30 m or more with agreeing names over half
    the run or closure; under 30 m only with closure (or names too, ``short_names``)."""
    named = R["agree_m"] >= 0.5 * R["metres"]
    conflict = R["conf_m"] > 0.5 * R["metres"]
    closed = R["closed"] > 0
    long_ = R["metres"] >= o.run_min_m
    ok = (long_ & (named | closed)) | (~long_ & (closed | (named & short_names)))
    return ok & ~conflict


def owned_pairs(
    R: pd.DataFrame,
    M: pd.DataFrame,
    TP: pd.DataFrame,
    length: np.ndarray,
    accepted: pd.Series,
    facing_min_m: float = 3.0,
) -> pd.DataFrame:
    """Segment pairs a run owns: facing over 3 m or half the shorter, or meeting at closure.

    Both orders, with the run (``comp``) each belongs to.
    """
    keep = accepted[accepted].index
    m = M[M["comp"].isin(keep)]
    short = np.minimum(length[m["a"].to_numpy()], length[m["b"].to_numpy()])
    m = m[m["w"].to_numpy() >= np.minimum(facing_min_m, 0.5 * short)]
    tp = TP[TP["comp"].isin(keep)]
    both = pd.concat([m[["comp", "a", "b"]], tp[["comp", "a", "b"]]])
    both = pd.concat([both, both.rename(columns={"a": "b", "b": "a"})])
    return both.drop_duplicates(["a", "b"]).reset_index(drop=True)


# --- a city ----------------------------------------------------------------------------------


def load_network(dataset: str) -> tuple[Network, object, object, np.ndarray]:
    from chains import _names
    from common import load_networks, project, segment_oneway

    roads, segments = load_networks(dataset)
    road_lines, seg_lines = project(roads, segments)
    low = lambda c: segments[c].fillna("").astype(str).str.lower().to_numpy()  # noqa: E731
    net = Network(
        seg_lines, segment_oneway(segments), _names(segments), low("class"), low("subclass")
    )
    return net, roads, segments, road_lines


# v2: as first audited; v3: with the loop guard; v4: loops joined at two nodes too;
# v5: v4 with sides coloured through continuations (E2)
TAGS = {"v2": DEFAULT, "v3": REVISED, "v4": REVISED2, "v5": REVISED3}


def city_runs(dataset: str, tag: str = "v4") -> dict:
    """Runs of one city, with test-tile flags (cached under out/segruns/)."""
    o = TAGS[tag]
    path = OUT / "segruns" / f"{dataset}_{tag}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    from chains import segment_test_tiles
    from common import test_tile_roads

    net, roads, segments, road_lines = load_network(dataset)
    D = detect(net, o)
    R, M, TP, T, SD = build_runs(net, D)
    R["accepted"] = accept(R, o)
    # A run is near a test tile when a member is in one, or a test-tile city line is within
    # 60 m of a member: such runs are left out of every count and drawing.
    seg_test = segment_test_tiles(dataset, segments)
    road_test = test_tile_roads(dataset, roads)
    test = pd.Series(False, index=R.index)
    mem = SD[["comp", "seg"]]
    near = seg_test[mem["seg"].to_numpy()].copy()
    test_lines = road_lines[road_test & ~shapely.is_missing(road_lines)]
    if len(test_lines):
        hit, _ = shapely.STRtree(test_lines).query(
            net.lines[mem["seg"].to_numpy()], predicate="dwithin", distance=60.0
        )
        near[np.unique(hit)] = True
    test |= (
        pd.Series(near, index=mem["comp"].to_numpy())
        .groupby(level=0)
        .any()
        .reindex(R.index, fill_value=False)
    )
    R["test_tile"] = test
    out = {
        "runs": R,
        "members": M,
        "tapers": TP,
        "samples": T,
        "sides": SD,
        "length": net.length,
        "hand_left": D["hand_left"],
        "left_share": D["left_share"],
        "ring": D["ring"],
        "loop": D["loop"],
        "seg_test": seg_test,
        "detect": {k: D[k] for k in ("seg", "lines", "owner", "t", "xy", "part", "pu", "mutual")},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out
