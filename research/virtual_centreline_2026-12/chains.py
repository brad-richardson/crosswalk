"""Carriageway pairs on chains of one-way Overture segments (E6, design section 1).

Overture only: the city network is never read here. A *chain* is an unbranched path of
one-way street segments, each continuing into the next along its travel. Two chains form a
*run* where, sampled every 5 m, they travel opposite ways side by side at a steady gap, with
the opposing carriageway on the dataset's driving side and no third street line between them.
A run carries on through a taper to a node the two chains share; such a run is *closed*.

``city_runs`` caches each city's chains, runs and member map under ``out/chains/``.
``census_city`` compares the runs with today's exception links: the carriageway pairs of
#574's ``carriageways.parquet`` (``kind == "centreline"``) that arm A links both of.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from common import JOIN_SNAP_M as NODE_SNAP_M  # segment ends this close share a node
from common import SEEDS, heading_at, load_engine, load_networks, log, project, reeval_out

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

# Fixed by the design note (section 1); not tuned here.
CONTINUE_MAX_TURN_DEG = 30.0  # e continues into f
CONTINUE_MAX_RANK_STEP = 1
SAMPLE_M = 5.0
ANTIPARALLEL_MAX_DEG = 20.0
GAP_MIN_M, GAP_MAX_M = 4.0, 30.0
BETWEEN_MAX_DEG = 30.0  # a third street line this close to parallel blocks a sample
RUN_MIN_M = 30.0
SPREAD_MAX = 0.35  # gap IQR over its median
NAME_MIN = 0.85
HAND_MIN = 0.90  # a dataset whose majority side is held by fewer samples is refused
# Working choices where the note is silent (README, deviations).
HEADING_REACH_M = 10.0  # headings at a node: the first / last 10 m of a segment
NEAREST_TIE_M = 0.5  # two partner chains this close in gap: the sample has no unique partner
MEMBER_GRID_M = 0.5  # member-map resolution
FACING_MIN_M = 3.0  # a member pair faces in a run over 3 m, or over half the shorter member
GAP_BANDS = ((4.0, 8.0, "4-8"), (8.0, 15.0, "8-15"), (15.0, 30.0001, "15-30"))


def _rank_table() -> dict[str, int]:
    from steps import STREET_RANKS

    return STREET_RANKS


def _names(segments) -> np.ndarray:
    from steps import _name

    return np.array([_name(v) for v in segments["names"].to_numpy()], dtype=object)


def names_conflict(a: str, b: str) -> bool:
    """Both named, and not the same street: token sort under 0.85, or different numbers."""
    if not a or not b:
        return False
    from crosswalk_engine.names import compute_name_numeric_match
    from rapidfuzz import fuzz

    if fuzz.token_sort_ratio(a, b) / 100 < NAME_MIN:
        return True
    return compute_name_numeric_match(a, b) == 0.0


def gap_band(gap: float) -> str:
    for lo, hi, name in GAP_BANDS:
        if lo <= gap < hi:
            return name
    return "out"


def _angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Angle between vectors, degrees (0-180)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (u * v).sum(axis=1) / (np.hypot(*u.T) * np.hypot(*v.T))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


# --- chains --------------------------------------------------------------------------------


def _nodes(points: np.ndarray) -> np.ndarray:
    """Cluster points within NODE_SNAP_M (single linkage): a node id per point."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    pairs = cKDTree(points).query_pairs(NODE_SNAP_M, output_type="ndarray")
    n = len(points)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def build_chains(segments, sl: np.ndarray, travel: np.ndarray, names: np.ndarray) -> dict:
    """Chains of eligible one-way street segments (design section 1)."""
    ranks = _rank_table()
    classes = segments["class"].fillna("").astype(str).str.lower().to_numpy()
    subclass = segments["subclass"].fillna("").astype(str).str.lower().to_numpy()
    rank = np.array([ranks.get(x, 0) for x in classes])
    ok = ~shapely.is_missing(sl)
    length = np.nan_to_num(shapely.length(sl))
    eligible = (rank > 0) & (subclass != "link") & (travel != 0) & ok & (length > 0)
    if "subtype" in segments.columns:
        eligible &= segments["subtype"].fillna("road").to_numpy() == "road"
    seg = np.flatnonzero(eligible)
    lines = sl[seg].copy()
    back = travel[seg] < 0
    lines[back] = shapely.reverse(lines[back])
    L = shapely.length(lines)
    start = shapely.get_coordinates(shapely.get_point(lines, 0))
    end = shapely.get_coordinates(shapely.get_point(lines, -1))
    node = _nodes(np.concatenate([start, end]))
    n = len(seg)
    s_node, e_node = node[:n], node[n:]
    reach = np.minimum(HEADING_REACH_M, L)
    h_out = shapely.get_coordinates(shapely.line_interpolate_point(lines, reach)) - start
    h_in = end - shapely.get_coordinates(shapely.line_interpolate_point(lines, L - reach))
    # Candidate continuations e -> f: f leaves the node where e arrives.
    by_start = pd.Series(np.arange(n)).groupby(s_node).apply(list).to_dict()
    ee, ff = [], []
    for e in range(n):
        for f in by_start.get(e_node[e], ()):
            if f != e:
                ee.append(e)
                ff.append(f)
    ee, ff = np.array(ee, dtype=int), np.array(ff, dtype=int)
    turn = _angle(h_in[ee], h_out[ff]) if len(ee) else np.empty(0)
    valid = (turn <= CONTINUE_MAX_TURN_DEG) & (
        np.abs(rank[seg[ee]] - rank[seg[ff]]) <= CONTINUE_MAX_RANK_STEP
    )
    valid &= np.array(
        [not names_conflict(names[seg[a]], names[seg[b]]) for a, b in zip(ee, ff, strict=True)],
        dtype=bool,
    )
    ee, ff, turn = ee[valid], ff[valid], turn[valid]
    best_next = np.full(n, -1)
    best_prev = np.full(n, -1)
    order = np.argsort(turn, kind="stable")
    for k in order[::-1]:  # smallest turn written last
        best_next[ee[k]] = ff[k]
        best_prev[ff[k]] = ee[k]
    nxt = np.full(n, -1)
    for e in range(n):
        f = best_next[e]
        if f >= 0 and best_prev[f] == e:
            nxt[e] = f
    prev = np.full(n, -1)
    prev[nxt[nxt >= 0]] = np.flatnonzero(nxt >= 0)
    chain_of = np.full(n, -1)
    chains: list[list[int]] = []
    starts = [e for e in range(n) if prev[e] < 0]
    for e in starts:
        path = []
        while e >= 0 and chain_of[e] < 0:
            chain_of[e] = len(chains)
            path.append(e)
            e = nxt[e]
        chains.append(path)
    for e in range(n):  # cycles (roundabouts): break at the lowest edge
        if chain_of[e] >= 0:
            continue
        path = []
        while e >= 0 and chain_of[e] < 0:
            chain_of[e] = len(chains)
            path.append(e)
            e = nxt[e]
        chains.append(path)
    geoms, members, c0s, c1s, sn, en, rk = [], [], [], [], [], [], []
    for path in chains:
        coords, cum, c0, c1 = [], 0.0, [], []
        for e in path:
            xy = shapely.get_coordinates(lines[e])
            if coords:
                jump = float(np.hypot(*(xy[0] - coords[-1])))
                cum += jump
                xy = xy[1:] if jump < 1e-9 else xy
            c0.append(cum)
            cum += float(L[e])
            c1.append(cum)
            coords.extend(xy.tolist())
        geoms.append(shapely.linestrings(coords))
        members.append(seg[path])
        c0s.append(np.array(c0))
        c1s.append(np.array(c1))
        sn.append(int(s_node[path[0]]))
        en.append(int(e_node[path[-1]]))
        rk.append(int(rank[seg[path]].min()))
    return {
        "lines": np.array(geoms, dtype=object),
        "members": members,
        "c0": c0s,
        "c1": c1s,
        "start_node": np.array(sn),
        "end_node": np.array(en),
        "rank": np.array(rk),
        "eligible": seg,
        "rank_of_segment": rank,
    }


def chain_name(ch: dict, k: int, t0: float, t1: float, names: np.ndarray) -> str:
    """The chain's name over [t0, t1]: the named member covering most of it, or ''."""
    best, metres = "", 0.0
    for s, a, b in zip(ch["members"][k], ch["c0"][k], ch["c1"][k], strict=True):
        m = min(b, t1) - max(a, t0)
        if m > metres and names[s]:
            best, metres = names[s], m
    return best


# --- runs ----------------------------------------------------------------------------------


def _samples(lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample positions every <= SAMPLE_M along each line, both ends included."""
    L = shapely.length(lines)
    n = np.maximum(np.ceil(L / SAMPLE_M).astype(int), 1) + 1
    owner = np.repeat(np.arange(len(lines)), n)
    first = np.repeat(np.cumsum(n) - n, n)
    k = np.arange(owner.size) - first
    t = L[owner] * k / (n[owner] - 1)
    return owner, t


def find_runs(segments, sl: np.ndarray, travel: np.ndarray, names: np.ndarray) -> dict:
    ch = build_chains(segments, sl, travel, names)
    C = ch["lines"]
    nC = len(C)
    owner, t = _samples(C)
    pts = shapely.line_interpolate_point(C[owner], t)
    hP = heading_at(C[owner], t, reach=SAMPLE_M / 2)
    tree = shapely.STRtree(C)
    si, qj = tree.query(pts, predicate="dwithin", distance=GAP_MAX_M)
    keep = qj != owner[si]
    si, qj = si[keep], qj[keep]
    Q = C[qj]
    u = shapely.line_locate_point(Q, pts[si])
    foot = shapely.line_interpolate_point(Q, u)
    xy_p, xy_f = shapely.get_coordinates(pts[si]), shapely.get_coordinates(foot)
    off = xy_f - xy_p
    gap = np.hypot(*off.T)
    LQ = shapely.length(Q)
    beyond = (u <= 0.05) | (u >= LQ - 0.05)
    hQ = heading_at(Q, u, reach=SAMPLE_M / 2)
    anti = _angle(hP[si], -hQ) <= ANTIPARALLEL_MAX_DEG
    left = (hP[si, 0] * off[:, 1] - hP[si, 1] * off[:, 0]) > 0
    base = anti & ~beyond & (gap >= GAP_MIN_M) & (gap <= GAP_MAX_M)
    # Nothing between: a third street line crossing the shrunk connector near-parallel.
    rank = ch["rank_of_segment"]
    street = np.flatnonzero((rank > 0) & ~shapely.is_missing(sl))
    seg_chain = np.full(len(sl), -1)
    for k, m in enumerate(ch["members"]):
        seg_chain[m] = k
    look = np.flatnonzero(base)
    a = xy_p[look] + 0.1 * off[look]
    b = xy_p[look] + 0.9 * off[look]
    connectors = shapely.linestrings(np.stack([a, b], axis=1))
    blocked = np.zeros(len(si), dtype=bool)
    ci, sj = shapely.STRtree(sl[street]).query(connectors, predicate="intersects")
    if len(ci):
        other = street[sj]
        row = look[ci]
        third = (seg_chain[other] != owner[si[row]]) & (seg_chain[other] != qj[row])
        at = shapely.line_locate_point(
            sl[other], shapely.line_interpolate_point(connectors[ci], 0.5, normalized=True)
        )
        ho = heading_at(sl[other], at)
        ang = _angle(ho, hP[si[row]])
        parallel = np.minimum(ang, 180 - ang) <= BETWEEN_MAX_DEG
        np.logical_or.at(blocked, row[third & parallel], True)
    cand = base & ~blocked
    # Handedness: the dataset's majority side among candidate samples.
    n_cand = int(cand.sum())
    left_share = float(left[cand].mean()) if n_cand else np.nan
    hand_left = bool(left_share >= 0.5) if n_cand else True
    hand_share = max(left_share, 1 - left_share) if n_cand else np.nan
    refused_city = bool(n_cand and hand_share < HAND_MIN)
    paired = cand & (left == hand_left)
    # One partner per sample: the nearest, if unique.
    S = pd.DataFrame({"s": si[paired], "q": qj[paired], "gap": gap[paired], "u": u[paired]})
    S = S.sort_values(["s", "gap"]).reset_index(drop=True)
    s_arr, g_arr = S["s"].to_numpy(), S["gap"].to_numpy()
    first = np.r_[True, s_arr[1:] != s_arr[:-1]]
    has_second = np.r_[s_arr[1:] == s_arr[:-1], False]
    second = np.where(has_second, np.r_[g_arr[1:], np.inf], np.inf)
    S = S[first & ((second - g_arr) > NEAREST_TIE_M)]
    S["p"] = owner[S["s"].to_numpy()]
    S["t"] = t[S["s"].to_numpy()]
    # Runs: consecutive paired samples of P with one Q, at least RUN_MIN_M long.
    first_sample = np.r_[0, np.cumsum(np.bincount(owner, minlength=nC))[:-1]]
    S["k"] = S["s"].to_numpy() - first_sample[S["p"].to_numpy()]
    S = S.sort_values(["p", "q", "k"])
    brk = ((S["p"].diff() != 0) | (S["q"].diff() != 0) | (S["k"].diff() != 1)).to_numpy()
    S["stretch"] = np.cumsum(brk) - 1
    stats = {
        "chains": nC,
        "eligible_segments": len(ch["eligible"]),
        "candidate_samples": n_cand,
        "left_share": left_share,
        "hand": "left" if hand_left else "right",
        "refused_city": refused_city,
        "sample_fail": {
            "beyond": int(beyond.sum()),
            "not_antiparallel": int((~anti).sum()),
            "gap_out": int(((gap < GAP_MIN_M) | (gap > GAP_MAX_M)).sum()),
            "blocked": int(blocked.sum()),
            "wrong_side": int((cand & (left != hand_left)).sum()),
        },
    }
    runs = []
    for _, g in S.groupby("stretch", sort=False):
        tt = g["t"].to_numpy()
        if tt[-1] - tt[0] < RUN_MIN_M - 1e-6:
            continue
        runs.append(
            {
                "p": int(g["p"].iat[0]),
                "q": int(g["q"].iat[0]),
                "k0": int(g["k"].iat[0]),
                "k1": int(g["k"].iat[-1]),
                "t": tt,
                "u": g["u"].to_numpy(),
                "gap": g["gap"].to_numpy(),
            }
        )
    return {"chains": ch, "runs": runs, "stats": stats, "samples": (owner, t, first_sample)}


def _taper(C, P: int, Q: int, ts: np.ndarray) -> tuple[bool, np.ndarray, np.ndarray]:
    """Whether the samples ``ts`` of P between the run's edge and the shared node form a
    taper: the gap to Q under 4 m at every one of them. Also their feet on Q and gaps."""
    pts = shapely.line_interpolate_point(np.repeat(C[P], len(ts)), ts)
    uq = shapely.line_locate_point(np.repeat(C[Q], len(ts)), pts)
    gq = shapely.distance(pts, shapely.line_interpolate_point(np.repeat(C[Q], len(ts)), uq))
    return bool((gq < GAP_MIN_M).all()), uq, gq


def classify_runs(found: dict, names: np.ndarray) -> pd.DataFrame:
    """Steadiness, tapers and closure, names, mutuality: each run accepted or refused."""
    ch, runs = found["chains"], found["runs"]
    C = ch["lines"]
    owner, t_all, first_sample = found["samples"]
    n_samples = np.bincount(owner, minlength=len(C))
    rows = []
    for r in runs:
        P, Q = r["p"], r["q"]
        t, u, g = r["t"], r["u"], r["gap"]
        med = float(np.median(g))
        iqr = float(np.subtract(*np.percentile(g, [75, 25])))
        closed = {"start": False, "end": False}
        # Start side: P begins where Q ends (a split ahead of P's travel is P's start).
        taper_t, taper_u, taper_g = [t], [u], [g]
        if r["k0"] > 0 and ch["start_node"][P] == ch["end_node"][Q]:
            ts = t_all[first_sample[P] : first_sample[P] + r["k0"]]
            ok, uq, gq = _taper(C, P, Q, ts)
            if ok:
                closed["start"] = True
                taper_t.insert(0, ts)
                taper_u.insert(0, uq)
                taper_g.insert(0, gq)
        elif r["k0"] == 0 and ch["start_node"][P] == ch["end_node"][Q]:
            closed["start"] = True
        last = n_samples[P] - 1
        if r["k1"] < last and ch["end_node"][P] == ch["start_node"][Q]:
            ts = t_all[first_sample[P] + r["k1"] + 1 : first_sample[P] + last + 1]
            ok, uq, gq = _taper(C, P, Q, ts)
            if ok:
                closed["end"] = True
                taper_t.append(ts)
                taper_u.append(uq)
                taper_g.append(gq)
        elif r["k1"] == last and ch["end_node"][P] == ch["start_node"][Q]:
            closed["end"] = True
        T, U, G = (np.concatenate(x) for x in (taper_t, taper_u, taper_g))
        name_p = chain_name(ch, P, T[0], T[-1], names)
        name_q = chain_name(ch, Q, U.min(), U.max(), names)
        both_named = bool(name_p and name_q)
        conflict = names_conflict(name_p, name_q)
        is_closed = closed["start"] or closed["end"]
        reason = ""
        if iqr > SPREAD_MAX * med:
            reason = "gap_unsteady"
        elif conflict:
            reason = "name_conflict"
        elif not both_named and not is_closed:
            reason = "unnamed_open"
        rows.append(
            {
                "p": P,
                "q": Q,
                "t0": float(T[0]),
                "t1": float(T[-1]),
                "u0": float(U.min()),
                "u1": float(U.max()),
                "paired_m": float(t[-1] - t[0]),
                "length_m": float(T[-1] - T[0]),
                "gap_m": med,
                "gap_iqr": iqr,
                "band": gap_band(med),
                "name_p": name_p,
                "name_q": name_q,
                "both_named": both_named,
                "closed_start": closed["start"],
                "closed_end": closed["end"],
                "closed": is_closed,
                "kind": "named" if both_named else "closed_only",
                "reason": reason,
                "T": T,
                "U": U,
                "G": G,
            }
        )
    R = pd.DataFrame(rows)
    if not len(R):
        return R
    # Mutual: P's run with Q needs a run of Q with P over the stretch it maps to.
    spans: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for P, Q, t0, t1 in zip(R["p"], R["q"], R["t0"], R["t1"], strict=True):
        spans.setdefault((P, Q), []).append((t0, t1))
    mutual = []
    for P, Q, u0, u1 in zip(R["p"], R["q"], R["u0"], R["u1"], strict=True):
        mutual.append(any(min(b, u1) - max(a, u0) > 0 for a, b in spans.get((Q, P), ())))
    R["mutual"] = mutual
    R.loc[(R["reason"] == "") & ~R["mutual"], "reason"] = "not_mutual"
    # Each pair is found from both chains; keep P < Q (the other view is its mirror).
    R["view"] = np.where(R["p"] < R["q"], "kept", "mirror")
    return R


def member_map(ch: dict, R: pd.DataFrame, seg_len: np.ndarray) -> pd.DataFrame:
    """Member segments of each kept run facing each other, and over how many metres."""
    out = []
    for run, (P, Q, T, U) in enumerate(zip(R["p"], R["q"], R["T"], R["U"], strict=True)):
        grid = np.arange(T[0], T[-1] + 1e-9, MEMBER_GRID_M)
        if len(grid) < 2:
            continue
        ug = np.interp(grid, T, U)
        mp = np.searchsorted(ch["c1"][P], grid, side="left").clip(0, len(ch["members"][P]) - 1)
        mq = np.searchsorted(ch["c1"][Q], ug, side="left").clip(0, len(ch["members"][Q]) - 1)
        F = pd.DataFrame(
            {"seg_p": ch["members"][P][mp], "seg_q": ch["members"][Q][mq]}
        ).value_counts()
        for (sp, sq), n in F.items():
            out.append(
                {"run": run, "seg_p": int(sp), "seg_q": int(sq), "facing_m": n * MEMBER_GRID_M}
            )
    M = pd.DataFrame(out, columns=["run", "seg_p", "seg_q", "facing_m"])
    shorter = np.minimum(seg_len[M["seg_p"]], seg_len[M["seg_q"]]) if len(M) else np.empty(0)
    M["member"] = M["facing_m"] >= np.minimum(FACING_MIN_M, 0.5 * shorter)
    return M


# --- per city --------------------------------------------------------------------------------


def segment_test_tiles(dataset: str, segments) -> np.ndarray:
    from crosswalk.evaluation.holdout import candidate_lines_in_test_tiles

    return np.asarray(candidate_lines_in_test_tiles(dataset, segments.geometry), dtype=bool)


def city_runs(dataset: str) -> dict:
    """Chains, runs (both views, with reasons) and the member map of one city (cached)."""
    import pickle

    path = OUT / "chains" / f"{dataset}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    from common import segment_oneway, test_tile_roads

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    roads, segments = load_networks(dataset)
    rl, sl = project(roads, segments)
    travel = segment_oneway(segments)
    names = _names(segments)
    found = find_runs(segments, sl, travel, names)
    R = classify_runs(found, names)
    if found["stats"]["refused_city"] and len(R):
        R.loc[R["reason"] == "", "reason"] = "handedness"
    R["accepted"] = R["reason"] == "" if len(R) else []
    ch = found["chains"]
    kept = R[R["view"] == "kept"].reset_index(drop=True) if len(R) else R
    seg_len = np.where(shapely.is_missing(sl), 0.0, shapely.length(sl))
    M = member_map(ch, kept, seg_len)
    # Development tiles: no member of the run in a test tile, and no city road within 60 m
    # of the run (the drawings show them) in one.
    seg_test = segment_test_tiles(dataset, segments)
    road_test = test_tile_roads(dataset, roads)
    test_roads = rl[road_test & ~shapely.is_missing(rl)]
    near_test = np.zeros(len(kept), dtype=bool)
    C_ = ch["lines"]
    if len(kept):
        from shapely.ops import substring

        runs_geom = np.array(
            [
                shapely.union(substring(C_[p], a, b), substring(C_[q], c, d))
                for p, q, a, b, c, d in zip(
                    kept["p"],
                    kept["q"],
                    kept["t0"],
                    kept["t1"],
                    kept["u0"],
                    kept["u1"],
                    strict=True,
                )
            ],
            dtype=object,
        )
        if len(test_roads):
            hit, _ = shapely.STRtree(test_roads).query(
                runs_geom, predicate="dwithin", distance=60.0
            )
            near_test[np.unique(hit)] = True
        kept["geometry_m"] = runs_geom
    member_test = np.zeros(len(kept), dtype=bool)
    for run, sp, sq in zip(M["run"], M["seg_p"], M["seg_q"], strict=True):
        if seg_test[sp] or seg_test[sq]:
            member_test[run] = True
    if len(kept):
        kept["test_tile"] = member_test | near_test
    out = {
        "dataset": dataset,
        "stats": found["stats"],
        "runs_all": R.drop(columns=["T", "U", "G"]) if len(R) else R,
        "runs": kept,
        "members": M,
        "chains": {
            k: ch[k] for k in ("lines", "members", "c0", "c1", "start_node", "end_node", "rank")
        },
        "segment_ids": segments["id"].to_numpy(),
        "segment_travel": travel,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def city_runs_summary(dataset: str) -> dict:
    import time

    start = time.time()
    found = city_runs(dataset)
    R = found["runs"]
    log(f"{dataset}: {len(R)} runs, {int(R['accepted'].sum()) if len(R) else 0} accepted")
    return {
        "dataset": dataset,
        "stats": found["stats"],
        "runs": R.drop(columns=["T", "U", "G", "geometry_m"], errors="ignore"),
        "seconds": time.time() - start,
    }


def report_runs(results: list[dict], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rows, reasons = [], []
    for res in results:
        R, st = res["runs"], res["stats"]
        dev = R[~R["test_tile"]] if len(R) else R
        acc = dev[dev["accepted"]] if len(dev) else dev
        row = {
            "dataset": res["dataset"],
            "chains": st["chains"],
            "hand": st["hand"],
            "hand_share": round(max(st["left_share"], 1 - st["left_share"]), 3),
            "runs_dev": len(dev),
            "accepted": len(acc),
            "accepted_km": acc["length_m"].sum() / 1000 if len(acc) else 0.0,
            "named": int((acc["kind"] == "named").sum()) if len(acc) else 0,
            "closed_only": int((acc["kind"] == "closed_only").sum()) if len(acc) else 0,
            "closed": int(acc["closed"].sum()) if len(acc) else 0,
            "seconds": round(res["seconds"], 1),
        }
        for _, _, band in GAP_BANDS:
            row[f"gap_{band}"] = int((acc["band"] == band).sum()) if len(acc) else 0
        rows.append(row)
        if len(dev):
            reasons.append(
                dev["reason"].replace("", "accepted").value_counts().rename(res["dataset"])
            )
    T = pd.DataFrame(rows).set_index("dataset")
    T.loc["all"] = T.sum(numeric_only=True)
    T.loc["all", ["hand", "hand_share"]] = ["", np.nan]
    W = pd.concat(reasons, axis=1).fillna(0).astype(int).T if reasons else pd.DataFrame()
    if len(W):
        W.loc["all"] = W.sum()
    pd.set_option("display.width", 250)
    print(T.to_string())
    print(W.to_string())
    T.to_csv(folder / "runs_by_city.csv")
    W.to_csv(folder / "runs_by_reason.csv")


# --- census --------------------------------------------------------------------------------


def census_city(dataset: str) -> dict:
    """Today's exception links (E0 pairs linked both sides in arm A) inside an accepted run."""
    from common import test_tile_roads
    from linking import city_context

    found = city_runs(dataset)
    R, M = found["runs"], found["members"]
    roads, segments = load_networks(dataset)
    acc_runs = set(np.flatnonzero(R["accepted"].to_numpy())) if len(R) else set()
    owned, owned_any = set(), set()
    for run, sp, sq, ok in zip(M["run"], M["seg_p"], M["seg_q"], M["member"], strict=True):
        if not ok:
            continue
        owned_any |= {(sp, sq), (sq, sp)}
        if run in acc_runs:
            owned |= {(sp, sq), (sq, sp)}
    folder = reeval_out()
    pairs = pd.read_parquet(folder / "cands" / dataset / "pairs.parquet", columns=["id", "base_id"])
    cw = pd.read_parquet(folder / "picks" / dataset / "carriageways.parquet")
    cw = cw[cw["kind"] == "centreline"].reset_index(drop=True)
    seg_pos = pd.Series(np.arange(len(segments)), index=segments["id"].to_numpy())
    road_pos = pd.Series(np.arange(len(roads)), index=roads["id"].to_numpy())
    sa = seg_pos[pairs["base_id"].to_numpy()[cw["row_a"]]].to_numpy()
    sb = seg_pos[pairs["base_id"].to_numpy()[cw["row_b"]]].to_numpy()
    rr = road_pos[pairs["id"].to_numpy()[cw["row_a"]]].to_numpy()
    dev = ~test_tile_roads(dataset, roads)[rr]
    own = np.array([(a, b) in owned for a, b in zip(sa, sb, strict=True)], dtype=bool)
    own_any = np.array([(a, b) in owned_any for a, b in zip(sa, sb, strict=True)], dtype=bool)
    shared = cw["shared_m"].to_numpy()
    city = city_context(dataset)
    labels = city["labels"]
    match_rows = set(labels["row"][labels["label"] == "match"])
    no_rows = set(labels["row"][labels["label"] == "no_match"])
    recs, lab_rows = [], []
    for seed in SEEDS:
        arm_a = OUT / "arm_a" / dataset / f"base_{seed}.parquet"
        reason = (
            pd.read_parquet(arm_a)["reason"].to_numpy()
            if arm_a.exists()
            else load_engine(dataset, seed)["drop_reason"].fillna("linked").to_numpy()
        )
        both = (reason[cw["row_a"]] == "linked") & (reason[cw["row_b"]] == "linked") & dev
        recs.append(
            {
                "dataset": dataset,
                "seed": seed,
                "pairs": int(both.sum()),
                "owned": int((both & own).sum()),
                "owned_any_run": int((both & own_any).sum()),
                "pairs_m": float(shared[both].sum()),
                "owned_m": float(shared[both & own].sum()),
                "missed_under_20m": int((both & ~own & (shared < 20)).sum()),
            }
        )
        # Labelled rows riding on exception links: outside when none of their pairs is owned.
        status: dict[int, bool] = {}
        for ra, rb, o, b in zip(cw["row_a"], cw["row_b"], own, both, strict=True):
            if not b:
                continue
            for x in (int(ra), int(rb)):
                status[x] = status.get(x, False) or bool(o)
        for x, o in status.items():
            if x in match_rows or x in no_rows:
                lab_rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "row": x,
                        "label": "match" if x in match_rows else "no_match",
                        "owned": o,
                    }
                )
    return {
        "dataset": dataset,
        "seeds": recs,
        "labels": lab_rows,
        "pairs": pd.DataFrame(
            {
                "row_a": cw["row_a"],
                "row_b": cw["row_b"],
                "seg_a": sa,
                "seg_b": sb,
                "shared_m": shared,
                "dev": dev,
                "owned": own,
                "owned_any_run": own_any,
            }
        ),
    }


def report_census(results: list[dict], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    S = pd.DataFrame([r for res in results for r in res["seeds"]])
    Lb = pd.DataFrame([r for res in results for r in res["labels"]])
    for res in results:
        res["pairs"].to_parquet(folder / f"{res['dataset']}_pairs.parquet")
    S.to_csv(folder / "census_by_seed.csv", index=False)
    Lb.to_csv(folder / "census_labels.csv", index=False)
    mean = S.groupby("dataset").mean(numeric_only=True).drop(columns="seed")
    mean.loc["all"] = mean.sum()
    mean["share"] = mean["owned"] / mean["pairs"]
    mean["share_m"] = mean["owned_m"] / mean["pairs_m"]
    mean["share_any_run"] = mean["owned_any_run"] / mean["pairs"]
    per_seed = S.groupby("seed")[["pairs", "owned", "pairs_m", "owned_m"]].sum()
    per_seed["share"] = per_seed["owned"] / per_seed["pairs"]
    per_seed["share_m"] = per_seed["owned_m"] / per_seed["pairs_m"]
    pd.set_option("display.width", 250)
    print(mean.round(3).to_string())
    print(per_seed.round(3).to_string())
    mean.to_csv(folder / "census_by_city.csv")
    if len(Lb):
        lab = Lb.groupby(["seed", "label", "owned"]).size().unstack(fill_value=0)
        print(lab.to_string())
        outside = Lb[(Lb["label"] == "match") & ~Lb["owned"]]
        print(
            "labelled matches on exception links outside every run, per seed:",
            outside.groupby("seed").size().reindex(list(SEEDS), fill_value=0).to_dict(),
        )
        print(outside.drop_duplicates(["dataset", "row"]).to_string())
