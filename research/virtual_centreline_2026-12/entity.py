"""Link through virtual centrelines (E6, design section 4), and the arms.

Nothing in ``engine/`` is edited: ``pick_links`` is called on an augmented table, and rule 4
(``links._find_conflicts``) or rule 2 (``links._find_shifted_junctions``) is swapped at run
time where an arm needs it.

**Fit.** A (road, virtual piece) row is a fit when its probability is 0.8 or more and four
score-free gates hold:

- centre: at 80% of 11 points along the road's aligned stretch, the piece is within
  min(max(1.5 m, 0.35 x half-gap), 0.75 x half-gap) of the road;
- length: the overlap is 20 m or more, or the road is 80% covered and the overlap 5 m or more;
- no rival: no other city line lies within max(1.5 m, 0.35 x half-gap) of either side's
  members over half the fitted stretch (the city draws the carriageways itself);
- names: not both named with token sort under 0.5 or different numbers.

**Steps** per city, seed and arm: add the fits to #574's pairs, absorb their members' rows
for that road (mapped span meeting the fitted stretch by 3 m or more: no probability), run
``pick_links`` with the real segments' junctions, restore the members of any fit not chosen
and run once more, then expand each chosen virtual link to the members it stands for (mapped
span inside the fitted stretch 3 m or more, or half the member), flagged ``via_virtual``.

**Arms.** B: rules untouched. C: rule 4's exception only for two segments that face each
other in one accepted run, and only for a road that passes the score-free gates on a piece
of that run (the centre-fit test; run membership alone raised wrong links in the review's
simulation). C0: no exception. R: B with rule 2 off.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

FIT_P = 0.8
CENTRE_SHARE = 0.8
LEN_MIN_M, LEN_COVER, LEN_COVER_MIN_M = 20.0, 0.8, 5.0
ABSORB_M = 3.0
EXPAND_M = 3.0
# Arm B10 (registered before its draw): a member is linked only with at least 10 m of its
# mapped span inside the fitted stretch, unless it is the whole of its run side, where B's
# 3 m or half-the-member rule stays.
EXPAND_B10_M = 10.0
# Arm E2 (registered before its draw; from AUDIT.md sections 3-5, which read the old 360
# cases, so only a fresh draw counts as evidence): no virtual row, absorb or expansion. A fit
# donates its probability to a member's own row when the member's own alignment lies in the
# fitted stretch for at least 20 m or 80% of the member, and the member's own name doesn't
# clash with the road's; then pick_links (rules 0-6) decides. Rule 4's carriageway exception
# also covers two segments facing in one accepted run, for a road that passes the run's gates.
E2_MIN_M = 20.0
E2_MIN_SHARE = 0.8
E2_TAG = "v5"  # sides coloured through continuations


def name_clash(a: str, b: str) -> bool:
    """Both named, and the names disagree (the fit gate's test, applied to one pair)."""
    from crosswalk_engine.names import compute_name_numeric_match
    from rapidfuzz import fuzz

    return bool(a and b) and (
        fuzz.token_sort_ratio(a, b) / 100 < NAME_MIN or compute_name_numeric_match(a, b) == 0.0
    )


def e2_long(overlap_m, member_len_m):
    """A member links through a fit only with 20 m, or 80% of itself, in the fitted stretch."""
    return (np.asarray(overlap_m) >= E2_MIN_M) | (
        np.asarray(overlap_m) >= E2_MIN_SHARE * np.asarray(member_len_m)
    )


def e2_overlap(row_start, row_end, road_len, fit_t0, fit_t1) -> np.ndarray:
    """Metres of a member row's own alignment (road fractions) inside the fitted stretch
    (road metres): no padding, nothing from the other side."""
    a = np.minimum(row_start, row_end) * road_len
    b = np.maximum(row_start, row_end) * road_len
    return np.nan_to_num(np.clip(np.minimum(b, fit_t1) - np.maximum(a, fit_t0), 0.0, None))


RIVAL_SHARE = 0.5
NAME_MIN = 0.5
ARMS = ("B", "C", "C0", "R")  # also "B10" and "D" (armd.py), run on request


def _tol_centre(hg: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(1.5, 0.35 * hg), 0.75 * hg)


def _tol_rival(hg: np.ndarray) -> np.ndarray:
    return np.maximum(1.5, 0.35 * hg)


# --- gates -----------------------------------------------------------------------------------


def gates(dataset: str, tag: str = "v4") -> pd.DataFrame:
    """Score-free gates for every (road, piece) candidate (cached)."""
    path = OUT / "entity" / dataset / f"gates_{tag}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    import segruns
    import virtual
    import vscore
    from chains import _names
    from common import PROFILE_POINTS, profiles
    from crosswalk_engine.names import compute_name_numeric_match
    from rapidfuzz import fuzz

    S = vscore.city_scores(dataset, tag)
    VV = virtual.city_virtual(dataset, tag)
    P, MM = VV["pieces"].set_index("vid"), VV["members"]
    net, roads, segments, road_lines = segruns.load_network(dataset)
    road_row = {k: i for i, k in enumerate(roads["id"])}
    r = S["id"].map(road_row).to_numpy()
    rl = road_lines[r]
    vl = P.loc[S["base_id"], "geometry_m"].to_numpy()
    hg = P.loc[S["base_id"], "half_gap"].to_numpy(float)
    road_len = shapely.length(rl)
    v_len = shapely.length(vl)
    a = np.nan_to_num(S["start"].to_numpy(float), nan=0.0)
    b = np.nan_to_num(S["end"].to_numpy(float), nan=1.0)
    t0, t1 = np.minimum(a, b) * road_len, np.maximum(a, b) * road_len
    a = np.nan_to_num(S["base_start"].to_numpy(float), nan=0.0)
    b = np.nan_to_num(S["base_end"].to_numpy(float), nan=1.0)
    f0, f1 = np.minimum(a, b) * v_len, np.maximum(a, b) * v_len
    overlap = np.minimum(t1 - t0, f1 - f0)
    aligned = np.isfinite(S["start"].to_numpy(float)) | np.isfinite(S["base_start"].to_numpy(float))
    length_ok = (overlap >= LEN_MIN_M) | (
        ((t1 - t0) / np.maximum(road_len, 1e-9) >= LEN_COVER) & (overlap >= LEN_COVER_MIN_M)
    )

    off, beyond = profiles(rl, t0, t1, vl)
    centre_share = ((np.abs(off) <= _tol_centre(hg)[:, None]) & ~beyond).mean(axis=1)
    centre_ok = centre_share >= CENTRE_SHARE
    centre_ratio = np.nanmedian(np.abs(off), axis=1) / hg

    # No rival: points of each side's members beside the fitted stretch, near another road.
    k = PROFILE_POINTS
    side_lines = {}
    for (vid, side), g in MM[MM["side"] >= 0].groupby(["vid", "side"]):
        side_lines[(vid, side)] = shapely.union_all(net.lines[g["seg"].to_numpy()])
    frac = np.linspace(0.0, 1.0, k)
    at = (f0[:, None] + (f1 - f0)[:, None] * frac[None, :]).ravel()
    vpts = shapely.line_interpolate_point(np.repeat(vl, k), at)
    tree = shapely.STRtree(road_lines)
    rival = np.zeros(len(S), dtype=bool)
    for side in (0, 1):
        sl = np.array([side_lines.get((v, side)) for v in S["base_id"]], dtype=object)
        sl_rep = np.repeat(sl, k)
        have = ~shapely.is_missing(sl_rep)
        spt = np.full(len(vpts), None, dtype=object)
        spt[have] = shapely.get_point(shapely.shortest_line(vpts[have], sl_rep[have]), 1)
        tol = np.repeat(_tol_rival(np.nan_to_num(hg, nan=0.0)), k)
        hit = np.zeros(len(vpts), dtype=bool)
        ok = np.flatnonzero(have)
        pi, rj = tree.query(
            spt[ok], predicate="dwithin", distance=float(tol.max()) if len(tol) else 0.0
        )
        pi = ok[pi]
        near = shapely.distance(spt[pi], road_lines[rj]) <= tol[pi]
        other = rj != np.repeat(r, k)[pi]
        hit[pi[near & other]] = True
        share = hit.reshape(-1, k).sum(axis=1) / np.maximum(have.reshape(-1, k).sum(axis=1), 1)
        rival |= share >= RIVAL_SHARE

    rn = _names(roads)[r]
    vn = P.loc[S["base_id"], "name"].to_numpy()
    pairs = set(zip(rn, vn))
    clash = {}
    for x, y in pairs:
        clash[(x, y)] = bool(x and y) and (
            fuzz.token_sort_ratio(x, y) / 100 < NAME_MIN or compute_name_numeric_match(x, y) == 0.0
        )
    names_ok = ~np.array([clash[(x, y)] for x, y in zip(rn, vn)], dtype=bool)
    G = pd.DataFrame(
        {
            "id": S["id"],
            "base_id": S["base_id"],
            "road": r,
            "comp": P.loc[S["base_id"], "comp"].to_numpy(),
            "test_tile": P.loc[S["base_id"], "test_tile"].to_numpy(bool),
            "t0": t0,
            "t1": t1,
            "f0": f0,
            "f1": f1,
            "overlap": overlap,
            "half_gap": hg,
            "centre_share": centre_share,
            "centre_ratio": centre_ratio,
            "aligned": aligned,
            "centre_ok": centre_ok,
            "length_ok": length_ok,
            "rival": rival,
            "names_ok": names_ok,
        }
    )
    G["free_ok"] = (
        G["aligned"]
        & G["centre_ok"]
        & G["length_ok"]
        & ~G["rival"]
        & G["names_ok"]
        & ~G["test_tile"]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    G.to_parquet(path)
    return G


# --- swaps -----------------------------------------------------------------------------------

_CTX: dict = {}


@contextlib.contextmanager
def swapped(arm: str, owned: dict | None = None, centred: set | None = None):
    """Rule 4 (arms C, C0) or rule 2 (arm R) swapped for the duration."""
    from crosswalk_engine import links as L

    orig_decide, orig_conf, orig_shift = L._decide, L._find_conflicts, L._find_shifted_junctions

    def decide(segment_ids, road_ids, *a, **k):
        _CTX["segment_ids"], _CTX["road_ids"] = segment_ids, road_ids
        return orig_decide(segment_ids, road_ids, *a, **k)

    def conflicts(segment, road, same_way, left, road_oneway_known):
        a, b, compete, _ = L._share_a_stretch(road)
        if arm == "C" and len(a):
            sa, sb = _CTX["segment_ids"][a], _CTX["segment_ids"][b]
            ra = _CTX["road_ids"][a]
            carr = np.array(
                [
                    (c := owned.get((x, y))) is not None and (z, c) in centred
                    for x, y, z in zip(sa, sb, ra)
                ],
                dtype=bool,
            )
            _CTX["exc"] = _CTX.get("exc", 0) + int((carr & compete).sum())
            compete = compete & ~carr
        return np.stack([a[compete], b[compete]], axis=1)

    def conflicts_e2(segment, road, same_way, left, road_oneway_known):
        pairs = orig_conf(segment, road, same_way, left, road_oneway_known)
        if not len(pairs):
            return pairs
        a, b = pairs[:, 0], pairs[:, 1]
        sa, sb = _CTX["segment_ids"][a], _CTX["segment_ids"][b]
        ra = _CTX["road_ids"][a]
        carr = np.array(
            [
                (c := owned.get((x, y))) is not None and (z, c) in centred
                for x, y, z in zip(sa, sb, ra)
            ],
            dtype=bool,
        )
        _CTX["exc"] = _CTX.get("exc", 0) + int(carr.sum())
        return pairs[~carr]

    def no_shift(segment, road, same_way, *a, **k):
        return np.zeros(len(same_way), dtype=bool)

    try:
        if arm in ("C", "C0"):
            L._decide, L._find_conflicts = decide, conflicts
        if arm == "E2":
            L._decide, L._find_conflicts = decide, conflicts_e2
        if arm == "R":
            L._find_shifted_junctions = no_shift
        yield
    finally:
        L._decide, L._find_conflicts, L._find_shifted_junctions = orig_decide, orig_conf, orig_shift


# --- one city --------------------------------------------------------------------------------


def _owned(dataset: str, tag: str) -> dict:
    """(segment id, segment id) -> run, for pairs facing in an accepted run off test tiles."""
    import segruns

    f = segruns.city_runs(dataset, tag=tag)
    R = f["runs"]
    ok = R["accepted"] & ~R["test_tile"]
    o = segruns.owned_pairs(R, f["members"], f["tapers"], f["length"], ok)
    from common import load_networks

    ids = load_networks(dataset)[1]["id"].to_numpy()
    return {(ids[a], ids[b]): int(c) for a, b, c in zip(o["a"], o["b"], o["comp"])}


def run_city(
    dataset: str, tag: str = "v4", arms: tuple = ARMS, seeds=None, probs: dict | None = None
) -> list[dict]:
    """Each arm against arm A per seed. ``probs``: seed -> (real pairs, virtual rows) to score
    with instead of #574's models (arm D's twin)."""
    import segruns
    import virtual
    import vscore
    from common import FLOOR, SEEDS, load_engine, load_networks
    from crosswalk_engine.links import pick_links
    from linking import city_context, engine_inputs, measure
    from vc import real_segment_junctions

    from crosswalk.evaluation.engine_stitch import _directions

    seeds = seeds or SEEDS
    folder = OUT / "entity" / dataset
    folder.mkdir(parents=True, exist_ok=True)
    inputs = engine_inputs(dataset)
    ctx = city_context(dataset)
    junctions = real_segment_junctions(dataset)
    roads_g, segs_g = load_networks(dataset)
    S = vscore.city_scores(dataset, tag)
    G = gates(dataset, tag)
    VV = virtual.city_virtual(dataset, tag)
    P, MM = VV["pieces"].set_index("vid"), VV["members"]
    seg_ids = segs_g["id"].to_numpy()
    MM = MM.assign(seg_id=seg_ids[MM["seg"].to_numpy()])
    owned = _owned(dataset, tag)
    sd = segruns.city_runs(dataset, tag=tag)["sides"]
    side_members = {
        (int(c), int(sd_side)): set(g["seg"].astype(int))
        for (c, sd_side), g in sd[sd["side"] >= 0].groupby(["comp", "side"])
    }
    centred = set(zip(G.loc[G["free_ok"], "id"], G.loc[G["free_ok"], "comp"]))

    table0 = inputs["table"]
    n_real = len(table0)
    row_of = {k: i for i, k in enumerate(zip(table0["id"], table0["base_id"]))}
    v_net = pd.DataFrame(
        {
            "id": P.index.to_numpy(),
            "geometry": shapely.to_wkb(P["geometry"].to_numpy()),
            "class": P["class"].to_numpy(),
        }
    )
    segments_net = pd.concat([inputs["networks"][1], v_net], ignore_index=True)
    v_oneway = _directions(roads_g, S["id"], S["start"], S["end"])
    vrows = pd.DataFrame(
        {
            "id": S["id"],
            "base_id": S["base_id"],
            "geometry": S["geometry"],
            "base_geometry": S["base_geometry"],
            "start": S["start"],
            "end": S["end"],
            "base_start": S["base_start"],
            "base_end": S["base_end"],
            "oneway": v_oneway if v_oneway is not None else None,
            "base_oneway": None,
        }
    )
    vconf = pd.array(
        np.where(np.isnan(S["physical_conflict"]), None, S["physical_conflict"] == 1),
        dtype="boolean",
    )
    # members of each piece, with their mapped spans
    mm_by_v = {v: g for v, g in MM.groupby("vid")}
    from common import test_tile_roads

    dev_road = ~test_tile_roads(dataset, roads_g)
    dev_row = (
        pd.Series(table0["id"]).map(dict(zip(roads_g["id"], dev_road))).fillna(False).to_numpy(bool)
    )

    results = []
    for seed in seeds:
        base = pd.read_parquet(OUT / "arm_a" / dataset / f"base_{seed}.parquet")[
            "reason"
        ].to_numpy()
        mA = measure(base, ctx)
        wA = set(mA.pop("wrong_rows"))
        # #574's cached run (before current main's tie order): only to see whether the tie
        # rows touch any arm's changes; every comparison is against ``base``
        cached = load_engine(dataset, seed)["drop_reason"].fillna("linked").to_numpy()
        m574 = measure(cached, ctx)
        m574.pop("wrong_rows")
        tie = base != cached
        p_real = load_engine(dataset, seed)["probability"].to_numpy()
        pv = S[f"p_{seed}"].to_numpy()
        if probs is not None:
            p_real, pv = probs[seed]
            assert len(p_real) == n_real and len(pv) == len(S)
        fit = G["free_ok"].to_numpy() & (pv >= FIT_P)
        gate_counts = {
            "v_rows": len(G),
            "v_p08": int((pv >= FIT_P).sum()),
            "fail_centre": int(((pv >= FIT_P) & ~G["centre_ok"]).sum()),
            "fail_length": int(((pv >= FIT_P) & ~G["length_ok"]).sum()),
            "fail_rival": int(((pv >= FIT_P) & G["rival"]).sum()),
            "fail_names": int(((pv >= FIT_P) & ~G["names_ok"]).sum()),
            "fits": int(fit.sum()),
        }
        for arm in arms:
            fits = np.flatnonzero(fit)

            def absorbed_rows(fit_rows):
                rows, by_fit = set(), {}
                for i in fit_rows:
                    g = mm_by_v.get(S["base_id"].iat[i])
                    if g is None:
                        continue
                    f0, f1 = G["f0"].iat[i], G["f1"].iat[i]
                    meet = np.minimum(g["v1"], f1) - np.maximum(g["v0"], f0)
                    hit = []
                    for sid in g["seg_id"][meet.to_numpy() >= ABSORB_M]:
                        j = row_of.get((S["id"].iat[i], sid))
                        if j is not None:
                            hit.append(j)
                    by_fit[i] = hit
                    rows |= set(hit)
                return rows, by_fit

            def pick(fit_rows, p_real=p_real, pv=pv, arm=arm):
                rows, _ = absorbed_rows(fit_rows)
                p = p_real.copy()
                if rows:
                    p[list(rows)] = np.nan
                t = table0.copy()
                t["probability"] = p
                t["physical_conflict"] = inputs["conflict"]
                vt = vrows.iloc[fit_rows].copy()
                vt["probability"] = pv[fit_rows]
                vt["physical_conflict"] = vconf[fit_rows]
                t = pd.concat([t, vt], ignore_index=True)
                with swapped(arm, owned, centred):
                    every = pick_links(
                        t,
                        FLOOR,
                        roads=inputs["networks"][0],
                        segments=segments_net,
                        keep_dropped=True,
                        segment_junctions=junctions,
                    )
                return every["drop_reason"].fillna("linked").to_numpy(), rows

            _CTX["exc"] = 0
            reason, _ = pick(fits)
            v_reason = reason[n_real:]
            unchosen = fits[v_reason != "linked"]
            second = len(unchosen) > 0
            if second:
                fits2 = fits[v_reason == "linked"]
                reason, _ = pick(fits2)
            else:
                fits2 = fits
            v_reason2 = reason[n_real:]
            chosen = fits2[v_reason2 == "linked"]
            real = reason[:n_real].copy()
            via = np.zeros(n_real, dtype=bool)
            no_row = 0
            claimed: dict = {}
            span_sum: dict = {}
            whole: set = set()  # (road, member) where the member is the whole run side
            for i in chosen:
                g = mm_by_v.get(S["base_id"].iat[i])
                if g is None:
                    continue
                f0, f1 = G["f0"].iat[i], G["f1"].iat[i]
                inside = (np.minimum(g["v1"], f1) - np.maximum(g["v0"], f0)).clip(lower=0)
                comp = int(P.loc[S["base_id"].iat[i], "comp"])
                for sid, m, ln, seg, side in zip(
                    g["seg_id"], inside, g["seg_len"], g["seg"], g["side"], strict=True
                ):
                    key = (S["id"].iat[i], sid)
                    span_sum[key] = span_sum.get(key, 0.0) + m
                    span_sum[(key, "len")] = ln
                    if side >= 0 and side_members.get((comp, int(side))) == {int(seg)}:
                        whole.add(key)
            for key, m in list(span_sum.items()):
                if isinstance(key[1], str) and key[1] == "len":
                    continue
                short_ok = m >= EXPAND_M or m >= 0.5 * span_sum[(key, "len")]
                if arm == "B10":
                    ok = m >= EXPAND_B10_M or (key in whole and short_ok)
                else:
                    ok = short_ok
                if ok:
                    j = row_of.get(key)
                    if j is None:
                        no_row += 1
                        continue
                    via[j] = True
                    real[j] = "linked"
                    claimed.setdefault(key[1], set()).add(key[0])
            m = measure(real, ctx)
            w = set(m.pop("wrong_rows"))
            touched = real != base
            lab = ctx["labels"]
            mrow = lab["row"][lab["label"] == "match"].to_numpy()
            linked, linked_a = real == "linked", base == "linked"
            added = np.flatnonzero(linked & ~linked_a & dev_row)
            lost = np.flatnonzero(~linked & linked_a & dev_row)
            v_drop = pd.Series(v_reason).value_counts().to_dict()
            results.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "arm": arm,
                    **m,
                    "links_dev": int((linked & dev_row).sum()),
                    "links_dev_a": int((linked_a & dev_row).sum()),
                    "added": len(added),
                    "lost": len(lost),
                    "via_virtual": int(via.sum()),
                    "via_virtual_new": int((via & ~linked_a).sum()),
                    "no_row": no_row,
                    "second_pass": len(unchosen),
                    "chosen_v": len(chosen),
                    "v_drop": {str(k): int(v) for k, v in v_drop.items()},
                    "claimed_twice": sum(len(v) > 1 for v in claimed.values()),
                    "exceptions": _CTX.get("exc", 0),
                    "new_wrong": sorted(int(x) for x in w - wA),
                    "gone_wrong": sorted(int(x) for x in wA - w),
                    "match_lost": [int(x) for x in mrow[linked_a[mrow] & ~linked[mrow]]],
                    "match_gained": [int(x) for x in mrow[~linked_a[mrow] & linked[mrow]]],
                    **gate_counts,
                    "a_no": mA["no"],
                    "a_match": mA["match"],
                    "a_competing": mA["competing"],
                    "c574_no": m574["no"],
                    "c574_match": m574["match"],
                    "c574_competing": m574["competing"],
                    "tie_rows": int(tie.sum()),
                    "tie_touched": int((tie & touched).sum()),
                }
            )
            pd.DataFrame({"reason": real, "via": via}).to_parquet(
                folder / f"{arm}_{tag}_{seed}.parquet"
            )
    return results


# --- arm E2 ----------------------------------------------------------------------------------


def run_e2(
    dataset: str, seeds=None, tag: str = E2_TAG, extend: bool = True, donate: bool = True
) -> list[dict]:
    """Arm E2 against arm A per seed (see ``E2_MIN_M``): fits donate their probability to
    their members' own rows, and ``pick_links`` decides on the real rows alone.
    ``extend``/``donate`` off are diagnostics only (rule 4's extension, the donations); their
    rows go to ``E2_{tag}_{seed}_ext{0|1}_don{0|1}.parquet``."""
    import segruns
    import virtual
    import vscore
    from chains import _names
    from common import FLOOR, SEEDS, load_networks, test_tile_roads
    from crosswalk_engine.links import pick_links
    from linking import city_context, engine_inputs, measure

    seeds = seeds or SEEDS
    folder = OUT / "entity" / dataset
    folder.mkdir(parents=True, exist_ok=True)
    inputs = engine_inputs(dataset)
    ctx = city_context(dataset)
    roads_g, segs_g = load_networks(dataset)
    S = vscore.city_scores(dataset, tag)
    G = gates(dataset, tag)
    MM = virtual.city_virtual(dataset, tag)["members"]
    seg_ids = segs_g["id"].to_numpy()
    MM = MM.assign(seg_id=seg_ids[MM["seg"].to_numpy()])
    mm_by_v = {v: g for v, g in MM.groupby("vid")}
    owned = _owned(dataset, tag)
    centred = set(zip(G.loc[G["free_ok"], "id"], G.loc[G["free_ok"], "comp"]))
    table0 = inputs["table"]
    n_real = len(table0)
    row_of = {k: i for i, k in enumerate(zip(table0["id"], table0["base_id"]))}
    _, roads_s, segs_s, road_lines = segruns.load_network(dataset)
    road_len = shapely.length(road_lines)
    rname, sname = _names(roads_s), _names(segs_s)
    dev_road = ~test_tile_roads(dataset, roads_g)
    dev_row = (
        pd.Series(table0["id"]).map(dict(zip(roads_g["id"], dev_road))).fillna(False).to_numpy(bool)
    )
    # Identical footprints: leave out roads with a candidate on a member of a run next to a
    # test tile (such runs are never used), for every arm's added and lost counts.
    f = segruns.city_runs(dataset, tag=tag)
    R, SD = f["runs"], f["sides"]
    shut = R.index[R["accepted"] & R["test_tile"]]
    shut_segs = set(seg_ids[SD.loc[SD["comp"].isin(shut), "seg"].to_numpy()])
    shut_roads = set(table0.loc[table0["base_id"].isin(shut_segs), "id"])
    fp_row = dev_row & ~table0["id"].isin(shut_roads).to_numpy()

    # Each gated fit's donations (seed-free): member rows with a long own overlap and no clash.
    starts, ends = table0["start"].to_numpy(float), table0["end"].to_numpy(float)
    give: dict[int, list[int]] = {}
    refused = {"short": 0, "name": 0, "no_row": 0}
    for i in np.flatnonzero(G["free_ok"].to_numpy()):
        g = mm_by_v.get(S["base_id"].iat[i])
        if g is None:
            continue
        r = int(G["road"].iat[i])
        rows = []
        for sid, m, ln in zip(g["seg_id"], g["seg"], g["seg_len"], strict=True):
            j = row_of.get((S["id"].iat[i], sid))
            if j is None:
                refused["no_row"] += 1
                continue
            ov = float(e2_overlap(starts[j], ends[j], road_len[r], G["t0"].iat[i], G["t1"].iat[i]))
            if not e2_long(ov, ln):
                refused["short"] += 1
                continue
            if name_clash(rname[r], sname[int(m)]):
                refused["name"] += 1
                continue
            rows.append(j)
        give[int(i)] = rows

    results = []
    for seed in seeds:
        base = pd.read_parquet(OUT / "arm_a" / dataset / f"base_{seed}.parquet")[
            "reason"
        ].to_numpy()
        mA = measure(base, ctx)
        wA = set(mA.pop("wrong_rows"))
        p_real = load_engine_probability(dataset, seed)
        pv = S[f"p_{seed}"].to_numpy()
        fit = np.flatnonzero(G["free_ok"].to_numpy() & (pv >= FIT_P))
        p = p_real.copy()
        donated = np.zeros(n_real, dtype=bool)
        for i in fit if donate else ():
            for j in give.get(int(i), ()):
                p[j] = max(np.nan_to_num(p[j], nan=0.0), pv[i])
                donated[j] = True
        t = table0.copy()
        t["probability"] = p
        t["physical_conflict"] = inputs["conflict"]
        _CTX["exc"] = 0
        with swapped("E2" if extend else "A", owned, centred):
            every = pick_links(
                t,
                FLOOR,
                roads=inputs["networks"][0],
                segments=inputs["networks"][1],
                keep_dropped=True,
            )
        real = every["drop_reason"].fillna("linked").to_numpy()
        # Labels on the shared footprint: rows outside it keep arm A's answer.
        m = measure(np.where(fp_row, real, base), ctx)
        w = set(m.pop("wrong_rows"))
        raw = measure(real, ctx)
        raw.pop("wrong_rows")
        lab = ctx["labels"]
        mrow = lab["row"][lab["label"] == "match"].to_numpy()
        linked, linked_a = real == "linked", base == "linked"
        linked_fp = np.where(fp_row, linked, linked_a)
        via = donated & linked & ~(np.nan_to_num(p_real, nan=0.0) >= FLOOR)
        results.append(
            {
                "dataset": dataset,
                "seed": seed,
                "arm": "E2" if extend and donate else f"E2_ext{extend:d}_don{donate:d}",
                **m,
                "links_dev": int((linked & dev_row).sum()),
                "links_dev_a": int((linked_a & dev_row).sum()),
                "added": int((linked & ~linked_a & fp_row).sum()),
                "lost": int((~linked & linked_a & fp_row).sum()),
                "added_all_dev": int((linked & ~linked_a & dev_row).sum()),
                "lost_all_dev": int((~linked & linked_a & dev_row).sum()),
                "fp_rows": int(fp_row.sum()),
                "dev_rows": int(dev_row.sum()),
                "fits": len(fit),
                "donated": int(donated.sum()),
                "via_donation": int(via.sum()),
                "exceptions": _CTX.get("exc", 0),
                **{f"refused_{k}": v for k, v in refused.items()},
                "new_wrong": sorted(int(x) for x in w - wA),
                "gone_wrong": sorted(int(x) for x in wA - w),
                "match_lost": [int(x) for x in mrow[linked_a[mrow] & ~linked_fp[mrow]]],
                "match_gained": [int(x) for x in mrow[~linked_a[mrow] & linked_fp[mrow]]],
                **{f"raw_{k}": raw[k] for k in ("no", "match", "competing")},
                "a_no": mA["no"],
                "a_match": mA["match"],
                "a_competing": mA["competing"],
            }
        )
        name = f"E2_{tag}_{seed}" + ("" if extend and donate else f"_ext{extend:d}_don{donate:d}")
        pd.DataFrame({"reason": real, "via": via, "donated": donated, "fp": fp_row}).to_parquet(
            folder / f"{name}.parquet"
        )
    return results


def load_engine_probability(dataset: str, seed: int) -> np.ndarray:
    from common import load_engine

    return load_engine(dataset, seed)["probability"].to_numpy()


# --- census for arm C0 -----------------------------------------------------------------------


def census_c0(dataset: str, seed: int = 42) -> pd.DataFrame:
    """Links rule 4's carriageway exception makes in arm A: linked in arm A, not when the
    exception is removed (arm A's probabilities, development roads). Each is put in one of:
    (a) a city single line against two Overture carriageways; (c) both networks draw two lines
    (another city line, roughly parallel, is nearer the segment than this one); (d) other (no
    opposite one-way partner on the same city line). (b), city carriageways against one Overture
    line, can't occur: rule 4 compares only candidates on one city line."""
    import segruns
    from common import FLOOR, load_engine, load_networks, test_tile_roads
    from crosswalk_engine.links import pick_links
    from linking import engine_inputs

    inputs = engine_inputs(dataset)
    t = inputs["table"]
    roads_g, _ = load_networks(dataset)
    dev = ~test_tile_roads(dataset, roads_g)
    dev_row = t["id"].map(dict(zip(roads_g["id"], dev))).fillna(False).to_numpy(bool)
    base = pd.read_parquet(OUT / "arm_a" / dataset / f"base_{seed}.parquet")["reason"].to_numpy()
    tt = t.copy()
    tt["probability"] = load_engine(dataset, seed)["probability"].to_numpy()
    tt["physical_conflict"] = inputs["conflict"]
    with swapped("C0", {}, set()):
        every = pick_links(
            tt,
            FLOOR,
            roads=inputs["networks"][0],
            segments=inputs["networks"][1],
            keep_dropped=True,
        )
    c0 = every["drop_reason"].fillna("linked").to_numpy()
    A = base == "linked"
    made = np.flatnonzero(A & (c0 != "linked") & dev_row)
    gained = int(((c0 == "linked") & ~A & dev_row).sum())
    net, roads, segs, road_lines = segruns.load_network(dataset)
    rrow = {k: i for i, k in enumerate(roads["id"])}
    srow = {k: i for i, k in enumerate(segs["id"])}
    tree = shapely.STRtree(road_lines)
    linked_by_road: dict = {}
    for j in np.flatnonzero(A):
        linked_by_road.setdefault(t["id"].iat[j], []).append(j)
    out = []
    for j in made:
        rid, sid = t["id"].iat[j], t["base_id"].iat[j]
        r, s = rrow[rid], srow[sid]
        sl, rl = net.lines[s], road_lines[r]
        # an opposite one-way partner linked to the same city line
        partner = [
            k
            for k in linked_by_road.get(rid, ())
            if k != j
            and net.travel[srow[t["base_id"].iat[k]]] != 0
            and net.travel[s] != 0
            and shapely.distance(net.lines[srow[t["base_id"].iat[k]]], sl) > 2.0
        ]
        mid = shapely.line_interpolate_point(sl, 0.5, normalized=True)
        d_r = float(shapely.distance(mid, rl))
        near = tree.query(mid, predicate="dwithin", distance=d_r)
        hx = shapely.get_coordinates(sl)[[0, -1]]
        hs = (hx[1] - hx[0]) / max(np.hypot(*(hx[1] - hx[0])), 1e-9)
        two = False
        for q in near:
            if q == r:
                continue
            ql = road_lines[q]
            at = shapely.line_locate_point(ql, mid)
            p0 = shapely.line_interpolate_point(ql, max(at - 5, 0))
            p1 = shapely.line_interpolate_point(ql, min(at + 5, ql.length))
            v = shapely.get_coordinates(p1)[0] - shapely.get_coordinates(p0)[0]
            v = v / max(np.hypot(*v), 1e-9)
            if abs(float(v @ hs)) >= np.cos(np.radians(30)) and shapely.distance(mid, ql) < d_r:
                two = True
                break
        kind = "d_other" if not partner else ("c_both_two" if two else "a_single_vs_two")
        out.append({"dataset": dataset, "row": int(j), "kind": kind, "offset_m": round(d_r, 1)})
    D = pd.DataFrame(out, columns=["dataset", "row", "kind", "offset_m"])
    D.attrs["gained"] = gained
    return D
