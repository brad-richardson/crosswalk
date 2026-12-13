"""Checks added after review: E0 on every one-way candidate, E0's below-floor score bands, E5
controls (fixed class weight, matched recall, random drops), the looser MI-2 check, and the
labelled no-matches E2 never saw.

    python research/split_carriageways_2026-12/split_cw.py e0_all
    python research/split_carriageways_2026-12/split_cw.py e0_bands
    python research/split_carriageways_2026-12/split_cw.py e5_controls --workers 4
    python research/split_carriageways_2026-12/split_cw.py e5_loose --data-dir DATA
    python research/split_carriageways_2026-12/split_cw.py e2_exposure
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import shapely
from common import (
    OUT,
    SEEDS,
    cities,
    heading_at,
    lateral,
    load_engine,
    load_networks,
    load_pairs,
    log,
    project,
    reeval,
    segment_oneway,
    top_probability,
)

REVIEW = OUT / "review"
CONTROL_DRAWS = (1, 2, 3)  # random draws per control
MID_M = (2.0, 10.0)


# --- E0 on every one-way candidate -------------------------------------------------------------


def _one_linked_metres(rr, lo, hi, status, label, length, priority):
    """Road metres where the best pair status is one-linked, by the label of the first pair
    (in ``priority`` order) that covers each metre."""
    out: dict[str, int] = {}
    order = np.argsort(priority, kind="stable")
    frame = pd.DataFrame(
        {"r": rr[order], "lo": lo[order], "hi": hi[order], "s": status[order], "lab": label[order]}
    )
    for r, g in frame.groupby("r"):
        n = int(np.ceil(length[r])) + 2
        best = np.zeros(n, np.int8)
        lab = np.full(n, "", object)
        for a, b, s, x in zip(g["lo"], g["hi"], g["s"], g["lab"], strict=True):
            a, b = int(np.floor(a)), int(np.ceil(b))
            if b <= a:
                continue
            if s == 2:
                free = lab[a:b] == ""
                lab[a:b][free] = x
            best[a:b] = np.maximum(best[a:b], s)
        for k, v in pd.Series(lab[best == 2]).value_counts().items():
            out[k] = out.get(k, 0) + int(v)
    return out


def e0_all_city(dataset: str, seed: int) -> dict:
    """Rule 4's carriageway pairs on every one-way candidate (#574 tested only those some seed
    scores >= 0.1), development-tile roads, one seed."""
    pr = reeval()
    roads, segments = load_networks(dataset)
    pairs = load_pairs(dataset)
    top = top_probability(dataset)
    ow = pairs["base_oneway"].to_numpy(dtype=object, na_value=None)
    rows = np.flatnonzero((ow == "forward") | (ow == "backward"))
    cw = pr.carriageway_pairs(pairs, roads, segments, rows)
    cw = cw[cw["kind"] == "centreline"]
    linked = load_engine(dataset, seed)["drop_reason"].isna().to_numpy()
    test = np.load(OUT / "prep" / f"{dataset}_road_test.npy")
    road_pos = {r: i for i, r in enumerate(roads["id"])}
    road_of = np.array([road_pos[i] for i in pairs["id"].to_numpy()])
    a, b = cw["row_a"].to_numpy(), cw["row_b"].to_numpy()
    keep = ~test[road_of[a]]
    a, b = a[keep], b[keep]
    rr = road_of[a]
    rl, _ = project(roads, segments)
    length = shapely.length(rl)
    st = pairs[["start", "end"]].to_numpy(float)
    bs = pairs[["base_start", "base_end"]].to_numpy(float)
    lo = np.maximum(st[a].min(1), st[b].min(1)) * length[rr]
    hi = np.minimum(st[a].max(1), st[b].max(1)) * length[rr]
    one = linked[a] ^ linked[b]
    both = linked[a] & linked[b]
    loser = np.where(linked[a], b, a)
    # Covered: the unlinked sibling is linked to another city line over at least half of it.
    bid = pairs["base_id"].to_numpy()
    by_segment: dict = {}
    for r in np.flatnonzero(linked):
        by_segment.setdefault(bid[r], []).append(r)
    covered = np.zeros(len(a), bool)
    for i in np.flatnonzero(one):
        x = loser[i]
        s0, s1 = bs[x].min(), bs[x].max()
        for r in by_segment.get(bid[x], ()):
            if road_of[r] != road_of[x] and min(bs[r].max(), s1) - max(bs[r].min(), s0) >= 0.5 * (
                s1 - s0
            ):
                covered[i] = True
                break
    old = (top[a] >= 0.1) & (top[b] >= 0.1)
    status = np.where(both, 3, np.where(one, 2, 1)).astype(np.int8)
    label = np.where(covered, "covered", "not_covered").astype(object)
    priority = np.where(one, np.where(covered, 1, 0), 9)
    res = {"dataset": dataset, "pairs_all": int(len(a)), "pairs_ge_0_1": int(old.sum())}
    for name, m in (("ge_0_1", old), ("all", np.ones(len(a), bool))):
        got = _one_linked_metres(rr[m], lo[m], hi[m], status[m], label[m], length, priority[m])
        for k in ("not_covered", "covered"):
            res[f"{name}_{k}_km"] = got.get(k, 0) / 1000
    return res


def cmd_e0_all(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor

    seed = 42
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        res = list(pool.map(e0_all_city, args.cities, [seed] * len(args.cities)))
    T = pd.DataFrame(res).set_index("dataset")
    T.loc["all"] = T.sum()
    for name in ("ge_0_1", "all"):
        T[f"{name}_one_linked_km"] = T[f"{name}_not_covered_km"] + T[f"{name}_covered_km"]
    T["extra_not_covered_km"] = T["all_not_covered_km"] - T["ge_0_1_not_covered_km"]
    T["extra_covered_km"] = T["all_covered_km"] - T["ge_0_1_covered_km"]
    REVIEW.mkdir(parents=True, exist_ok=True)
    T.to_csv(REVIEW / f"e0_all_seed{seed}.csv")
    pd.set_option("display.width", 250)
    print(T.round(1).to_string())


# --- E0's below-floor metres by the sibling's score ----------------------------------------------


def cmd_e0_bands(args: argparse.Namespace) -> None:
    """One-linked metres (E0's own pairs) by why the sibling isn't linked, the below-floor ones
    split by the sibling's score in that seed."""
    from steps import covered_elsewhere, load_prep, raster_metres

    rows = []
    for seed in SEEDS:
        tot: dict[str, float] = {}
        for d in args.cities:
            c = load_prep(d)
            sp = pd.read_parquet(OUT / "e0" / f"{d}_siblings.parquet")
            a, b = sp["a"].to_numpy(), sp["b"].to_numpy()
            p = np.nan_to_num(c[f"p{seed}"].to_numpy())
            r = c[f"r{seed}"].to_numpy()
            la, lb = r[a] == "linked", r[b] == "linked"
            n = la.astype(int) + lb.astype(int)
            loser = np.where(la & ~lb, b, a)
            cov = covered_elsewhere(c, r, loser)
            reason = np.where(n == 1, r[loser], "")
            reason = np.where((n == 1) & cov, "covered_elsewhere", reason)
            pl = p[loser]
            band = np.where(
                pl >= 0.5,
                ">=0.5",
                np.where(pl >= 0.3, "0.3-0.5", np.where(pl >= 0.1, "0.1-0.3", "<0.1")),
            )
            lab = np.where(reason == "below_floor", np.char.add("below_floor ", band), reason)
            lens = dict(zip(c["road_row"], c["road_len"], strict=False))
            m = raster_metres(sp, n, lab, lens, {})
            for k, v in m["one_reason_m"].items():
                tot[k] = tot.get(k, 0) + v / 1000
        rows.append({"seed": seed, **tot})
    T = pd.DataFrame(rows).set_index("seed").fillna(0)
    T.loc["mean"] = T.mean()
    REVIEW.mkdir(parents=True, exist_ok=True)
    T.to_csv(REVIEW / "e0_below_floor_bands.csv")
    print(T.round(1).to_string())


# --- E5 controls --------------------------------------------------------------------------------


def _fit(X, y, fold, base_train, cols, params, seed, extra, test_regions, fixed):
    """``harness._fit_fold`` (the recipe), or with the class weight and OSM weights held at
    the full training set's values (``fixed``)."""
    import xgboost as xgb

    from crosswalk.evaluation.harness import _xgb_params
    from crosswalk.labeling.osm_physical import osm_weights

    tr = fold.train_idx
    keep = ~np.isin(extra.region, list(test_regions))
    n_ref = len(base_train) if fixed else len(tr)
    w = np.concatenate([np.ones(len(tr), np.float32), osm_weights(extra.group[keep], n_ref)])
    Xt = np.concatenate([X[np.ix_(tr, cols)], extra.X[np.ix_(keep, cols)]])
    yt = np.concatenate([y[tr], extra.y[keep]])
    p = _xgb_params(params, seed, yt)
    if fixed:
        yb = np.concatenate([y[base_train], extra.y[keep]])
        wb = np.concatenate(
            [np.ones(len(base_train), np.float32), osm_weights(extra.group[keep], len(base_train))]
        )
        p["scale_pos_weight"] = float(wb[yb == 0].sum() / wb[yb == 1].sum())
    else:
        p["scale_pos_weight"] = float(w[yt == 0].sum() / w[yt == 1].sum())
    m = xgb.XGBClassifier(**p)
    m.fit(Xt, yt, verbose=False, sample_weight=w)
    return (
        fold.test_idx,
        m.predict_proba(X[np.ix_(fold.test_idx, cols)])[:, 1],
        p["scale_pos_weight"],
    )


def control_drops(tags: pd.DataFrame, y: np.ndarray) -> dict[str, tuple[np.ndarray, bool]]:
    """Training rows each variant leaves out, and whether its class weight is held fixed."""
    match = y == 1
    tag = tags["tag"].to_numpy(bool)
    mid = ((tags["offset_m"] >= MID_M[0]) & (tags["offset_m"] <= MID_M[1])).to_numpy()
    ow = tags["oneway"].to_numpy(bool)
    two_way_mid = np.flatnonzero(mid & ~ow & match)
    drops = {
        "base_recipe": (np.zeros(len(y), bool), False),
        "twin_recipe": (tag & match, False),
        "twin_fixed": (tag & match, True),
        "oneway_untagged": (mid & ow & match & ~tag, False),
        "oneway_all": (mid & ow & match, False),
        "oneway_all_fixed": (mid & ow & match, True),
    }
    for n in (109, 164, 273):
        for draw in CONTROL_DRAWS:
            pick = np.zeros(len(y), bool)
            pick[np.random.default_rng(draw).choice(two_way_mid, n, replace=False)] = True
            drops[f"two_way_{n}_d{draw}"] = (pick, False)
    return drops


def cmd_e5_controls(args: argparse.Namespace) -> None:
    from e5 import E5, eval_frame
    from joblib import Parallel, delayed

    from crosswalk.config import ENGINE_MODEL_FEATURES, SPARK_PORTABLE_XGB_PARAMS
    from crosswalk.evaluation.folds import make_folds

    frame, extra = eval_frame()
    tags = pd.read_parquet(E5 / "tags.parquet")
    assert (
        tags["gers_id"].astype(str).to_numpy() == frame.meta["gers_id"].astype(str).to_numpy()
    ).all()
    cols = frame.columns(list(ENGINE_MODEL_FEATURES))
    folds = make_folds(frame, "loro")
    params = dict(SPARK_PORTABLE_XGB_PARAMS)
    region = frame.meta["region"].to_numpy().astype(str)
    REVIEW.mkdir(parents=True, exist_ok=True)
    path = REVIEW / "e5_controls_oof.parquet"
    table = pd.read_parquet(path) if path.exists() else pd.DataFrame(index=range(len(frame.y)))
    weights = json.loads((REVIEW / "e5_controls_spw.json").read_text()) if path.exists() else {}
    for name, (drop, fixed) in control_drops(tags, frame.y).items():
        if f"{name}_{SEEDS[-1]}" in table:
            continue
        jobs = [(f, s) for s in SEEDS for f in folds]
        res = Parallel(n_jobs=args.workers)(
            delayed(_fit)(
                frame.X,
                frame.y,
                replace(f, train_idx=f.train_idx[~drop[f.train_idx]]),
                f.train_idx,
                cols,
                params,
                s,
                extra,
                frozenset(region[f.test_idx]),
                fixed,
            )
            for f, s in jobs
        )
        for s in SEEDS:
            table[f"{name}_{s}"] = np.nan
        for (_f, s), (ti, p, _w) in zip(jobs, res, strict=True):
            table.loc[ti, f"{name}_{s}"] = p
        weights[name] = float(np.mean([w for _, _, w in res]))
        log(f"{name}: {int(drop.sum())} rows out, scale_pos_weight {weights[name]:.3f}")
        table.to_parquet(path)
        (REVIEW / "e5_controls_spw.json").write_text(json.dumps(weights, indent=1))
    report_controls(table, tags, frame.y, weights)


def _matched(base, var, y, eval_match, no):
    """Wrong matches when the variant's threshold is moved so it misses as many of
    ``eval_match`` as the base does at 0.5 (the threshold is the lowest score of a match it
    keeps; the base under the same rule is the reference, not its count at 0.5)."""
    out = []
    for b, c in zip(base, var, strict=True):
        m0 = int(((b < 0.5) & y & eval_match).sum())
        sc = np.sort(c[y & eval_match])
        th = sc[m0] if m0 < len(sc) else 1.0
        out.append(int(((c >= th) & no).sum()))
    return out


def report_controls(table, tags, y01, weights) -> None:
    from e5 import E5

    oof = pd.read_parquet(E5 / "oof.parquet")
    y = y01 == 1
    tag = tags["tag"].to_numpy(bool)
    mid = ((tags["offset_m"] >= MID_M[0]) & (tags["offset_m"] <= MID_M[1])).to_numpy()
    no = ~y & ~tag  # like-for-like no-matches, the same rows for every variant
    base = [oof[f"base_{s}"].to_numpy() for s in SEEDS]
    assert np.allclose(table[f"base_recipe_{SEEDS[0]}"], base[0]), "base doesn't reproduce E5"
    import re

    groups: dict[str, list[str]] = {}
    for col in table.columns:
        name = col.rsplit("_", 1)[0]
        members = groups.setdefault(re.sub(r"_d\d+$", "", name), [])
        if name not in members:
            members.append(name)
    drops = control_drops(tags, y01)
    recs = []
    for group, names in groups.items():
        w05, missed, m_like, m_out = [], [], [], []
        for name in names:
            var = [table[f"{name}_{s}"].to_numpy() for s in SEEDS]
            w05 += [int(((c >= 0.5) & no).sum()) for c in var]
            missed += [int(((c < 0.5) & y & ~tag).sum()) for c in var]
            m_like += _matched(base, var, y, ~drops[name][0], no)
            m_out += _matched(base, var, y, ~mid, no)
        recs.append(
            {
                "variant": group,
                "draws": len(names),
                "dropped": int(drops[names[0]][0].sum()),
                "spw": round(float(np.mean([weights.get(n, np.nan) for n in names])), 3),
                "wrong_at_0.5": float(np.mean(w05)),
                "wrong_range": f"{min(w05)}-{max(w05)}",
                "missed_like_for_like": float(np.mean(missed)),
                "wrong_matched_kept": float(np.mean(m_like)),
                "wrong_matched_outside_2_10m": float(np.mean(m_out)),
            }
        )
    R = pd.DataFrame(recs)
    R.to_csv(REVIEW / "e5_controls.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(1).to_string(index=False))


# --- a looser MI-2 check on the tagged pairs -----------------------------------------------------

NOT_ROADS = {
    "footway",
    "path",
    "steps",
    "pedestrian",
    "cycleway",
    "bridleway",
    "sidewalk",
    "crosswalk",
}


def cmd_e5_loose(args: argparse.Namespace) -> None:
    """For each one-way 2-10 m label row: is there an opposite-travel one-way road segment on
    the far side of the city line within 40 m (no detector needed)?"""
    from crosswalk_engine.projection import project_area_to_metres
    from e5 import E5

    pr = reeval()
    t = pd.read_parquet(E5 / "tags.parquet")
    mid = (t["offset_m"] >= MID_M[0]) & (t["offset_m"] <= MID_M[1])
    sel = t[mid & t["oneway"] & t["segment_found"] & t["road_found"]]
    res = []
    for ds, g in sel.groupby("dataset"):
        roads, segments = pr.load_networks(args.data_dir, ds)
        sp = {s: i for i, s in enumerate(segments["id"])}
        rp = {r: i for i, r in enumerate(roads["id"])}
        si = np.array([sp[str(x)] for x in g["gers_id"]])
        ri = np.array([rp[str(x)] for x in g["target_id"]])
        rl, sl = project_area_to_metres(roads.geometry.to_numpy(), segments.geometry.to_numpy())
        near = np.flatnonzero(
            shapely.intersects(sl, shapely.union_all(shapely.buffer(sl[np.unique(si)], 80)))
        )
        tv = np.zeros(len(segments), int)
        tv[near] = segment_oneway(segments.iloc[near])
        cls = segments["class"].fillna("").astype(str).str.lower().to_numpy()
        cand = near[(tv[near] != 0) & ~np.isin(cls[near], list(NOT_ROADS))]
        tree = shapely.STRtree(sl[cand])
        for (_, row), s, r in zip(g.iterrows(), si, ri, strict=True):
            road, seg = rl[r], sl[s]
            m = shapely.line_interpolate_point(seg, 0.5, normalized=True)
            at = np.array([shapely.line_locate_point(road, m)])
            side, _ = lateral(np.array([road]), at, np.array([seg]))
            pt = shapely.line_interpolate_point(road, at[0])
            hs = (
                heading_at(np.array([seg]), np.array([shapely.line_locate_point(seg, pt)]), 5.0)[0]
                * tv[s]
            )
            hit = False
            for o in cand[tree.query(pt, predicate="dwithin", distance=40.0)]:
                if o == s:
                    continue
                oth, beyond = lateral(np.array([road]), at, np.array([sl[o]]))
                if beyond[0] or not side[0] * oth[0] < 0 or abs(oth[0]) < 1.0:
                    continue
                ho = (
                    heading_at(
                        np.array([sl[o]]), np.array([shapely.line_locate_point(sl[o], pt)]), 5.0
                    )[0]
                    * tv[o]
                )
                cos = (hs * ho).sum() / max(np.hypot(*hs) * np.hypot(*ho), 1e-9)
                if cos <= -np.cos(np.radians(30)):
                    hit = True
                    break
            res.append(
                {"dataset": ds, "label": row["label"], "tag": bool(row["tag"]), "loose": hit}
            )
        log(f"{ds}: {len(g)} rows")
    D = pd.DataFrame(res)
    REVIEW.mkdir(parents=True, exist_ok=True)
    D.to_parquet(REVIEW / "e5_loose.parquet")
    print(D.groupby(["label", "tag", "loose"]).size().unstack(fill_value=0).to_string())


# --- the labelled no-matches E2 never saw -------------------------------------------------------


def cmd_e2_exposure(args: argparse.Namespace) -> None:
    """Labelled rows in a rule-4 carriageway pair (every one-way candidate), split by whether
    any seed scores them >= 0.1 (E2 copied only those)."""
    from linking import city_context

    pr = reeval()
    tot: dict[str, int] = {}
    for ds in cities():
        roads, segments = load_networks(ds)
        pairs = load_pairs(ds)
        top = top_probability(ds)
        ow = pairs["base_oneway"].to_numpy(dtype=object, na_value=None)
        rows = np.flatnonzero((ow == "forward") | (ow == "backward"))
        cw = pr.carriageway_pairs(pairs, roads, segments, rows)
        cw = cw[cw["kind"] == "centreline"]
        inpair = np.zeros(len(pairs), bool)
        inpair[cw["row_a"]] = True
        inpair[cw["row_b"]] = True
        lab = city_context(ds)["labels"]
        r = lab["row"].to_numpy()
        no = (lab["label"] == "no_match").to_numpy()
        for name, m in (("no_match", no), ("match", ~no)):
            for k, mm in (
                ("in_pair_ge_0_1", (top[r] >= 0.1) & inpair[r]),
                ("in_pair_lt_0_1", (top[r] < 0.1) & inpair[r]),
            ):
                tot[f"{name}_{k}"] = tot.get(f"{name}_{k}", 0) + int((m & mm).sum())
    REVIEW.mkdir(parents=True, exist_ok=True)
    (REVIEW / "e2_exposure.json").write_text(json.dumps(tot, indent=1))
    print(json.dumps(tot, indent=1))


STEPS = {
    "e0_all": cmd_e0_all,
    "e0_bands": cmd_e0_bands,
    "e5_controls": cmd_e5_controls,
    "e5_loose": cmd_e5_loose,
    "e2_exposure": cmd_e2_exposure,
}
