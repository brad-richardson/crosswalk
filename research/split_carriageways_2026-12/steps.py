"""The analysis steps of split_cw.py: E0 sizing and the near-threshold sample."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import shapely
import shapely.ops
from common import (
    END_ZONE_M,
    FLOOR,
    JOIN_REACH_M,
    OUT,
    SEEDS,
    heading_at,
    lateral,
    load_engine,
    load_networks,
    log,
    project,
    reeval,
    reeval_out,
)


def load_prep(dataset: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / "prep" / f"{dataset}.parquet")


def sibling_pairs(dataset: str, c: pd.DataFrame) -> pd.DataFrame:
    """#574's carriageway pairs (rule 4's own test), as positions in the prep table."""
    cw = pd.read_parquet(reeval_out() / "picks" / dataset / "carriageways.parquet")
    cw = cw[cw["kind"] == "centreline"]
    pos = pd.Series(np.arange(len(c)), index=c["row"].to_numpy())
    out = pd.DataFrame({"a": pos[cw["row_a"]].to_numpy(), "b": pos[cw["row_b"]].to_numpy()})
    out["shared_m"] = cw["shared_m"].to_numpy()
    out["road_row"] = c["road_row"].to_numpy()[out["a"]]
    out["s0"] = np.maximum(c["t0"].to_numpy()[out["a"]], c["t0"].to_numpy()[out["b"]])
    out["s1"] = np.minimum(c["t1"].to_numpy()[out["a"]], c["t1"].to_numpy()[out["b"]])
    out["test_tile"] = c["test_tile"].to_numpy()[out["a"]]
    return out


def join_positions(dataset: str, road_rows: np.ndarray) -> dict[int, np.ndarray]:
    """Positions (metres along the road) of the Overture joins within JOIN_REACH_M of it."""
    roads, segments = load_networks(dataset)
    road_lines, _ = project(roads, segments)
    joins = np.load(OUT / "prep" / f"{dataset}_joins.npy")
    found: dict[int, np.ndarray] = {}
    if len(joins) == 0 or len(road_rows) == 0:
        return found
    points = shapely.points(joins)
    rows = np.unique(road_rows)
    tree = shapely.STRtree(points)
    li, pi = tree.query(road_lines[rows], predicate="dwithin", distance=JOIN_REACH_M)
    for r in np.unique(li):
        line = road_lines[rows[r]]
        found[int(rows[r])] = shapely.line_locate_point(line, points[pi[li == r]])
    return found


def end_zone(t: np.ndarray, joins: np.ndarray | None) -> np.ndarray:
    if joins is None or len(joins) == 0:
        return np.zeros(len(t), dtype=bool)
    return np.abs(t[:, None] - joins[None, :]).min(axis=1) <= END_ZONE_M


def pair_position(sp: pd.DataFrame, joins: dict[int, np.ndarray]) -> np.ndarray:
    """Share of each pair's shared stretch within END_ZONE_M of a join (1 m steps)."""
    share = np.zeros(len(sp))
    for i, (r, s0, s1) in enumerate(zip(sp["road_row"], sp["s0"], sp["s1"], strict=True)):
        if s1 <= s0:
            continue
        t = np.arange(s0, s1, 1.0) + 0.5
        share[i] = end_zone(t, joins.get(int(r))).mean()
    return share


def raster_metres(
    sp: pd.DataFrame, n_link: np.ndarray, loser_reason: np.ndarray, lens: dict, joins: dict
) -> dict:
    """Road metres of the pairs' shared stretches at 1 m: both linked > one > neither."""
    out = {f"m_{k}_{z}": 0.0 for k in ("both", "one", "neither") for z in ("middle", "end")}
    reasons: dict[str, float] = {}
    for road_row, idx in sp.groupby("road_row").groups.items():
        length = int(np.ceil(lens[road_row])) + 2
        status = np.zeros(length, dtype=np.int8)
        reason = np.full(length, "", dtype=object)
        for i in idx:
            lo, hi = int(np.floor(sp.at[i, "s0"])), int(np.ceil(sp.at[i, "s1"]))
            if hi <= lo:
                continue
            s = 1 + n_link[i]
            window = status[lo:hi]
            if s == 2:
                fill = (window < 2) | ((window == 2) & (reason[lo:hi] == ""))
                reason[lo:hi][fill] = loser_reason[i]
            status[lo:hi] = np.maximum(window, s)
        ez = end_zone(np.arange(length) + 0.5, joins.get(int(road_row)))
        for s, name in ((3, "both"), (2, "one"), (1, "neither")):
            m = status == s
            out[f"m_{name}_middle"] += float((m & ~ez).sum())
            out[f"m_{name}_end"] += float((m & ez).sum())
        for rs, n in pd.Series(reason[status == 2]).value_counts().items():
            reasons[rs] = reasons.get(rs, 0) + float(n)
    out["one_reason_m"] = reasons
    return out


def covered_elsewhere(c: pd.DataFrame, reason: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Whether each candidate's segment links another road over half its stretch or more."""
    linked = c[reason == "linked"]
    by_seg: dict[int, list[tuple]] = {}
    for sr, rr, s0, s1 in zip(
        linked["seg_row"], linked["road_row"], linked["s0"], linked["s1"], strict=True
    ):
        by_seg.setdefault(int(sr), []).append((int(rr), s0, s1))
    seg, road = c["seg_row"].to_numpy(), c["road_row"].to_numpy()
    s0, s1 = c["s0"].to_numpy(), c["s1"].to_numpy()
    out = np.zeros(len(rows), dtype=bool)
    for i, x in enumerate(rows):
        for rr, a0, a1 in by_seg.get(int(seg[x]), ()):
            if rr != road[x] and min(a1, s1[x]) - max(a0, s0[x]) >= 0.5 * (s1[x] - s0[x]):
                out[i] = True
                break
    return out


def e0_city(dataset: str) -> dict:
    c = load_prep(dataset)
    sp = sibling_pairs(dataset, c)
    all_pairs = len(sp)
    sp = sp[~sp["test_tile"]].reset_index(drop=True)
    joins = join_positions(dataset, sp["road_row"].to_numpy())
    sp["end_share"] = pair_position(sp, joins)
    lens = dict(zip(c["road_row"], c["road_len"], strict=False))
    records, near = [], []
    a, b = sp["a"].to_numpy(), sp["b"].to_numpy()
    for seed in SEEDS:
        p = np.nan_to_num(c[f"p{seed}"].to_numpy())
        r = c[f"r{seed}"].to_numpy()
        la, lb = r[a] == "linked", r[b] == "linked"
        pa, pb = p[a], p[b]
        n_link = la.astype(int) + lb.astype(int)
        hi, lo = np.where(pa >= pb, a, b), np.where(pa >= pb, b, a)
        one_above = (np.maximum(pa, pb) >= FLOOR) & (np.minimum(pa, pb) < FLOOR)
        loser = np.where(la & ~lb, b, a)
        loser_reason = np.where(n_link == 1, r[loser], "")
        # MI-2: where the city draws the other carriageway too, the loser's own city line
        # links it, and its miss here is right. Mark the loser covered elsewhere then.
        covered = covered_elsewhere(c, r, loser)
        loser_reason = np.where((n_link == 1) & covered, "covered_elsewhere", loser_reason)
        rec = {
            "seed": seed,
            "pairs": len(sp),
            "roads": sp["road_row"].nunique(),
            "both_linked": int((n_link == 2).sum()),
            "one_linked": int((n_link == 1).sum()),
            "neither_linked": int((n_link == 0).sum()),
            "one_above_one_below": int(one_above.sum()),
            "below_ge_0.3": int((one_above & (np.minimum(pa, pb) >= 0.3)).sum()),
            "loser_reason_pairs": {
                k: int(v) for k, v in pd.Series(loser_reason[n_link == 1]).value_counts().items()
            },
            **raster_metres(sp, n_link, loser_reason, lens, joins),
        }
        records.append(rec)
        sel = one_above & (np.minimum(pa, pb) >= 0.3)
        near.append(
            pd.DataFrame(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "pair": np.flatnonzero(sel),
                    "hi": hi[sel],
                    "lo": lo[sel],
                    "p_hi": np.maximum(pa, pb)[sel],
                    "p_lo": np.minimum(pa, pb)[sel],
                    "hi_linked": (r[hi] == "linked")[sel],
                    "lo_reason": r[lo][sel],
                    "lo_covered": covered_elsewhere(c, r, lo[sel]),
                    "end_share": sp["end_share"].to_numpy()[sel],
                    "shared_m": (sp["s1"] - sp["s0"]).to_numpy()[sel],
                }
            )
        )
    folder = OUT / "e0"
    folder.mkdir(parents=True, exist_ok=True)
    pd.concat(near).to_parquet(folder / f"{dataset}_near.parquet")
    sp.to_parquet(folder / f"{dataset}_siblings.parquet")
    return {"dataset": dataset, "all_pairs_incl_test": all_pairs, "seeds": records}


def _mean_dicts(dicts: list[dict]) -> dict:
    acc: dict[str, float] = {}
    for d in dicts:
        for k, v in d.items():
            acc[k] = acc.get(k, 0) + v / len(dicts)
    return acc


def cmd_e0(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(e0_city, args.cities))
    (OUT / "e0" / "e0.json").write_text(json.dumps(results, indent=1, default=int))
    rows = []
    for res in results:
        s = pd.DataFrame(res["seeds"])
        mean = s.drop(columns=["seed", "one_reason_m", "loser_reason_pairs"]).mean()
        rows.append(
            {
                "dataset": res["dataset"],
                "pairs_incl_test": res["all_pairs_incl_test"],
                **mean,
                **{f"m_one_{k}": v for k, v in _mean_dicts(list(s["one_reason_m"])).items()},
                **{f"n_one_{k}": v for k, v in _mean_dicts(list(s["loser_reason_pairs"])).items()},
            }
        )
    T = pd.DataFrame(rows).set_index("dataset").fillna(0)
    T.loc["all"] = T.sum()
    for k in ("both", "one", "neither"):
        T[f"m_{k}"] = T[f"m_{k}_middle"] + T[f"m_{k}_end"]
    T["linked_cw_m"] = 2 * T["m_both"] + T["m_one"]
    T["missed_share"] = T["m_one"] / T["linked_cw_m"]
    T["one_end_share"] = T["m_one_end"] / T["m_one"]
    T["both_end_share"] = T["m_both_end"] / T["m_both"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(T.round(3).T.to_string())
    T.to_csv(OUT / "e0" / "e0_table.csv")


STEPS = {"e0": cmd_e0}


# --- the near-threshold sample ---------------------------------------------------------------

SAMPLE_SEED = 20261213
# Seed 42's below-floor siblings scoring 0.3-0.5, development tiles only, by stratum:
# (covered elsewhere, offset band) -> {position: draws}.
ALLOCATION = {
    (False, "2-4"): {"end": 6, "middle": 6},
    (False, "4-8"): {"end": 8, "middle": 18},
    (False, "8+"): {"end": 3, "middle": 7},
    (True, "2-4"): {"end": 1, "middle": 2},
    (True, "4-8"): {"end": 2, "middle": 2},
    (True, "8+"): {"end": 1, "middle": 4},
}


def primary_name(value) -> str:
    if isinstance(value, dict):
        return str(value.get("primary") or "")
    return ""


def near_table(seed: int = 42) -> pd.DataFrame:
    import glob

    frames = [pd.read_parquet(f) for f in sorted(glob.glob(str(OUT / "e0" / "*_near.parquet")))]
    near = pd.concat(frames, ignore_index=True)
    near = near[near["seed"] == seed].reset_index(drop=True)
    offsets = []
    for dataset, group in near.groupby("dataset"):
        c = load_prep(dataset)
        offsets.append(pd.Series(np.abs(c["left_mid"].to_numpy()[group["lo"]]), index=group.index))
    near["lo_offset"] = pd.concat(offsets)
    near["band"] = pd.cut(near["lo_offset"], [0, 4, 8, np.inf], labels=["2-4", "4-8", "8+"]).astype(
        str
    )
    near["position"] = np.where(near["end_share"] >= 0.5, "end", "middle")
    return near


def draw_sample(near: pd.DataFrame) -> pd.DataFrame:
    """Rule-based stratified draw, spread across cities (round robin over shuffled cities)."""
    rng = np.random.default_rng(SAMPLE_SEED)
    picked = []
    for (covered, band), by_pos in ALLOCATION.items():
        for position, n in by_pos.items():
            pool = near[
                (near["lo_covered"] == covered)
                & (near["band"] == band)
                & (near["position"] == position)
            ]
            pool = pool.iloc[rng.permutation(len(pool))]
            queues = {d: list(g.index) for d, g in pool.groupby("dataset", sort=False)}
            order = list(queues)
            rng.shuffle(order)
            got: list[int] = []
            while len(got) < n and any(queues.values()):
                for d in order:
                    if queues[d] and len(got) < n:
                        got.append(queues[d].pop(0))
            for i in got:
                picked.append(
                    {**near.loc[i].to_dict(), "stratum_n": len(pool), "stratum_draws": len(got)}
                )
    return pd.DataFrame(picked).reset_index(drop=True)


def cmd_sample(args: argparse.Namespace) -> None:
    near = near_table()
    sample = draw_sample(near).sort_values(["dataset", "pair"]).reset_index(drop=True)
    sample.index.name = "case"
    folder = OUT / "sample"
    folder.mkdir(parents=True, exist_ok=True)
    sample.to_csv(folder / "sample.csv")
    near.groupby(["lo_covered", "band", "position"]).size().to_csv(folder / "strata.csv")
    print(sample.groupby(["lo_covered", "band", "position"]).size())
    print(sample["dataset"].value_counts())
    render(sample, folder)


def render(sample: pd.DataFrame, folder) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines_txt = []
    per_page = 6
    pages = int(np.ceil(len(sample) / per_page))
    cache: dict = {}
    for page in range(pages):
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        for ax, (case, row) in zip(
            axes.ravel(), sample.iloc[page * per_page : (page + 1) * per_page].iterrows()
        ):
            d = row["dataset"]
            if d not in cache:
                roads, segments = load_networks(d)
                rl, sl = project(roads, segments)
                travel = np.load(OUT / "prep" / f"{d}_segment_travel.npy")
                trees = {id(sl): shapely.STRtree(sl), id(rl): shapely.STRtree(rl)}
                cache = {d: (roads, segments, rl, sl, load_prep(d), travel, trees)}
            roads, segments, rl, sl, c, travel, trees = cache[d]
            hi, lo = c.iloc[int(row["hi"])], c.iloc[int(row["lo"])]
            road = rl[int(hi["road_row"])]
            s0, s1 = max(hi["t0"], lo["t0"]), min(hi["t1"], lo["t1"])
            mid = shapely.line_interpolate_point(road, (s0 + s1) / 2)
            span = max(60.0, (s1 - s0) / 2 + 30)
            box = shapely.box(mid.x - span, mid.y - span, mid.x + span, mid.y + span)
            for lines, color, lw, z in ((sl, "#bbbbbb", 1.0, 1), (rl, "#9ecae1", 1.0, 2)):
                hit = trees[id(lines)].query(box)
                for j in hit:
                    clipped = shapely.intersection(lines[j], box)
                    for part in getattr(clipped, "geoms", [clipped]):
                        if part.is_empty or part.geom_type != "LineString":
                            continue
                        x, y = part.xy
                        ax.plot(x, y, color=color, lw=lw, zorder=z)
                    if lines is sl and travel[j] != 0 and lines[j].length > 0:
                        p = lines[j].interpolate(0.5, normalized=True)
                        q = lines[j].interpolate(
                            min(lines[j].length, lines[j].length / 2 + 2 * travel[j])
                        )
                        if box.contains(p):
                            ax.annotate(
                                "",
                                xy=(q.x, q.y),
                                xytext=(p.x, p.y),
                                arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8),
                                zorder=3,
                            )
            x, y = road.xy
            ax.plot(x, y, color="#08519c", lw=2.5, zorder=4)
            stretch = shapely.ops.substring(road, s0, s1) if s1 > s0 else None
            if stretch is not None and not stretch.is_empty:
                x, y = stretch.xy
                ax.plot(x, y, color="#08519c", lw=5, alpha=0.4, zorder=4)
            for cand, color in ((hi, "#2ca02c"), (lo, "#ff7f0e")):
                seg = sl[int(cand["seg_row"])]
                x, y = seg.xy
                ax.plot(x, y, color=color, lw=2.2, zorder=5)
                t = int(travel[int(cand["seg_row"])])
                if t:
                    p = seg.interpolate(0.5, normalized=True)
                    q = seg.interpolate(min(seg.length, seg.length / 2 + 4 * t))
                    ax.annotate(
                        "",
                        xy=(q.x, q.y),
                        xytext=(p.x, p.y),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5),
                        zorder=6,
                    )
            ax.set_xlim(mid.x - span, mid.x + span)
            ax.set_ylim(mid.y - span, mid.y + span)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"#{case} {d.split('_')[1]} hi {row['p_hi']:.2f} lo {row['p_lo']:.2f}\n"
                f"off hi {hi['left_mid']:+.1f} lo {lo['left_mid']:+.1f} m, {row['position']}, "
                f"{'covered' if row['lo_covered'] else 'not covered'}",
                fontsize=9,
            )
            ax.plot([mid.x - span + 5, mid.x - span + 25], [mid.y - span + 5] * 2, color="k", lw=2)
            rname = (
                primary_name(roads["names"].iat[int(hi["road_row"])]) if "names" in roads else ""
            )
            hname = primary_name(segments["names"].iat[int(hi["seg_row"])])
            lname = primary_name(segments["names"].iat[int(lo["seg_row"])])
            lonlat = roads.geometry.iat[int(hi["road_row"])].interpolate(0.5, normalized=True)
            lines_txt.append(
                f"#{case} {d} road '{rname}' ({hi['road_class']}, {hi['road_len']:.0f} m) "
                f"| hi '{hname}' {hi['seg_class']} travel {int(hi['travel'])} p {row['p_hi']:.2f} {'linked' if row['hi_linked'] else 'not linked'} "
                f"| lo '{lname}' {lo['seg_class']} travel {int(lo['travel'])} p {row['p_lo']:.2f} "
                f"| shared {s1 - s0:.0f} m | lo on road {lo['t1'] - lo['t0']:.0f} m, on seg {lo['s1'] - lo['s0']:.0f} of {lo['seg_len']:.0f} m "
                f"| hi on road {hi['t1'] - hi['t0']:.0f} m, on seg {hi['s1'] - hi['s0']:.0f} of {hi['seg_len']:.0f} m | lo profile {' '.join(f'{v:+.1f}' for v in lo[[f'l{k}' for k in range(11)]].to_numpy(float))} "
                f"| hi profile {' '.join(f'{v:+.1f}' for v in hi[[f'l{k}' for k in range(11)]].to_numpy(float))} "
                f"| near {lonlat.y:.5f},{lonlat.x:.5f}"
            )
        for ax in axes.ravel()[len(sample.iloc[page * per_page : (page + 1) * per_page]) :]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(folder / f"page_{page:02d}.png", dpi=72)
        plt.close(fig)
    (folder / "cases.txt").write_text("\n".join(lines_txt) + "\n")


STEPS["sample"] = cmd_sample


def cmd_estimate(args: argparse.Namespace) -> None:
    """Weight the sample's verdicts (out/sample/verdicts.csv) up to seed 42's population."""
    sample = pd.read_csv(OUT / "sample" / "sample.csv", index_col="case")
    # Working judgements, not labels; either column name is read.
    verdicts = pd.read_csv(OUT / "sample" / "verdicts.csv", index_col="case").rename(
        columns={"working_verdict": "verdict"}
    )
    s = sample.join(verdicts)
    s["stratum"] = list(zip(s["lo_covered"], s["band"], s["position"], strict=True))
    weight = s["stratum_n"] / s["stratum_draws"]
    total = float(s.groupby("stratum")["stratum_n"].first().sum())
    est = {v: float(weight[s["verdict"] == v].sum()) for v in ("M", "N", "U")}
    print(f"population {total:.0f}; weighted estimate {est}")
    print(
        f"true matches: {est['M']:.0f} ({est['M'] / total:.0%}) to {est['M'] + est['U']:.0f} "
        f"({(est['M'] + est['U']) / total:.0%}) with unsure counted as match"
    )
    print(s.groupby(["lo_covered", "verdict"]).size().unstack(fill_value=0))
    print(s.groupby(["band", "position", "verdict"]).size().unstack(fill_value=0))
    print(s.groupby(["kind"]).size().sort_values(ascending=False))
    by_city = s.groupby(["dataset", "verdict"]).size().unstack(fill_value=0)
    print(by_city)
    keep = [
        "dataset",
        "seed",
        "p_hi",
        "p_lo",
        "lo_offset",
        "band",
        "position",
        "lo_covered",
        "shared_m",
        "verdict",
        "kind",
        "note",
    ]
    ids = []
    for dataset, group in s.groupby("dataset"):
        c = load_prep(dataset)
        for case, row in group.iterrows():
            hi, lo = c.iloc[int(row["hi"])], c.iloc[int(row["lo"])]
            ids.append(
                {
                    "case": case,
                    "road_id": hi["id"],
                    "hi_segment": hi["base_id"],
                    "lo_segment": lo["base_id"],
                }
            )
    out = s[keep].join(pd.DataFrame(ids).set_index("case"))
    out = out.rename(columns={"verdict": "working_verdict"})  # judgements for sizing, not labels
    out.to_csv(OUT / "sample" / "sample_with_verdicts.csv")


STEPS["estimate"] = cmd_estimate


# --- E3: rule 4 read along the shared stretch, and the slip-lane refusal -------------------------

E3_VARIANTS = {
    "base": (False, False),
    "profile": (True, False),
    "slip": (False, True),
    "profile_slip": (True, True),
}


def e3_city(dataset: str) -> dict:
    from linking import city_context, engine_inputs, make_find_conflicts, measure, run_variant

    inputs = engine_inputs(dataset)
    city = city_context(dataset)
    result: dict = {"dataset": dataset, "variants": {}}
    base_check = None
    for name, (profile, slip) in E3_VARIANTS.items():
        stats: dict = {}
        rule4 = None if name == "base" else make_find_conflicts(profile, slip, stats)
        reasons = run_variant(dataset, name, rule4, inputs=inputs)
        if name == "base":
            from common import load_engine

            base_check = all(
                (
                    reasons[s] == load_engine(dataset, s)["drop_reason"].fillna("linked").to_numpy()
                ).all()
                for s in SEEDS
            )
        result["variants"][name] = {
            "stats": stats,
            "seeds": {s: measure(reasons[s], city) for s in SEEDS},
            "linked": {s: np.flatnonzero(reasons[s] == "linked").tolist() for s in SEEDS},
        }
    result["base_reproduces_574"] = bool(base_check)
    return result


def cmd_e3(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(e3_city, args.cities))
    folder = OUT / "e3"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "e3.json").write_text(json.dumps(results, default=int))
    report_variants(results, list(E3_VARIANTS), folder)


def report_variants(results: list[dict], names: list[str], folder) -> None:
    rows = []
    for res in results:
        if "base_reproduces_574" in res:
            print(f"{res['dataset']}: base reproduces #574: {res['base_reproduces_574']}")
        base_links = res["variants"]["base"]["linked"]
        for name in names:
            v = res["variants"][name]
            for seed, m in v["seeds"].items():
                seed = int(seed)
                bl, vl = (
                    set(base_links[str(seed)] if str(seed) in base_links else base_links[seed]),
                    set(v["linked"][str(seed)] if str(seed) in v["linked"] else v["linked"][seed]),
                )
                rows.append(
                    {
                        "dataset": res["dataset"],
                        "variant": name,
                        "seed": seed,
                        **{
                            k: m[k]
                            for k in (
                                "links",
                                "match",
                                "no",
                                "no_m",
                                "competing",
                                "competing_m",
                                "curated_found",
                            )
                        },
                        "added": len(vl - bl),
                        "removed": len(bl - vl),
                    }
                )
    R = pd.DataFrame(rows)
    R.to_csv(folder / "measures.csv", index=False)
    total = R.groupby(["variant", "seed"]).sum(numeric_only=True).groupby(level=0).mean()
    spread = (
        R.groupby(["variant", "seed"])
        .sum(numeric_only=True)
        .groupby(level=0)[["no", "match", "competing"]]
        .agg(["min", "max"])
    )
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(total.loc[names].round(1).to_string())
    print(spread.loc[names].to_string())
    per = R.groupby(["dataset", "variant"]).mean(numeric_only=True)[
        ["no", "no_m", "match", "competing", "competing_m", "added", "removed", "links"]
    ]
    print(per.round(1).to_string())


STEPS["e3"] = cmd_e3


# --- E2: offset copies with a twin test ------------------------------------------------------------

COPY_MIN_M = 2.0
TWIN_RATIO = 0.6  # the two offsets within 40% of each other
COPY_MAX_FACTOR = 2.0  # class maximum: twice the larger expected half-width, ...
COPY_MAX_M = 20.0  # ... and never more than this


def copy_features(dataset: str, c: pd.DataFrame, rows: np.ndarray, shift: np.ndarray) -> tuple:
    """The engine's features for the roads in ``rows`` shifted sideways by ``shift`` metres."""
    from crosswalk_engine.contract import MODEL_FEATURE_NAMES
    from crosswalk_engine.features import compute_features
    from crosswalk_engine.scoring import _build_roads, _segment_physical

    roads, segments = load_networks(dataset)
    rl, sl = project(roads, segments)
    road_rows, seg_rows = c["road_row"].to_numpy()[rows], c["seg_row"].to_numpy()[rows]
    lines = rl[road_rows]
    moved = np.array(
        [
            ln
            if d == 0
            else _longest(shapely.offset_curve(ln, d, join_style="mitre", mitre_limit=3.0))
            for ln, d in zip(lines, shift, strict=True)
        ],
        dtype=object,
    )
    table = pd.DataFrame(
        {
            "names": roads["names"].to_numpy()[road_rows],
            "class": roads["class"].to_numpy()[road_rows],
            "subclass": roads["subclass"].to_numpy()[road_rows],
            "base_names": segments["names"].to_numpy()[seg_rows],
            "base_class": segments["class"].to_numpy()[seg_rows],
            "base_subclass": segments["subclass"].to_numpy()[seg_rows],
        }
    )
    from crosswalk_engine.scoring import _ROAD_PHYSICAL, _SEGMENT_PHYSICAL

    result = compute_features(
        _build_roads(table, sl[seg_rows], "base_", _SEGMENT_PHYSICAL, _segment_physical(table)),
        _build_roads(table, moved, "", _ROAD_PHYSICAL),
    )
    assert list(MODEL_FEATURE_NAMES)
    return result.model_matrix


def _longest(geom):
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type == "LineString":
        return geom
    parts = [g for g in getattr(geom, "geoms", []) if g.geom_type == "LineString"]
    return max(parts, key=lambda g: g.length) if parts else None


def e2_copies(dataset: str) -> pd.DataFrame:
    """Copy scores for every one-way segment 2 m or more off a two-way road (cached)."""
    from crosswalk_engine.road_classes import get_expected_half_width

    path = OUT / "e2" / f"{dataset}_copies.parquet"
    if path.exists():
        return pd.read_parquet(path)
    pr = reeval()
    c = load_prep(dataset)
    prof = c[[f"l{k}" for k in range(11)]].to_numpy(float)
    d = np.nanmedian(prof, axis=1)
    half = np.maximum(
        [get_expected_half_width(x) for x in c["road_class"]],
        [get_expected_half_width(x) for x in c["seg_class"]],
    )
    cap = np.minimum(COPY_MAX_FACTOR * half, COPY_MAX_M)
    sel = (
        (c["seg_travel"].to_numpy() != 0)
        & (c["road_travel"].to_numpy() == 0)
        & (np.abs(d) >= COPY_MIN_M)
        & (np.abs(d) <= cap)
    )
    rows = np.flatnonzero(sel)
    # Check the path on unshifted lines against #574's stored features (first 300 rows).
    check = rows[:300]
    stored = pd.read_parquet(reeval_out() / "cands" / dataset / "pairs.parquet").iloc[
        c["row"].to_numpy()[check]
    ]
    from crosswalk_engine.contract import MODEL_FEATURE_NAMES

    mine = copy_features(dataset, c, check, np.zeros(len(check)))
    theirs = stored[[f"f:{n}" for n in MODEL_FEATURE_NAMES]].to_numpy(float)
    same = (
        np.isclose(mine, theirs, atol=1e-3, equal_nan=True).all(axis=1).mean()
        if len(check)
        else 1.0
    )
    matrix = copy_features(dataset, c, rows, d[rows])
    out = pd.DataFrame({"pos": rows, "shift": d[rows]})
    region = pr.region_of(dataset)
    for seed in SEEDS:
        model = pr.load_model(region, seed)
        out[f"q{seed}"] = model.calibrate(model.predict_raw_scores(matrix))
    out.attrs["unshifted_feature_match"] = float(same)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    log(
        f"{dataset}: {len(rows)} copies; unshifted features equal #574's on {same:.1%} of {len(check)}"
    )
    return out


def twins(c: pd.DataFrame, copies: pd.DataFrame, seed: int, loose: bool = False) -> np.ndarray:
    """Positions in ``c`` accepted by the twin test for one seed."""
    q = copies[f"q{seed}"].to_numpy()
    strong = copies[q >= FLOOR]
    if loose:
        strong = copies[np.fmax(q, np.nan_to_num(c[f"p{seed}"].to_numpy()[copies["pos"]])) >= FLOOR]
    pos = strong["pos"].to_numpy()
    shift = strong["shift"].to_numpy()
    road = c["road_row"].to_numpy()[pos]
    travel = c["travel"].to_numpy()[pos]
    t0, t1 = c["t0"].to_numpy()[pos], c["t1"].to_numpy()[pos]
    accepted = set()
    order = np.argsort(road, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(road[order])) + 1)
    for g in groups:
        for i_ in range(len(g)):
            for j_ in range(i_ + 1, len(g)):
                i, j = g[i_], g[j_]
                if np.sign(shift[i]) == np.sign(shift[j]) or travel[i] * travel[j] >= 0:
                    continue
                shared = min(t1[i], t1[j]) - max(t0[i], t0[j])
                shorter = min(t1[i] - t0[i], t1[j] - t0[j])
                if shared <= min(5.0, 0.3 * shorter):
                    continue
                ratio = min(abs(shift[i]), abs(shift[j])) / max(abs(shift[i]), abs(shift[j]))
                if ratio < TWIN_RATIO:
                    continue
                accepted.update((int(pos[i]), int(pos[j])))
    return np.array(sorted(accepted), dtype=int)


E2_VARIANTS = ("e2", "e2_loose")


def e2_city(dataset: str) -> dict:
    from linking import city_context, engine_inputs, measure, run_variant

    c = load_prep(dataset)
    copies = e2_copies(dataset)
    inputs = engine_inputs(dataset)
    city = city_context(dataset)
    n_pairs = len(inputs["table"])
    result: dict = {"dataset": dataset, "variants": {}, "copies": len(copies)}
    base = run_variant(dataset, "base", None, inputs=inputs)
    result["variants"]["base"] = {
        "seeds": {s: measure(base[s], city) for s in SEEDS},
        "linked": {s: np.flatnonzero(base[s] == "linked").tolist() for s in SEEDS},
        "stats": {},
    }
    for name in E2_VARIANTS:
        probs, stats = {}, {"accepted": [], "raised": []}
        for seed in SEEDS:
            p = load_engine(dataset, seed)["probability"].to_numpy().copy()
            acc = twins(c, copies, seed, loose=(name == "e2_loose"))
            q = copies.set_index("pos")[f"q{seed}"]
            rows = c["row"].to_numpy()[acc]
            new = np.fmax(p[rows], q.loc[acc].to_numpy())
            stats["accepted"].append(len(acc))
            stats["raised"].append(int(((np.nan_to_num(p[rows]) < FLOOR) & (new >= FLOOR)).sum()))
            p[rows] = new
            probs[seed] = p
            assert len(p) == n_pairs
        reasons = run_variant(dataset, name, None, probability=probs, inputs=inputs)
        result["variants"][name] = {
            "seeds": {s: measure(reasons[s], city) for s in SEEDS},
            "linked": {s: np.flatnonzero(reasons[s] == "linked").tolist() for s in SEEDS},
            "stats": stats,
        }
    return result


def cmd_e2(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(e2_city, args.cities))
    folder = OUT / "e2"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "e2.json").write_text(json.dumps(results, default=int))
    for r in results:
        print(
            r["dataset"],
            r["copies"],
            {k: v["stats"] for k, v in r["variants"].items() if v["stats"]},
        )
    report_variants(results, ["base", *E2_VARIANTS], folder)


STEPS["e2"] = cmd_e2


# --- Sibling detector (approach 1): Overture alone, geometry and names, no one-way needed ----------

SIB_MIN_M, SIB_MAX_M = 4.0, 40.0  # carriageway centres this far apart
SIB_MAX_ANGLE = 15.0  # degrees, mean heading difference over the overlap
SIB_MIN_OVERLAP_M = 20.0
SIB_MAX_SPREAD = 0.35  # offset IQR over its median: the gap is steady
SIB_NAME_MIN = 0.85  # token-sort similarity when both are named
SIB_POINTS = 11
STREET_RANKS = {
    "motorway": 1,
    "trunk": 2,
    "primary": 3,
    "secondary": 4,
    "tertiary": 5,
    "residential": 6,
    "living_street": 6,
    "unclassified": 6,
}


def _name(value) -> str:
    from crosswalk_engine.names import normalize_street_name

    n = (
        primary_name(value)
        if isinstance(value, dict)
        else (value if isinstance(value, str) else "")
    )
    return normalize_street_name(n) if n else ""


def detect_siblings(dataset: str, use_oneway: bool = True) -> pd.DataFrame:
    """Sibling carriageway pairs in the Overture network of the crop (cached).

    ``use_oneway=False`` ignores one-way data entirely (geometry and names only), as for a
    network that has none.
    """

    path = OUT / "siblings" / f"{dataset}{'' if use_oneway else '_geometry'}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    roads, segments = load_networks(dataset)
    _, sl = project(roads, segments)
    travel = np.load(OUT / "prep" / f"{dataset}_segment_travel.npy")
    out = find_siblings(segments, sl, travel, use_oneway)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    return out


def find_siblings(
    segments, sl: np.ndarray, travel: np.ndarray, use_oneway: bool = True
) -> pd.DataFrame:
    """The detector on any Overture network: ``sl`` its lines in metres, ``travel`` from
    ``common.segment_oneway``. Returns positions ``i``, ``j`` into ``segments``."""
    from rapidfuzz import fuzz

    classes = segments["class"].fillna("").astype(str).str.lower().to_numpy()
    subclass = segments["subclass"].fillna("").astype(str).str.lower().to_numpy()
    explicit = np.array(
        [isinstance(v, (list, np.ndarray)) and len(v) > 0 for v in segments["oneway_lr"]],
        dtype=bool,
    )
    rank = np.array([STREET_RANKS.get(x, 0) for x in classes])
    keep = (
        (rank > 0)
        & (subclass != "link")
        & ~shapely.is_missing(sl)
        & (shapely.length(sl) >= SIB_MIN_OVERLAP_M)
    )
    idx = np.flatnonzero(keep)
    names = np.array([_name(v) for v in segments["names"].to_numpy()], dtype=object)
    tree = shapely.STRtree(sl[idx])
    qi, qj = tree.query(sl[idx], predicate="dwithin", distance=SIB_MAX_M)
    m = qi < qj
    i, j = idx[qi[m]], idx[qj[m]]
    # Cheap filters first: class tier, names, explicit one-way that contradicts a carriageway.
    ok = np.abs(rank[i] - rank[j]) <= 1
    both_named = (names[i] != "") & (names[j] != "")
    sim = np.array(
        [
            fuzz.token_sort_ratio(a, b) / 100 if a and b else 1.0
            for a, b in zip(names[i], names[j], strict=True)
        ]
    )
    ok &= ~both_named | (sim >= SIB_NAME_MIN)
    # A segment tagged two-way isn't one carriageway of two.
    tagged_two_way = explicit & (travel == 0)
    if use_oneway:
        ok &= ~tagged_two_way[i] & ~tagged_two_way[j]
    i, j, sim = i[ok], j[ok], sim[ok]
    # Geometry: offsets of j from i along i.
    k = SIB_POINTS
    li = sl[i]
    at = (shapely.length(li)[:, None] * np.linspace(0.05, 0.95, k)).ravel()
    off, beyond = lateral(np.repeat(li, k), at, np.repeat(sl[j], k))
    off, beyond = off.reshape(-1, k), beyond.reshape(-1, k)
    inside = ~beyond
    overlap = inside.mean(axis=1) * shapely.length(li) * 0.9
    a_off = np.where(inside, np.abs(off), np.nan)
    import warnings

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    with np.errstate(all="ignore"):
        med = np.nanmedian(a_off, axis=1)
        q75, q25 = np.nanpercentile(a_off, 75, axis=1), np.nanpercentile(a_off, 25, axis=1)
        side = np.nanmean(np.where(inside, np.sign(off), np.nan), axis=1)
    hi_ = heading_at(np.repeat(li, k), at)
    pj = shapely.line_locate_point(
        np.repeat(sl[j], k), shapely.line_interpolate_point(np.repeat(li, k), at)
    )
    hj = heading_at(np.repeat(sl[j], k), pj)
    cosang = np.abs((hi_ * hj).sum(axis=1)) / np.maximum(np.hypot(*hi_.T) * np.hypot(*hj.T), 1e-9)
    ang = np.degrees(np.arccos(np.clip(cosang, 0, 1))).reshape(-1, k)
    with np.errstate(all="ignore"):
        mean_ang = np.nanmean(np.where(inside, ang, np.nan), axis=1)
        same_dir = (hi_ * hj).sum(axis=1).reshape(-1, k)
        same_dir = np.nanmean(np.where(inside, np.sign(same_dir), np.nan), axis=1) > 0
    geo = (
        (overlap >= SIB_MIN_OVERLAP_M)
        & (med >= SIB_MIN_M)
        & (med <= SIB_MAX_M)
        & ((q75 - q25) <= SIB_MAX_SPREAD * med)
        & (np.abs(side) >= 0.99)
        & (mean_ang <= SIB_MAX_ANGLE)
    )
    # Explicit one-way on both: they must travel opposite ways (relative to each other).
    rel = travel[i] * travel[j] * np.where(same_dir, 1, -1)
    both_oneway = (travel[i] != 0) & (travel[j] != 0)
    if use_oneway:
        geo &= ~both_oneway | (rel < 0)
    i, j, med, sim, overlap, both_oneway = (
        i[geo],
        j[geo],
        med[geo],
        sim[geo],
        overlap[geo],
        both_oneway[geo],
    )
    # No third street line between them, parallel to them, at the middle of the overlap.
    mid_i = shapely.line_interpolate_point(sl[i], 0.5, normalized=True)
    mid_j = shapely.line_interpolate_point(sl[j], shapely.line_locate_point(sl[j], mid_i))
    connector = shapely.linestrings(
        np.stack([shapely.get_coordinates(mid_i), shapely.get_coordinates(mid_j)], axis=1)
    )
    shrunk = (
        shapely.line_interpolate_point(connector, 0.1, normalized=True),
        shapely.line_interpolate_point(connector, 0.9, normalized=True),
    )
    connector = shapely.linestrings(
        np.stack([shapely.get_coordinates(shrunk[0]), shapely.get_coordinates(shrunk[1])], axis=1)
    )
    street = np.flatnonzero((rank > 0) & ~shapely.is_missing(sl))
    tree_all = shapely.STRtree(sl[street])
    ci, si = tree_all.query(connector, predicate="intersects")
    between = np.zeros(len(i), dtype=bool)
    if len(ci):
        other = street[si]
        third = (other != i[ci]) & (other != j[ci])
        hc = heading_at(
            sl[other],
            shapely.line_locate_point(
                sl[other], shapely.line_interpolate_point(connector[ci], 0.5, normalized=True)
            ),
        )
        hi_c = heading_at(sl[i[ci]], shapely.line_locate_point(sl[i[ci]], mid_i[ci]))
        cos_c = np.abs((hc * hi_c).sum(axis=1)) / np.maximum(
            np.hypot(*hc.T) * np.hypot(*hi_c.T), 1e-9
        )
        parallel = cos_c >= np.cos(np.radians(30))
        np.logical_or.at(between, ci[third & parallel], True)
    out = pd.DataFrame(
        {
            "i": i,
            "j": j,
            "gap_m": med,
            "name_sim": sim,
            "overlap_m": overlap,
            "both_oneway": both_oneway,
            "third_between": between,
            "both_named": (names[i] != "") & (names[j] != ""),
        }
    )
    return out[~out["third_between"]].reset_index(drop=True)


def sibling_city(dataset: str) -> dict:
    sib = detect_siblings(dataset)
    geo = detect_siblings(dataset, use_oneway=False)
    key = set(zip(sib["i"], sib["j"], strict=True))
    extra = [(a, b) not in key for a, b in zip(geo["i"], geo["j"], strict=True)]
    _, segments = load_networks(dataset)
    return {
        "dataset": dataset,
        "pairs": len(sib),
        "both_oneway": int(sib["both_oneway"].sum()),
        "both_named": int(sib["both_named"].sum()),
        "geometry_only_pairs": len(geo),
        "geometry_only_extra": int(np.sum(extra)),
        "segments": len(segments),
    }


def cmd_siblings(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(sibling_city, args.cities))
    print(pd.DataFrame(results).to_string())


STEPS["siblings"] = cmd_siblings


def cmd_sibling_sample(args: argparse.Namespace) -> None:
    """Draw detected pairs for inspection: 30 with one-way data, 18 found only without it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(SAMPLE_SEED + 1)
    picks = []
    for kind, n in (("oneway", 30), ("geometry_extra", 18)):
        pool = []
        for d in args.cities:
            sib = detect_siblings(d)
            if kind == "oneway":
                pool += [(d, int(a), int(b)) for a, b in zip(sib["i"], sib["j"], strict=True)]
            else:
                geo = detect_siblings(d, use_oneway=False)
                key = set(zip(sib["i"], sib["j"], strict=True))
                pool += [
                    (d, int(a), int(b))
                    for a, b in zip(geo["i"], geo["j"], strict=True)
                    if (a, b) not in key
                ]
        # Spread over cities: shuffle, then round robin.
        by_city: dict[str, list] = {}
        for item in (pool[k] for k in rng.permutation(len(pool))):
            by_city.setdefault(item[0], []).append(item)
        order = sorted(by_city)
        got = []
        while len(got) < n and any(by_city.values()):
            for d in order:
                if by_city[d] and len(got) < n:
                    got.append(by_city[d].pop())
        picks += [(kind, *g) for g in got]
    picks.sort(key=lambda x: (x[0], x[1]))
    folder = OUT / "siblings" / "sample"
    folder.mkdir(parents=True, exist_ok=True)
    text, cache = [], {}
    for page in range(int(np.ceil(len(picks) / 6))):
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        for ax, (n, (kind, d, a, b)) in zip(
            axes.ravel(), list(enumerate(picks))[page * 6 : page * 6 + 6]
        ):
            if d not in cache:
                roads, segments = load_networks(d)
                rl, sl = project(roads, segments)
                cache = {
                    d: (
                        segments,
                        rl,
                        sl,
                        shapely.STRtree(sl),
                        shapely.STRtree(rl),
                        np.load(OUT / "prep" / f"{d}_segment_travel.npy"),
                    )
                }
            segments, rl, sl, st, rt, travel = cache[d]
            mid = shapely.line_interpolate_point(sl[a], 0.5, normalized=True)
            span = 70.0
            box = shapely.box(mid.x - span, mid.y - span, mid.x + span, mid.y + span)
            for lines, tree, color in ((sl, st, "#bbbbbb"), (rl, rt, "#9ecae1")):
                for k in tree.query(box):
                    part = shapely.intersection(lines[k], box)
                    for g in getattr(part, "geoms", [part]):
                        if g.geom_type == "LineString" and not g.is_empty:
                            ax.plot(*g.xy, color=color, lw=1)
            for s_, color in ((a, "#2ca02c"), (b, "#ff7f0e")):
                ax.plot(*sl[s_].xy, color=color, lw=2.2)
                if travel[s_]:
                    p = sl[s_].interpolate(0.5, normalized=True)
                    q = sl[s_].interpolate(min(sl[s_].length, sl[s_].length / 2 + 4 * travel[s_]))
                    ax.annotate(
                        "",
                        xy=(q.x, q.y),
                        xytext=(p.x, p.y),
                        arrowprops=dict(arrowstyle="-|>", color=color),
                    )
            ax.set_xlim(mid.x - span, mid.x + span)
            ax.set_ylim(mid.y - span, mid.y + span)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.plot([mid.x - span + 5, mid.x - span + 25], [mid.y - span + 5] * 2, color="k", lw=2)
            na, nb = primary_name(segments["names"].iat[a]), primary_name(segments["names"].iat[b])
            ax.set_title(f"S{n} {kind} {d.split('_')[1]}\n{na[:28]} / {nb[:28]}", fontsize=9)
            ll = segments.geometry.iat[a].interpolate(0.5, normalized=True)
            text.append(
                f"S{n} {kind} {d} '{na}' {segments['class'].iat[a]}/{segments['subclass'].iat[a]} travel {travel[a]} | "
                f"'{nb}' {segments['class'].iat[b]}/{segments['subclass'].iat[b]} travel {travel[b]} | "
                f"{segments['id'].iat[a]} {segments['id'].iat[b]} | near {ll.y:.5f},{ll.x:.5f}"
            )
        for ax in axes.ravel()[len(picks[page * 6 : page * 6 + 6]) :]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(folder / f"page_{page:02d}.png", dpi=72)
        plt.close(fig)
    (folder / "pairs.txt").write_text("\n".join(text) + "\n")
    print(len(picks), "pairs drawn")


STEPS["sibling_sample"] = cmd_sibling_sample


def cmd_detector_vs_sample(args: argparse.Namespace) -> None:
    """How the sibling detector reads the 60 near-threshold cases judged by eye."""
    s = pd.read_csv(OUT / "sample" / "sample_with_verdicts.csv", index_col="case").rename(
        columns={"working_verdict": "verdict"}
    )
    rows = []
    for dataset, group in s.groupby("dataset"):
        c = load_prep(dataset)
        sample = pd.read_csv(OUT / "sample" / "sample.csv", index_col="case").loc[group.index]
        for variant, use in (("oneway", True), ("geometry", False)):
            sib = detect_siblings(dataset, use_oneway=use)
            key = set(zip(sib["i"], sib["j"], strict=True)) | set(
                zip(sib["j"], sib["i"], strict=True)
            )
            for case, row in sample.iterrows():
                a = int(c["seg_row"].iat[int(row["hi"])])
                b = int(c["seg_row"].iat[int(row["lo"])])
                rows.append(
                    {
                        "case": case,
                        "variant": variant,
                        "detected": (a, b) in key,
                        "verdict": group.at[case, "verdict"],
                        "kind": group.at[case, "kind"],
                    }
                )
    R = pd.DataFrame(rows)
    print(R.groupby(["variant", "verdict"])["detected"].agg(["sum", "count"]))
    print(R[R["detected"] & (R["verdict"] != "M")].groupby(["variant", "kind"]).size())
    print(R[~R["detected"] & (R["verdict"] == "M") & (R["variant"] == "oneway")]["case"].tolist())
    R.to_csv(OUT / "siblings" / "detector_vs_sample.csv", index=False)


STEPS["detector_vs_sample"] = cmd_detector_vs_sample


def link_diffs(variant: str, seed: int, cities: list[str]) -> pd.DataFrame:
    """Links a variant adds or removes against base, one seed, development-tile roads only."""
    rows = []
    for d in cities:
        folder = OUT / "links" / d
        if not (folder / f"{variant}_{seed}.parquet").exists():
            continue
        base = pd.read_parquet(folder / f"base_{seed}.parquet")
        var = pd.read_parquet(folder / f"{variant}_{seed}.parquet")
        c = load_prep(d)
        pos = pd.Series(np.arange(len(c)), index=c["row"].to_numpy())
        bl, vl = base["reason"].to_numpy() == "linked", var["reason"].to_numpy() == "linked"
        for change, hit in (("added", vl & ~bl), ("removed", bl & ~vl)):
            for r in np.flatnonzero(hit):
                if r not in pos.index:
                    continue  # candidates under 0.1 in every seed have no prep row
                p_ = int(pos[r])
                if c["test_tile"].iat[p_]:
                    continue
                rows.append(
                    {
                        "dataset": d,
                        "row": int(r),
                        "pos": p_,
                        "change": change,
                        "p": float(var["probability"].iat[r]),
                        "base_reason": base["reason"].iat[r],
                        "variant_reason": var["reason"].iat[r],
                        "overlap_m": float(c["s1"].iat[p_] - c["s0"].iat[p_]),
                    }
                )
    return pd.DataFrame(rows)


def render_links(table: pd.DataFrame, folder, title: str) -> None:
    """Draw each changed link: its road (blue), the segment (orange), the road's other links in
    the variant (green)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    text, cache = [], {}
    for page in range(int(np.ceil(len(table) / 6))):
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        chunk = table.iloc[page * 6 : page * 6 + 6]
        for ax, (n, row) in zip(axes.ravel(), chunk.iterrows()):
            d = row["dataset"]
            if d not in cache:
                roads, segments = load_networks(d)
                rl, sl = project(roads, segments)
                var = pd.read_parquet(OUT / "links" / d / f"{row['variant']}_{row['seed']}.parquet")
                cache = {
                    d: (
                        roads,
                        segments,
                        rl,
                        sl,
                        shapely.STRtree(sl),
                        shapely.STRtree(rl),
                        load_prep(d),
                        np.load(OUT / "prep" / f"{d}_segment_travel.npy"),
                        var,
                    )
                }
            roads, segments, rl, sl, st, rt, c, travel, var = cache[d]
            x = c.iloc[int(row["pos"])]
            road, seg = rl[int(x["road_row"])], sl[int(x["seg_row"])]
            mid = shapely.line_interpolate_point(road, (x["t0"] + x["t1"]) / 2)
            span = max(50.0, (x["t1"] - x["t0"]) / 2 + 25)
            box = shapely.box(mid.x - span, mid.y - span, mid.x + span, mid.y + span)
            for lines, tree, color in ((sl, st, "#bbbbbb"), (rl, rt, "#9ecae1")):
                for k in tree.query(box):
                    part = shapely.intersection(lines[k], box)
                    for g in getattr(part, "geoms", [part]):
                        if g.geom_type == "LineString" and not g.is_empty:
                            ax.plot(*g.xy, color=color, lw=1)
            ax.plot(*road.xy, color="#08519c", lw=2.5)
            same_road = c[(c["road_row"] == x["road_row"]).to_numpy()]
            linked = same_road[var["reason"].to_numpy()[same_road["row"].to_numpy()] == "linked"]
            for s_ in linked["seg_row"]:
                if s_ != x["seg_row"]:
                    ax.plot(*sl[int(s_)].xy, color="#2ca02c", lw=2)
            ax.plot(*seg.xy, color="#ff7f0e", lw=2.2)
            for s_ in [int(x["seg_row"]), *linked["seg_row"].astype(int)]:
                if travel[s_]:
                    p = sl[s_].interpolate(0.5, normalized=True)
                    q = sl[s_].interpolate(min(sl[s_].length, sl[s_].length / 2 + 4 * travel[s_]))
                    ax.annotate(
                        "",
                        xy=(q.x, q.y),
                        xytext=(p.x, p.y),
                        arrowprops=dict(arrowstyle="-|>", color="k"),
                    )
            ax.set_xlim(mid.x - span, mid.x + span)
            ax.set_ylim(mid.y - span, mid.y + span)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.plot([mid.x - span + 5, mid.x - span + 25], [mid.y - span + 5] * 2, color="k", lw=2)
            ax.set_title(
                f"D{n} {row['change']} {d.split('_')[1]} p {row['p']:.2f} {row['base_reason']}->{row['variant_reason']}",
                fontsize=9,
            )
            rn = primary_name(roads["names"].iat[int(x["road_row"])])
            sn = primary_name(segments["names"].iat[int(x["seg_row"])])
            text.append(
                f"D{n} {row['change']} {d} road '{rn}' {x['road_class']} | seg '{sn}' {x['seg_class']} travel {int(x['travel'])} left {x['left_mid']:+.1f} | p {row['p']:.2f} | {row['base_reason']} -> {row['variant_reason']} | overlap {row['overlap_m']:.0f} m"
            )
        for ax in axes.ravel()[len(chunk) :]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(folder / f"{title}_{page:02d}.png", dpi=72)
        plt.close(fig)
    (folder / f"{title}.txt").write_text("\n".join(text) + "\n")


def cmd_diffs(args: argparse.Namespace) -> None:
    variant = args.variant
    D = link_diffs(variant, 42, args.cities)
    print(f"{variant} vs base, seed 42, development-tile roads: {len(D)} changes")
    if not len(D):
        return
    print(D.groupby(["change", "base_reason", "variant_reason"]).size())
    print(D.groupby(["dataset", "change"]).size().unstack(fill_value=0))
    rng = np.random.default_rng(SAMPLE_SEED + 2)
    pick = []
    for change in ("added", "removed"):
        g = D[D["change"] == change]
        pick.append(g.iloc[rng.permutation(len(g))[: args.n]])
    sample = (
        pd.concat(pick)
        .assign(variant=variant, seed=42)
        .sort_values(["dataset", "change"])
        .reset_index(drop=True)
    )
    D.to_csv(OUT / "links" / f"diffs_{variant}_42.csv", index=False)
    render_links(sample, OUT / "links" / "review", variant)


STEPS["diffs"] = cmd_diffs


def cmd_new_competing(args: argparse.Namespace) -> None:
    """Competing links a variant adds (seed 42), drawn with the road's curated links."""
    from linking import city_context

    pr = reeval()
    out = []
    for d in args.cities:
        if not (OUT / "links" / d / f"{args.variant}_42.parquet").exists():
            continue
        city = city_context(d)
        pairs = city["pairs"]
        base = pd.read_parquet(OUT / "links" / d / "base_42.parquet")["reason"].to_numpy()
        var = pd.read_parquet(OUT / "links" / d / f"{args.variant}_42.parquet")
        vr = var["reason"].to_numpy()
        cb = set(pr.competing(np.flatnonzero(base == "linked"), city["curated"], pairs).tolist())
        cv = set(pr.competing(np.flatnonzero(vr == "linked"), city["curated"], pairs).tolist())
        c = load_prep(d)
        pos = pd.Series(np.arange(len(c)), index=c["row"].to_numpy())
        for r in sorted(cv - cb):
            out.append(
                {
                    "dataset": d,
                    "row": r,
                    "pos": int(pos.get(r, -1)),
                    "change": "competing",
                    "p": float(var["probability"].iat[r]),
                    "base_reason": base[r],
                    "variant_reason": vr[r],
                    "overlap_m": float(pairs["overlap_m"].iat[r]),
                    "variant": args.variant,
                    "seed": 42,
                }
            )
    T = pd.DataFrame(out)
    print(T.groupby("dataset").size())
    T = T[T["pos"] >= 0]
    rng = np.random.default_rng(SAMPLE_SEED + 3)
    T = T.iloc[rng.permutation(len(T))[: args.n]].sort_values("dataset").reset_index(drop=True)
    render_links(T, OUT / "links" / "review", f"{args.variant}_competing")


STEPS["new_competing"] = cmd_new_competing
