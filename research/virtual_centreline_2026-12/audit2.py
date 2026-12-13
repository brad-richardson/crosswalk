"""The audit of the segment-pairing runs (first gate of the second detector).

110 accepted development-tile runs, drawn by rule over the kinds of run the second detector
adds, each stratum uniform with a fixed seed. Strata are exclusive, taken in this order:

| Stratum | Rule | Runs |
|---|---|---|
| U | unnamed, closed (names agree over under half the run) | 20 |
| T | T-junction triangle island: named, under 60 m, wedge-heavy, closed at one end only; at the other the two sides end at different nodes 5-60 m apart, each touching a street that isn't a member | 10 |
| W | wedge-heavy: over half the run paired at more than 20 degrees | 20 |
| S1 | under 10 m, closed, named | 15 |
| S2 | 10-30 m, closed, named | 20 |
| L | 30 m or more, gap unsteady (IQR over 35% of the median) | 15 |
| X | 30 m or more, steady, the rest | 10 |

A frame that holds any test-tile road or segment is skipped (the next run in the stratum's
order is taken). A run is right when it is two carriageways of one road over at least 90% of
its length; a T-junction triangle is right when its two legs are one road's one-way legs and
open at 45 degrees or less (Brad, 2026-12-13).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shapely

HERE = Path(__file__).resolve().parent

QUOTA = {"U": 20, "T": 10, "W": 20, "S1": 15, "S2": 20, "L": 15, "X": 10}
FOOT = {"footway", "sidewalk", "path", "pedestrian", "steps", "crossing", "cycleway", "bridleway"}
_C: dict = {}


def context(dataset: str, tag: str = "v4") -> dict:
    if (dataset, tag) in _C:
        return _C[(dataset, tag)]
    import segruns
    from common import test_tile_roads

    f = segruns.city_runs(dataset, tag=tag)
    net, roads, segments, road_lines = segruns.load_network(dataset)
    D = f["detect"]
    T = f["samples"]
    s = T["s"].to_numpy()
    foot = shapely.get_coordinates(
        shapely.line_interpolate_point(D["lines"][T["q"].to_numpy()], D["pu"][s])
    )
    ok_r = ~shapely.is_missing(road_lines)
    c = {
        "f": f,
        "net": net,
        "road_lines": road_lines,
        "segments": segments,
        "xy": D["xy"][s],
        "foot": foot,
        "comp": T["comp"].to_numpy(),
        "ptree": shapely.STRtree(shapely.points(D["xy"][s])),
        "sidx": np.flatnonzero(net.ok),
        "stree": shapely.STRtree(net.lines[net.ok]),
        "ridx": np.flatnonzero(ok_r),
        "rtree": shapely.STRtree(road_lines[ok_r]),
        "road_test": test_tile_roads(dataset, roads),
        "seg_test": f["seg_test"],
    }
    _C[(dataset, tag)] = c
    return c


def _triangles(c: dict, R: pd.DataFrame) -> pd.Series:
    """Runs closed at one end whose other end meets a cross street at two different nodes."""
    f, net = c["f"], c["net"]
    SD = f["sides"]
    D = f["detect"]
    det_of = {int(s): i for i, s in enumerate(D["seg"])}
    lines_t = D["lines"]
    out = pd.Series(False, index=R.index)
    cand = R.index[(R["closed"] == 1) & (R["metres"] < 120)]
    for comp in cand:
        sd = SD[SD["comp"] == comp]
        members = set(sd["seg"])
        ends = {}
        for side in (0, 1):
            segs = [det_of[x] for x in sd.loc[sd["side"] == side, "seg"]]
            st = [
                tuple(np.round(shapely.get_coordinates(shapely.get_point(lines_t[x], 0))[0], 1))
                for x in segs
            ]
            en = [
                tuple(np.round(shapely.get_coordinates(shapely.get_point(lines_t[x], -1))[0], 1))
                for x in segs
            ]
            ends[side] = (set(st) - set(en), set(en) - set(st))  # path starts, path ends
        tps = f["tapers"]
        tp = tps[tps["comp"] == comp]
        node_pts = [
            tuple(
                np.round(shapely.get_coordinates(shapely.get_point(lines_t[det_of[a]], -1))[0], 1)
            )
            for a in tp["a"]
        ]
        # the open end: a path end of one side and a path start of the other, not the closure
        for s0, s1 in ((0, 1), (1, 0)):
            xe = [
                p
                for p in ends[s0][1]
                if all(np.hypot(p[0] - q[0], p[1] - q[1]) > 1 for q in node_pts)
            ]
            xs = [
                p
                for p in ends[s1][0]
                if all(np.hypot(p[0] - q[0], p[1] - q[1]) > 1 for q in node_pts)
            ]
            for p in xe:
                for q in xs:
                    d = np.hypot(p[0] - q[0], p[1] - q[1])
                    if not 5 <= d <= 60:
                        continue
                    touch = []
                    for pt in (p, q):
                        near = c["sidx"][
                            c["stree"].query(shapely.Point(pt), predicate="dwithin", distance=1.0)
                        ]
                        touch.append(any(n not in members and net.rank[n] > 0 for n in near))
                    if all(touch):
                        out[comp] = True
    return out


def strata(dataset: str) -> pd.DataFrame:
    c = context(dataset)
    R = c["f"]["runs"]
    R = R[R["accepted"] & ~R["test_tile"]].copy()
    named = R["agree_m"] >= 0.5 * R["metres"]
    closed = R["closed"] > 0
    tri = _triangles(c, R)
    st = pd.Series("X", index=R.index)
    st[(R["metres"] >= 30) & (R["spread"] > 0.35)] = "L"
    st[(R["metres"] >= 10) & (R["metres"] < 30) & closed & named] = "S2"
    st[(R["metres"] < 10) & closed & named] = "S1"
    wedgy = R["wide_m"] > 0.5 * R["metres"]
    st[wedgy] = "W"
    st[tri & wedgy & named & (R["metres"] < 60)] = "T"
    st[~named & closed] = "U"
    R["stratum"] = st
    R["named"] = named
    R["dataset"] = dataset
    return R.reset_index(names="comp")


def _frame(geoms, pad=30.0, minside=90.0, maxside=None):
    b = shapely.total_bounds(np.array(geoms, dtype=object))
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    side = max(b[2] - b[0], b[3] - b[1]) + 2 * pad
    side = max(side, minside)
    if maxside:
        side = min(side, maxside)
    return shapely.box(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)


def has_test(c: dict, box) -> bool:
    s = c["sidx"][c["stree"].query(box, predicate="intersects")]
    r = c["ridx"][c["rtree"].query(box, predicate="intersects")]
    return bool(c["seg_test"][s].any() or c["road_test"][r].any())


def _pl(ax, g, box, **kw):
    part = shapely.intersection(g, box)
    for x in shapely.get_parts(part):
        if x.geom_type == "LineString" and not x.is_empty:
            ax.plot(*x.xy, solid_capstyle="butt", **kw)


def _arrow(ax, line, color, box):
    part = shapely.intersection(line, box)
    parts = [x for x in shapely.get_parts(part) if x.geom_type == "LineString" and x.length > 6]
    for x in parts[:1]:
        p = x.interpolate(0.5, normalized=True)
        q = x.interpolate(min(x.length / 2 + 4, x.length))
        ax.annotate(
            "",
            xy=(q.x, q.y),
            xytext=(p.x, p.y),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=9),
        )


def panel(
    ax, dataset, box, title, focus=(), focus_roads=(), comps=None, extra=None, tag="v4", pairs=True
):
    """Overture black (one-way, with arrows) and grey; city lines light blue (``focus_roads``
    darker); ``focus`` segments red and orange by side; paired-sample connectors green for
    ``comps``, yellow for other runs. ``extra``: (line, colour) pairs drawn on top."""
    c = context(dataset, tag)
    net = c["net"]
    b = box.bounds
    for i in c["ridx"][c["rtree"].query(box, predicate="intersects")]:
        f = i in focus_roads
        _pl(
            ax,
            c["road_lines"][i],
            box,
            color="#1f6fd1" if f else "#7fc4ff",
            lw=6 if f else 5,
            alpha=0.75 if f else 0.5,
            zorder=1,
        )
    focus = dict(focus)
    for i in c["sidx"][c["stree"].query(box, predicate="intersects")]:
        if i in focus:
            continue
        cls = net.cls[i]
        if cls in FOOT:
            _pl(ax, net.lines[i], box, color="#bbbbbb", lw=0.6, ls=":", zorder=2)
        elif net.sub[i] == "link":
            _pl(ax, net.lines[i], box, color="#9b59b6", lw=1.3, ls="--", zorder=3)
        elif net.rank[i] == 0:
            _pl(ax, net.lines[i], box, color="#999999", lw=0.8, zorder=2)
        else:
            ow = net.travel[i] != 0
            _pl(
                ax,
                net.lines[i],
                box,
                color="#222222" if ow else "#777777",
                lw=1.4 if ow else 1.1,
                zorder=3,
            )
            if ow:
                ln = net.lines[i] if net.travel[i] > 0 else shapely.reverse(net.lines[i])
                _arrow(ax, ln, "#222222", box)
    cols = ["#e74c3c", "#e67e22", "#8e44ad"]
    for i, side in focus.items():
        col = cols[side if side in (0, 1) else 2]
        _pl(ax, net.lines[i], box, color=col, lw=2.6, zorder=5)
        if net.travel[i] != 0:
            ln = net.lines[i] if net.travel[i] > 0 else shapely.reverse(net.lines[i])
            _arrow(ax, ln, col, box)
    hit = c["ptree"].query(box, predicate="intersects") if pairs else np.zeros(0, dtype=int)
    for (x0, y0), (x1, y1), cc in zip(c["xy"][hit], c["foot"][hit], c["comp"][hit]):
        col = "#27ae60" if (comps is not None and cc in comps) else "#f1c40f"
        ax.plot([x0, x1], [y0, y1], color=col, lw=0.7, alpha=0.8, zorder=4)
    for line, col in extra or ():
        _pl(ax, line, box, color=col, lw=2.0, ls="--", zorder=6)
    ax.set_xlim(b[0], b[2])
    ax.set_ylim(b[1], b[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.plot([b[0] + 5, b[0] + 25], [b[1] + 5, b[1] + 5], color="k", lw=2)
    ax.text(b[0] + 5, b[1] + 8, "20 m", fontsize=6)
    ax.set_title(title, fontsize=7.5)


def page(cases: list[dict], path: Path, ncol: int = 3, size: float = 4.2) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(cases)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * size, nrow * size), dpi=95)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")
    for ax, cs in zip(axes, cases):
        panel(ax, **cs)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def draw(cities: list[str], seed: int, folder: Path, exclude: str = "") -> None:
    cut = {x for x in exclude.split(",") if x}
    folder.mkdir(parents=True, exist_ok=True)
    A = pd.concat([strata(d) for d in cities], ignore_index=True)
    A.drop(
        columns=[c for c in A.columns if A[c].dtype == object and c not in ("dataset", "stratum")]
    ).to_parquet(folder / "strata.parquet")
    print(
        A.groupby("stratum")
        .agg(runs=("comp", "size"), km=("metres", lambda s: round(s.sum() / 1000, 1)))
        .to_string()
    )
    print(A[A["stratum"] == "U"].groupby("dataset").size().to_string())
    rng = np.random.default_rng(seed)
    rec, k = [], 0
    for st, n in QUOTA.items():
        if st in cut:
            continue
        g = A[A["stratum"] == st]
        cases = []
        for j in rng.permutation(len(g)):
            row = g.iloc[j]
            c = context(row["dataset"])
            sd = c["f"]["sides"]
            sd = sd[sd["comp"] == row["comp"]]
            segs = dict(zip(sd["seg"], sd["side"]))
            tp = c["f"]["tapers"]
            tp = tp[tp["comp"] == row["comp"]]
            for x in set(tp["a"]) | set(tp["b"]):
                segs.setdefault(int(x), 2)
            box = _frame([c["net"].lines[i] for i in segs], maxside=450)
            if has_test(c, box):
                continue
            case = f"{st}{len(cases) + 1:02d}"
            title = (
                f"{case} {row['dataset'].split('_')[1]} {row['metres']:.0f} m gap {row['gap']:.1f} "
                f"angle {row['angle']:.0f}\n{'named' if row['named'] else 'unnamed'}, "
                f"closed {row['closed']}, spread {row['spread']:.2f}"
            )
            cases.append(
                {
                    "dataset": row["dataset"],
                    "box": box,
                    "title": title,
                    "focus": tuple(segs.items()),
                    "comps": {row["comp"]},
                }
            )
            rec.append(
                {
                    "case": case,
                    "stratum": st,
                    "dataset": row["dataset"],
                    "comp": int(row["comp"]),
                    "metres": round(float(row["metres"]), 1),
                    "gap": round(float(row["gap"]), 1),
                    "angle": round(float(row["angle"]), 1),
                    "named": bool(row["named"]),
                    "closed": int(row["closed"]),
                }
            )
            k += 1
            if len(cases) >= n:
                break
        for p in range(0, len(cases), 9):
            page(cases[p : p + 9], folder / f"audit_{st}_{p // 9 + 1}.png")
    pd.DataFrame(rec).to_csv(folder / "audit_sample.csv", index=False)
    print(len(rec), "runs drawn")


def report(verdicts: Path, folder: Path) -> None:
    """Stopping rule for each draw: 108 of 110 right; unnamed closed runs kept at 90%."""
    V = pd.read_csv(verdicts)
    for draw, runs in V.groupby("draw"):
        print(f"draw {draw}")
        print(runs.groupby("stratum")["verdict"].value_counts().unstack(fill_value=0).to_string())
        right = int((runs["verdict"] == "right").sum())
        print(f"right {right} of {len(runs)}; bar 108 of 110: {'pass' if right >= 108 else 'FAIL'}")
        u = runs[runs["stratum"] == "U"]
        if len(u):
            share = (u["verdict"] == "right").mean()
            print(f"unnamed closed: {share:.0%} right ({'keep' if share >= 0.9 else 'CUT'})")
        print(
            runs[runs["verdict"] != "right"][
                ["case", "dataset", "comp", "verdict", "note"]
            ].to_string()
        )


def removed(cities: list[str], old: str, new: str, seed: int, folder: Path, n: int = 20) -> None:
    """Runs accepted (development tiles) under ``old`` that ``new``'s loop guard takes away:
    their count, metres and exception-link coverage, and a drawing of all or ``n`` of them."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in cities:
        co, cn = context(d, old), context(d, new)
        newly = cn["f"]["loop"] & ~co["f"]["loop"]
        R = co["f"]["runs"]
        R = R[R["accepted"] & ~R["test_tile"]]
        sd = co["f"]["sides"]
        hit = set(sd.loc[newly[sd["seg"].to_numpy()], "comp"])
        for comp in sorted(hit & set(R.index)):
            rows.append(
                {
                    "dataset": d,
                    "comp": int(comp),
                    "metres": float(R.loc[comp, "metres"]),
                    "named": bool(R.loc[comp, "agree_m"] >= 0.5 * R.loc[comp, "metres"]),
                }
            )
    T = pd.DataFrame(rows)
    T.to_csv(folder / "removed.csv", index=False)
    print(f"removed runs {len(T)}, {T['metres'].sum() / 1000 if len(T) else 0:.2f} km")
    if not len(T):
        return
    print(T.groupby("dataset").size().to_string())
    order = rng.permutation(len(T))
    cases = []
    for j in order:
        row = T.iloc[j]
        c = context(row["dataset"], old)
        sd = c["f"]["sides"]
        sd = sd[sd["comp"] == row["comp"]]
        segs = dict(zip(sd["seg"], sd["side"]))
        box = _frame([c["net"].lines[i] for i in segs], pad=40, maxside=450)
        if has_test(c, box):
            continue
        case = f"RM{len(cases) + 1:02d}"
        T.loc[T.index[j], "case"] = case
        cases.append(
            {
                "dataset": row["dataset"],
                "box": box,
                "focus": tuple(segs.items()),
                "comps": {row["comp"]},
                "tag": old,
                "title": f"{case} {row['dataset'].split('_')[1]} {row['metres']:.0f} m",
            }
        )
        if len(cases) >= n:
            break
    for p in range(0, len(cases), 9):
        page(cases[p : p + 9], folder / f"removed_{p // 9 + 1}.png")
    T.to_csv(folder / "removed.csv", index=False)
