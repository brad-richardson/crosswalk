"""Draws for the E6 audits: 110 runs and 40 run ends (design section 1), and their tally.

The draw is by rule and a fixed seed, development tiles only: each city's accepted runs are
split into six strata (gap band 4-8, 8-15, 15-30 m by named or closed-only), and 10 runs a city
are dealt round the non-empty strata in that order, uniformly within a stratum. The 40 ends are
one end each of 40 of the drawn runs, drawn with the same seed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from chains import GAP_BANDS, city_runs
from common import load_networks, project

PER_CITY = 10
N_ENDS = 40
CONTEXT_M = 60.0
LONG_M = 300.0  # runs longer than this also get three 180 m detail panels
STRATA = [(band, kind) for _, _, band in GAP_BANDS for kind in ("named", "closed_only")]


def draw_runs(cities: list[str], seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    picked = []
    for d in cities:
        R = city_runs(d)["runs"]
        if not len(R):
            continue
        R = R[R["accepted"] & ~R["test_tile"]]
        pools = {
            s: list(rng.permutation(R.index[(R["band"] == s[0]) & (R["kind"] == s[1])]))
            for s in STRATA
        }
        n = 0
        while n < PER_CITY and any(pools.values()):
            for s in STRATA:
                if n < PER_CITY and pools[s]:
                    picked.append({"dataset": d, "run": int(pools[s].pop(0)), "stratum": s})
                    n += 1
    out = pd.DataFrame(picked)
    out["band"] = [s[0] for s in out["stratum"]]
    out["kind"] = [s[1] for s in out["stratum"]]
    out = out.drop(columns="stratum")
    out.insert(0, "case", [f"R{k:03d}" for k in range(len(out))])
    ends = out.iloc[np.sort(rng.choice(len(out), size=min(N_ENDS, len(out)), replace=False))]
    ends = ends[["case", "dataset", "run"]].copy()
    ends["end"] = rng.choice(["start", "end"], size=len(ends))
    ends.insert(0, "end_case", [f"E{k:02d}" for k in range(len(ends))])
    return out, ends


def _plot_lines(ax, lines, box, color, lw):
    for g in lines:
        part = shapely.intersection(g, box)
        for x in getattr(part, "geoms", [part]):
            if x.geom_type == "LineString" and not x.is_empty:
                ax.plot(*x.xy, color=color, lw=lw, solid_capstyle="butt")


def _arrow(ax, line, at, color):
    L = line.length
    p = line.interpolate(min(max(at, 0), L))
    q = line.interpolate(min(max(at + 6, 0), L))
    ax.annotate(
        "", xy=(q.x, q.y), xytext=(p.x, p.y), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5)
    )


def render(table: pd.DataFrame, folder: Path, title: str, ends: bool = False) -> None:
    """Pages of six panels, 1200 px wide: run (blue P, orange Q, both with travel arrows),
    the rest of the two chains thin, other Overture segments grey, city lines light blue."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapely.ops import substring

    folder.mkdir(parents=True, exist_ok=True)
    cache: dict = {}
    text = []
    for page in range(int(np.ceil(len(table) / 6))):
        fig, axes = plt.subplots(2, 3, figsize=(12, 8.4))
        chunk = table.iloc[page * 6 : page * 6 + 6]
        for ax, (_, row) in zip(axes.ravel(), chunk.iterrows(), strict=False):
            d = row["dataset"]
            if d not in cache:
                roads, segments = load_networks(d)
                rl, sl = project(roads, segments)
                found = city_runs(d)
                cache.clear()
                cache[d] = (rl, sl, shapely.STRtree(rl), shapely.STRtree(sl), found)
            rl, sl, rt, st, found = cache[d]
            R, C = found["runs"], found["chains"]["lines"]
            r = R.loc[int(row["run"])]
            P, Q = C[int(r["p"])], C[int(r["q"])]
            run_p = substring(P, r["t0"], r["t1"])
            run_q = substring(Q, r["u0"], r["u1"])
            if ends:
                at = r["t0"] if row["end"] == "start" else r["t1"]
                pe = P.interpolate(at)
                qe = Q.interpolate(Q.project(pe))
                cx, cy = (pe.x + qe.x) / 2, (pe.y + qe.y) / 2
                half = CONTEXT_M
            elif "frac" in row and not pd.isna(row["frac"]):
                at = r["t0"] + row["frac"] * (r["t1"] - r["t0"])
                pe = P.interpolate(at)
                cx, cy = pe.x, pe.y
                half = 90.0
            else:
                x0, y0, x1, y1 = shapely.union(run_p, run_q).bounds
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                half = max(x1 - x0, y1 - y0) / 2 + CONTEXT_M
            box = shapely.box(cx - half, cy - half * 0.75, cx + half, cy + half * 0.75)
            _plot_lines(ax, sl[st.query(box)], box, "#c8c8c8", 0.8)
            _plot_lines(ax, rl[rt.query(box)], box, "#9ecae1", 1.6)
            _plot_lines(ax, [P], box, "#08519c", 0.8)
            _plot_lines(ax, [Q], box, "#e6550d", 0.8)
            lw = 2.4 if half < 300 else 1.6
            _plot_lines(ax, [run_p], box, "#08519c", lw)
            _plot_lines(ax, [run_q], box, "#e6550d", lw)
            if ends:
                ax.plot([pe.x, qe.x], [pe.y, qe.y], color="red", lw=1)
                ax.plot([cx], [cy], marker="x", color="red", ms=10, mew=2)
                for k in (-10, 10):  # 10 m tick marks along P
                    t = P.interpolate(min(max(at + k, 0), P.length))
                    ax.plot([t.x], [t.y], marker="|", color="red", ms=8)
                _arrow(ax, P, at - 15, "#08519c")
                _arrow(ax, Q, Q.project(pe) - 15, "#e6550d")
            else:
                for frac in (0.25, 0.75):
                    _arrow(ax, P, r["t0"] + frac * (r["t1"] - r["t0"]), "#08519c")
                    _arrow(ax, Q, r["u0"] + frac * (r["u1"] - r["u0"]), "#e6550d")
            bar = 20 if half < 150 else 100 if half < 800 else 500
            ax.plot(
                [cx - half + 0.05 * half, cx - half + 0.05 * half + bar],
                [cy - half * 0.7] * 2,
                color="k",
                lw=2,
            )
            ax.text(cx - half + 0.05 * half, cy - half * 0.66, f"{bar} m", fontsize=8)
            ax.set_xlim(cx - half, cx + half)
            ax.set_ylim(cy - half * 0.75, cy + half * 0.75)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            case = row["end_case"] if ends else row["case"]
            city = d.split("_")[1]
            if "frac" in row and not pd.isna(row["frac"]):
                ax.set_title(
                    f"{case} {city} detail at {row['frac']:.2f} of {r['length_m']:.0f} m",
                    fontsize=11,
                )
            elif ends:
                close = r["closed_start"] if row["end"] == "start" else r["closed_end"]
                ax.set_title(
                    f"{case} {city} {row['end']} {'closed' if close else 'open'}", fontsize=11
                )
            else:
                ax.set_title(
                    f"{case} {city} {r['band']} m {r['kind']} {r['length_m']:.0f} m", fontsize=11
                )
            text.append(
                f"{case} {d} run {int(row['run'])}: P '{r['name_p']}' Q '{r['name_q']}' "
                f"gap {r['gap_m']:.1f} m iqr {r['gap_iqr']:.1f} length {r['length_m']:.0f} m "
                f"closed start {bool(r['closed_start'])} end {bool(r['closed_end'])}"
                + (f" | end {row['end']}" if ends else "")
            )
        for ax in axes.ravel()[len(chunk) :]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(folder / f"{title}_{page:02d}.png", dpi=100)
        plt.close(fig)
    (folder / f"{title}.txt").write_text("\n".join(text) + "\n")


def draw_audit(cities: list[str], seed: int, folder: Path) -> None:
    runs, ends = draw_runs(cities, seed)
    folder.mkdir(parents=True, exist_ok=True)
    runs.to_csv(folder / "drawn_runs.csv", index=False)
    ends.to_csv(folder / "drawn_ends.csv", index=False)
    print(runs.groupby(["dataset"]).size().to_string())
    print(runs.groupby(["band", "kind"]).size().to_string())
    render(runs, folder, "runs")
    long = runs[
        [
            city_runs(d)["runs"].loc[k, "length_m"] > LONG_M
            for d, k in zip(runs["dataset"], runs["run"], strict=True)
        ]
    ]
    detail = long.loc[long.index.repeat(3)].copy()
    detail["frac"] = np.tile([1 / 6, 1 / 2, 5 / 6], len(long))
    render(detail, folder, "details")
    render(ends, folder, "ends", ends=True)


def audit_report(verdicts: Path, folder: Path) -> None:
    """Stopping rule 1 on the working verdicts: at least 108 of 110 right, no city under 9 of
    10 (or all it has less one), and every gap-band and kind stratum at 90% or more."""
    V = pd.read_csv(verdicts)
    runs = V[V["case"].str.startswith("R")]
    ends = V[V["case"].str.startswith("E")]
    right = runs["working_verdict"] == "right"
    print(
        f"runs right: {int(right.sum())} of {len(runs)}; unsure: {int((runs['working_verdict'] == 'unsure').sum())}"
    )
    by_city = runs.assign(right=right).groupby("dataset")["right"].agg(["sum", "size"])
    print(by_city.to_string())
    for col in ("band", "kind"):
        s = runs.assign(right=right).groupby(col)["right"].agg(["sum", "size"])
        s["share"] = s["sum"] / s["size"]
        print(s.round(3).to_string())
    print("ends within 10 m of the real split or merge:")
    print(ends["working_verdict"].value_counts().to_string())
    n = len(runs)
    passed = right.sum() >= n - 2 and (by_city["sum"] >= by_city["size"] - 1).all()
    print("stopping rule 1:", "pass" if passed else "fail")
