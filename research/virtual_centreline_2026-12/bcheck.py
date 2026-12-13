"""Precision check of arm B's added links (seed 42): a blind draw for subagent judges.

300 of arm B's added links on development-tile roads, outside the 60 already drawn from arm C,
dealt to the 11 cities: every city gets min(15, available), the rest in proportion to the links
each added (largest remainder), uniform within a city (seed 20261216). A frame holding a
test-tile road or segment is skipped and the city's next link taken.

Each case is drawn blind: both networks' lines, the city line in question and the Overture
segment in question, and nothing about the arm, the route, the score, the road's other links,
the virtual line or the detector's pairs. ``cases.csv`` gives the judges the names, classes and
travel of the two lines. Verdicts (``bcheck_verdicts.csv``) follow the match-identity rubric:
``match``, ``no_match`` or ``unsure``; an added link judged ``no_match`` is wrong.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shapely

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
N = 300
MIN_CITY = 15
SEED = 20261216


def _quota(avail: dict[str, int]) -> dict[str, int]:
    q = {d: min(MIN_CITY, n) for d, n in avail.items()}
    left = N - sum(q.values())
    room = {d: avail[d] - q[d] for d in avail}
    total = sum(room.values())
    share = {d: left * room[d] / total if total else 0 for d in avail}
    for d in avail:
        q[d] += min(room[d], int(np.floor(share[d])))
    order = sorted(avail, key=lambda d: share[d] - np.floor(share[d]), reverse=True)
    while sum(q.values()) < N and any(q[d] < avail[d] for d in avail):
        for d in order:
            if sum(q.values()) < N and q[d] < avail[d]:
                q[d] += 1
    return q


SEED_B10 = 20261217  # arm B10's draw (the last round), after its rule was committed


def draw(
    cities: list[str],
    folder: Path,
    exclude: Path | list[Path],
    arm: str = "B",
    seed: int = SEED,
    prefix: str = "BC",
) -> None:
    import audit2
    import changes
    from common import load_networks

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cases").mkdir(exist_ok=True)
    files = [exclude] if isinstance(exclude, Path) else exclude
    seen = pd.concat([pd.read_csv(f, usecols=["dataset", "row"]) for f in files])
    seen = set(zip(seen["dataset"], seen["row"]))
    pools = {}
    for d in cities:
        C = changes._changes(d, arm)
        old = np.array([(d, r) in seen for r in C["row"]], dtype=bool)
        C = C[(C["kind"] == "added").to_numpy() & ~old]
        pools[d] = C.reset_index(drop=True)
    q = _quota({d: len(p) for d, p in pools.items()})
    print(pd.Series(q).to_string(), sum(q.values()))
    rng = np.random.default_rng(seed)
    rows = []
    # a city short of its quota (frames on test tiles) passes the rest to the biggest pools
    order = sorted(cities, key=lambda d: len(pools[d]) - q[d])
    for d in order:
        c = audit2.context(d)
        net = c["net"]
        roads, segs = load_networks(d)
        road_pos = {k: n for n, k in enumerate(roads["id"])}
        seg_pos = {k: n for n, k in enumerate(segs["id"])}
        rnames = roads["names"].to_numpy() if "names" in roads else np.full(len(roads), None)
        taken = 0
        for i in rng.permutation(len(pools[d])):
            if taken >= q[d]:
                break
            row = pools[d].iloc[i]
            r, s = road_pos[row["road"]], seg_pos[row["segment"]]
            rl = c["road_lines"][r]
            zoom, ctx = frames(rl, net.lines[s])
            if audit2.has_test(c, ctx):
                continue
            taken += 1
            case = f"{prefix}{len(rows) + 1:03d}"
            cases = [
                dict(
                    dataset=d,
                    box=b,
                    title=f"{case} {t}",
                    focus=((s, 0),),
                    focus_roads=(r,),
                    pairs=False,
                )
                for b, t in ((ctx, "context"), (zoom, "zoom"))
            ]
            audit2.page(cases, folder / "cases" / f"{case}.png", ncol=2, size=6.0)
            rows.append(
                {
                    "case": case,
                    "dataset": d,
                    "row": int(row["row"]),
                    "road": row["road"],
                    "segment": row["segment"],
                    "route": row["route"],
                    "road_names": rnames[r],
                    "road_class": roads["class"].iat[r] if "class" in roads else None,
                    "road_len_m": round(float(shapely.length(rl)), 1),
                    "seg_names": net.names[s],
                    "seg_class": net.cls[s],
                    "seg_subclass": net.sub[s],
                    "seg_oneway": "one-way (arrows show travel)" if net.travel[s] else "two-way",
                    "seg_len_m": round(float(net.length[s]), 1),
                }
            )
        print(d, taken)
        short = q[d] - taken
        if short > 0:
            spare = max(
                (x for x in cities if x not in {r["dataset"] for r in rows} and x != d),
                key=lambda x: len(pools[x]) - q[x],
                default=None,
            )
            if spare is not None:
                q[spare] += short
    pd.DataFrame(rows).to_csv(folder / "cases.csv", index=False)


NEAR_M = 30.0  # the parts of each line within this of the other are the overlap to show
NEAR_SHOWN = 0.95


def frames(road, seg) -> tuple:
    """Zoom and context frames on both lines; on their overlap when that frame would cut it.

    Frames are capped (400 and 700 m), so on a long city line the plain frame can miss a short
    segment. The first 300 images used the plain frame; 30 of them cut the overlap and were
    redrawn (``redraw``) and judged again from scratch.
    """
    import audit2

    near = [
        shapely.intersection(seg, shapely.buffer(road, NEAR_M)),
        shapely.intersection(road, shapely.buffer(seg, NEAR_M)),
    ]
    out = []
    for pad, lo, hi in ((30, 90, 400), (120, 300, 700)):
        box = audit2._frame([road, seg], pad=pad, minside=lo, maxside=hi)
        shown = [
            shapely.length(shapely.intersection(g, box)) / g.length
            for g in near
            if not g.is_empty and g.length > 0
        ]
        if shown and min(shown) < NEAR_SHOWN:
            box = audit2._frame(
                [g for g in near if not g.is_empty], pad=pad, minside=lo, maxside=hi
            )
        out.append(box)
    return tuple(out)


def redraw(folder: Path, ids: list[str]) -> None:
    """Draw the named cases again with ``frames`` (same pages, same style)."""
    import audit2
    from common import load_networks

    C = pd.read_csv(folder / "cases.csv")
    C = C[C["case"].isin(ids)]
    for d, g in C.groupby("dataset"):
        c = audit2.context(d)
        net = c["net"]
        roads, segs = load_networks(d)
        road_pos = {k: n for n, k in enumerate(roads["id"])}
        seg_pos = {k: n for n, k in enumerate(segs["id"])}
        for row in g.itertuples():
            r, s = road_pos[row.road], seg_pos[row.segment]
            zoom, ctx = frames(c["road_lines"][r], net.lines[s])
            if audit2.has_test(c, ctx):
                print(f"{row.case}: the new context frame holds a test tile; not drawn")
                continue
            cases = [
                dict(
                    dataset=d,
                    box=b,
                    title=f"{row.case} {t}",
                    focus=((s, 0),),
                    focus_roads=(r,),
                    pairs=False,
                )
                for b, t in ((ctx, "context"), (zoom, "zoom"))
            ]
            audit2.page(cases, folder / "cases" / f"{row.case}.png", ncol=2, size=6.0)
            print(row.case, "redrawn")


def kept(cities: list[str], arm: str = "B10", base: str = "B") -> pd.DataFrame:
    """Per city and seed: ``base``'s added links ``arm`` keeps, and the added segments' km."""
    from common import SEEDS, load_networks, test_tile_roads
    from linking import engine_inputs

    rows = []
    for d in cities:
        t = engine_inputs(d)["table"]
        roads, segs = load_networks(d)
        dev = ~test_tile_roads(d, roads)
        dev_row = t["id"].map(dict(zip(roads["id"], dev))).fillna(False).to_numpy(bool)
        seg_len = dict(
            zip(segs["id"], shapely.length(segs.to_crs(segs.estimate_utm_crs()).geometry))
        )
        for s in SEEDS:
            A = pd.read_parquet(OUT / "arm_a" / d / f"base_{s}.parquet")["reason"].to_numpy()
            add = {}
            for name in (base, arm):
                X = pd.read_parquet(OUT / "entity" / d / f"{name}_v4_{s}.parquet")
                L = X["reason"].to_numpy() == "linked"
                add[name] = L & (A != "linked") & dev_row
            km = {
                name: sum(seg_len.get(x, 0.0) for x in set(t["base_id"].to_numpy()[m])) / 1000
                for name, m in add.items()
            }
            rows.append(
                {
                    "dataset": d,
                    "seed": s,
                    f"{base}_added": int(add[base].sum()),
                    f"{arm}_added": int(add[arm].sum()),
                    "kept": int((add[base] & add[arm]).sum()),
                    f"{arm}_only": int((add[arm] & ~add[base]).sum()),
                    f"{base}_km": round(km[base], 2),
                    f"{arm}_km": round(km[arm], 2),
                }
            )
    return pd.DataFrame(rows)


def report(cases: Path, verdicts: Path) -> None:
    C = pd.read_csv(cases)
    V = pd.read_csv(verdicts)
    T = C.merge(V, on="case")
    tab = T.groupby("dataset")["final"].value_counts().unstack(fill_value=0)
    print(tab.to_string())
    n, k = len(T), int((T["final"] == "no_match").sum())
    from scipy.stats import beta

    upper = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    print(f"wrong {k} of {n}; unsure {int((T['final'] == 'unsure').sum())}")
    print(f"95% upper bound on the wrong rate (Clopper-Pearson, two-sided): {upper:.2%}")
    print(f"bar: at most 3 of 300 wrong: {'pass' if k <= 3 else 'FAIL'}")
