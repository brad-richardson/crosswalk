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


SEED_E2 = 20261218  # arm E2's draw, after its rule was committed


def draw_uniform(
    cities: list[str],
    folder: Path,
    exclude: list[Path],
    arm: str = "E2",
    tag: str = "v5",
    seed: int = SEED_E2,
    n: dict | None = None,
) -> None:
    """``n`` added and lost links of ``arm`` (seed 42), uniform over all cities' pools (no city
    quota), on development roads inside the footprint both arms are compared on. A link whose
    context frame holds a test tile is skipped and the next one taken. Cases of both kinds are
    numbered in one shuffled order (``EC001``...), so a case id doesn't say which kind it is."""
    import audit2
    import changes
    from common import load_networks

    n = n or {"added": 300, "lost": 60}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cases").mkdir(exist_ok=True)
    seen = pd.concat([pd.read_csv(f, usecols=["dataset", "row"]) for f in exclude])
    seen = set(zip(seen["dataset"], seen["row"]))
    pool = []
    for d in cities:
        C = changes._changes(d, arm, tag=tag)
        if not len(C):
            continue
        fp = pd.read_parquet(OUT / "entity" / d / f"{arm}_{tag}_42.parquet")["fp"].to_numpy()
        keep = fp[C["row"].to_numpy()] & ~np.array([(d, r) in seen for r in C["row"]], dtype=bool)
        pool.append(C[keep])
    pool = pd.concat(pool, ignore_index=True)
    print(pool.groupby(["kind", "dataset"]).size().unstack(0).to_string())
    rng = np.random.default_rng(seed)
    picked = []
    ctxs: dict = {}
    for kind, want in n.items():
        P = pool[pool["kind"] == kind].reset_index(drop=True)
        taken = 0
        for i in rng.permutation(len(P)):
            if taken >= want:
                break
            row = P.iloc[i]
            d = row["dataset"]
            if d not in ctxs:
                c = audit2.context(d)
                roads, segs = load_networks(d)
                ctxs[d] = (
                    c,
                    {k: x for x, k in enumerate(roads["id"])},
                    {k: x for x, k in enumerate(segs["id"])},
                    roads,
                )
            c, rp, sp, roads = ctxs[d]
            r, s = rp[row["road"]], sp[row["segment"]]
            zoom, ctx = frames(c["road_lines"][r], c["net"].lines[s])
            if audit2.has_test(c, ctx):
                continue
            taken += 1
            picked.append((row, r, s, zoom, ctx))
        print(kind, taken)
    order = rng.permutation(len(picked))
    rows = []
    for k, idx in enumerate(order):
        row, r, s, zoom, ctx = picked[idx]
        d = row["dataset"]
        c, _, _, roads = ctxs[d]
        net = c["net"]
        case = f"EC{k + 1:03d}"
        pages = [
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
        audit2.page(pages, folder / "cases" / f"{case}.png", ncol=2, size=6.0)
        rows.append(
            {
                "case": case,
                "kind": row["kind"],
                "dataset": d,
                "row": int(row["row"]),
                "road": row["road"],
                "segment": row["segment"],
                "route": row["route"],
                "road_names": roads["names"].iat[r] if "names" in roads else None,
                "road_class": roads["class"].iat[r] if "class" in roads else None,
                "road_len_m": round(float(shapely.length(c["road_lines"][r])), 1),
                "seg_names": net.names[s],
                "seg_class": net.cls[s],
                "seg_subclass": net.sub[s],
                "seg_oneway": "one-way (arrows show travel)" if net.travel[s] else "two-way",
                "seg_len_m": round(float(net.length[s]), 1),
            }
        )
    pd.DataFrame(rows).to_csv(folder / "cases.csv", index=False)


SEED_E2B = 20261219  # E2's second check (cities other than Singapore and Tunis)
E2B_N = 100
E2B_MIN = 5
E2B_SKIP = ("sg_singapore_roads", "tn_tunis_ml_roads")


def e2b_bar(n: int) -> int:
    """At most 1 wrong of 100; for a smaller pool the proportional count, rounded down."""
    return int(np.floor(n / 100 + 1e-9))


def _quota_n(avail: dict[str, int], n: int, mn: int) -> dict[str, int]:
    """Proportional to each city's pool, at least ``mn`` where the pool allows (largest
    remainder), ``n`` in all; the whole pool if it holds ``n`` or fewer."""
    if sum(avail.values()) <= n:
        return dict(avail)
    total = sum(avail.values())
    q = {d: min(avail[d], max(mn, int(np.floor(n * avail[d] / total)))) for d in avail}
    floor_ = {d: min(mn, avail[d]) for d in avail}
    while sum(q.values()) > n:  # minimums pushed it over: trim cities above their minimum
        d = max((x for x in q if q[x] > floor_[x]), key=lambda x: q[x] - n * avail[x] / total)
        q[d] -= 1
    share = {d: n * avail[d] / total - q[d] for d in avail}
    for d in sorted(avail, key=lambda x: share[x], reverse=True) * n:
        if sum(q.values()) >= n:
            break
        if q[d] < avail[d]:
            q[d] += 1
    return q


def e2b_population(cities: list[str], exclude: list[Path], tag: str = "v5") -> pd.DataFrame:
    """E2's added links over seeds 42-46 on the shared footprint (development roads), outside
    Singapore and Tunis, less every link drawn before. One row per (city, row)."""
    from common import SEEDS
    from linking import engine_inputs

    seen = pd.concat([pd.read_csv(f, usecols=["dataset", "row"]) for f in exclude])
    seen = set(zip(seen["dataset"], seen["row"]))
    out = []
    for d in cities:
        if d in E2B_SKIP:
            continue
        t = engine_inputs(d)["table"]
        hit: dict[int, list] = {}
        via: dict[int, bool] = {}
        for seed in SEEDS:
            A = pd.read_parquet(OUT / "arm_a" / d / f"base_{seed}.parquet")["reason"].to_numpy()
            X = pd.read_parquet(OUT / "entity" / d / f"E2_{tag}_{seed}.parquet")
            add = (X["reason"].to_numpy() == "linked") & (A != "linked") & X["fp"].to_numpy()
            for j in np.flatnonzero(add):
                hit.setdefault(int(j), []).append(seed)
                via.setdefault(int(j), bool(X["via"].iat[j]))
        for j, seeds in hit.items():
            if (d, j) in seen:
                continue
            out.append(
                {
                    "kind": "added",
                    "dataset": d,
                    "row": j,
                    "road": t["id"].iat[j],
                    "segment": t["base_id"].iat[j],
                    "route": "via_virtual" if via[j] else "rechosen",
                    "seeds": len(seeds),
                }
            )
    return pd.DataFrame(out)


def draw_e2b(cities: list[str], folder: Path, exclude: list[Path]) -> None:
    """E2's second check: ``E2B_N`` added links stratified by city (``_quota_n``). A link whose
    context frame holds a test tile is skipped and the city's next one taken. Cases ``FC001``..."""
    import audit2
    from common import load_networks

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cases").mkdir(exist_ok=True)
    pool = e2b_population(cities, exclude)
    avail = pool.groupby("dataset").size().to_dict()
    quota = _quota_n(avail, E2B_N, E2B_MIN)
    print(pd.DataFrame({"pool": avail, "quota": quota}).to_string(), "\npool", len(pool))
    pool.to_csv(folder / "population.csv", index=False)
    rng = np.random.default_rng(SEED_E2B)
    picked, ctxs = [], {}
    for d in sorted(quota):
        P = pool[pool["dataset"] == d].reset_index(drop=True)
        c = audit2.context(d)
        roads, segs = load_networks(d)
        rp = {k: x for x, k in enumerate(roads["id"])}
        sp = {k: x for x, k in enumerate(segs["id"])}
        ctxs[d] = (c, roads)
        taken = 0
        for i in rng.permutation(len(P)):
            if taken >= quota[d]:
                break
            row = P.iloc[i]
            r, s = rp[row["road"]], sp[row["segment"]]
            zoom, ctx = frames(c["road_lines"][r], c["net"].lines[s])
            if audit2.has_test(c, ctx):
                continue
            taken += 1
            picked.append((row, r, s, zoom, ctx))
        print(d, quota[d], taken)
    rows = []
    for k, idx in enumerate(rng.permutation(len(picked))):
        row, r, s, zoom, ctx = picked[idx]
        d = row["dataset"]
        c, roads = ctxs[d]
        net = c["net"]
        case = f"FC{k + 1:03d}"
        pages = [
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
        audit2.page(pages, folder / "cases" / f"{case}.png", ncol=2, size=6.0)
        rows.append(
            {
                "case": case,
                "kind": row["kind"],
                "dataset": d,
                "row": int(row["row"]),
                "road": row["road"],
                "segment": row["segment"],
                "route": row["route"],
                "seeds": int(row["seeds"]),
                "road_names": roads["names"].iat[r] if "names" in roads else None,
                "road_class": roads["class"].iat[r] if "class" in roads else None,
                "road_len_m": round(float(shapely.length(c["road_lines"][r])), 1),
                "seg_names": net.names[s],
                "seg_class": net.cls[s],
                "seg_subclass": net.sub[s],
                "seg_oneway": "one-way (arrows show travel)" if net.travel[s] else "two-way",
                "seg_len_m": round(float(net.length[s]), 1),
            }
        )
    pd.DataFrame(rows).to_csv(folder / "cases.csv", index=False)


def report_e2b(cases: Path, verdicts: Path) -> None:
    """Unsure counts as wrong; bar ``e2b_bar`` of the cases judged."""
    from scipy.stats import beta

    T = pd.read_csv(cases).merge(pd.read_csv(verdicts), on="case")
    print(T.groupby("dataset")["final"].value_counts().unstack(fill_value=0).to_string())
    k, n_ = int((T["final"] != "match").sum()), len(T)
    upper = beta.ppf(0.975, k + 1, n_ - k) if k < n_ else 1.0
    print(
        f"wrong {int((T['final'] == 'no_match').sum())}, unsure "
        f"{int((T['final'] == 'unsure').sum())}, counted wrong {k} of {n_}; 95% upper bound "
        f"{upper:.2%}; bar {e2b_bar(n_)}: {'PASS' if k <= e2b_bar(n_) else 'FAIL'}"
    )


def report_e2(cases: Path, verdicts: Path) -> None:
    """Added links: no_match or unsure counts as wrong (bar 3 of 300). Lost links: a match
    lost is a right link lost (the audit's bar: at most 6 of 60)."""
    from scipy.stats import beta

    T = pd.read_csv(cases).merge(pd.read_csv(verdicts), on="case")
    for kind in ("added", "lost"):
        K = T[T["kind"] == kind]
        print(kind, len(K))
        print(K.groupby("dataset")["final"].value_counts().unstack(fill_value=0).to_string())
    A = T[T["kind"] == "added"]
    k, n_ = int((A["final"] != "match").sum()), len(A)
    upper = beta.ppf(0.975, k + 1, n_ - k) if k < n_ else 1.0
    print(
        f"added: wrong {int((A['final'] == 'no_match').sum())}, unsure "
        f"{int((A['final'] == 'unsure').sum())}, counted wrong {k} of {n_}; "
        f"95% upper bound {upper:.2%}; bar 3: {'PASS' if k <= 3 else 'FAIL'}"
    )
    Lo = T[T["kind"] == "lost"]
    right = int((Lo["final"] != "no_match").sum())
    print(
        f"lost: {right} of {len(Lo)} were right links or unsure ({right / max(len(Lo), 1):.0%}); "
        f"the audit's bar is 6 of 60 (10%)"
    )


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
