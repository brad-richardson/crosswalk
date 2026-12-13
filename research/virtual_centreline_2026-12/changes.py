"""Drawn sample of the links arm C changes (seed 42, development-tile roads).

60 added and 60 lost links, dealt round the cities in turn, uniform within a city (fixed
seed). Selection uses only "this link changed". A frame holding a test-tile road or segment
is skipped. Each panel shows the road (dark blue), the changed link's segment (red), the
road's other links in the arm (orange) and in arm A (thin dashed purple), and the virtual
piece it came through, if any (green dashed).

Verdicts (``change_verdicts.csv``, working judgements, not labels):
- added: ``right`` (the segment carries the road over the stretch: one carriageway of a
  divided road drawn as one centreline counts), ``wrong``, ``unsure``;
- lost: ``second_carriageway`` (a true carriageway link that is now missing),
  ``right_other`` (a right link of another kind), ``wrong`` (well lost), ``unsure``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
N = 60
SEED = 42


def _changes(dataset: str, arm: str, tag: str = "v4") -> pd.DataFrame:
    import segruns
    from common import load_networks, test_tile_roads
    from linking import engine_inputs

    t = engine_inputs(dataset)["table"]
    roads, segs = load_networks(dataset)
    dev = ~test_tile_roads(dataset, roads)
    dev_row = t["id"].map(dict(zip(roads["id"], dev))).fillna(False).to_numpy(bool)
    A = (
        pd.read_parquet(OUT / "arm_a" / dataset / f"base_{SEED}.parquet")["reason"].to_numpy()
        == "linked"
    )
    X = pd.read_parquet(OUT / "entity" / dataset / f"{arm}_{tag}_{SEED}.parquet")
    L = X["reason"].to_numpy() == "linked"
    f = segruns.city_runs(dataset, tag=tag)
    R = f["runs"]
    ok = R.index[R["accepted"] & ~R["test_tile"]]
    sd = f["sides"]
    member = set(segs["id"].to_numpy()[sd.loc[sd["comp"].isin(ok), "seg"].to_numpy()])
    rows = []
    for kind, mask in (("added", L & ~A & dev_row), ("lost", A & ~L & dev_row)):
        for j in np.flatnonzero(mask):
            route = (
                ("via_virtual" if X["via"].iat[j] else "rechosen")
                if kind == "added"
                else ("run_member" if t["base_id"].iat[j] in member else "outside_runs")
            )
            rows.append(
                {
                    "kind": kind,
                    "dataset": dataset,
                    "row": int(j),
                    "road": t["id"].iat[j],
                    "segment": t["base_id"].iat[j],
                    "route": route,
                }
            )
    return pd.DataFrame(rows)


def draw(cities: list[str], seed: int, folder: Path, arm: str = "C") -> None:
    import audit2
    import virtual
    from common import load_engine

    folder.mkdir(parents=True, exist_ok=True)
    C = pd.concat([_changes(d, arm) for d in cities], ignore_index=True)
    C.to_csv(folder / f"changes_{arm}.csv", index=False)
    print(C.groupby(["kind", "route"]).size().to_string())
    print(C.groupby(["kind", "dataset"]).size().unstack(0).to_string())
    rng = np.random.default_rng(seed)
    rec = []
    for kind in ("added", "lost"):
        g = C[C["kind"] == kind]
        pools = {d: list(rng.permutation(g.index[g["dataset"] == d])) for d in cities}
        cases = []
        while len(cases) < N and any(pools.values()):
            for d in cities:
                if len(cases) >= N or not pools[d]:
                    continue
                i = pools[d].pop(0)
                row = C.loc[i]
                c = audit2.context(d)
                net = c["net"]
                seg_pos = {k: n for n, k in enumerate(c["segments"]["id"])}
                from common import load_networks

                roads, _ = load_networks(d)
                road_pos = {k: n for n, k in enumerate(roads["id"])}
                r = road_pos[row["road"]]
                s = seg_pos[row["segment"]]
                box = audit2._frame(
                    [c["road_lines"][r], net.lines[s]], pad=35, minside=110, maxside=400
                )
                if audit2.has_test(c, box):
                    continue

                t = _table(d)
                A = (
                    pd.read_parquet(OUT / "arm_a" / d / f"base_{SEED}.parquet")["reason"].to_numpy()
                    == "linked"
                )
                X = (
                    pd.read_parquet(OUT / "entity" / d / f"{arm}_v4_{SEED}.parquet")[
                        "reason"
                    ].to_numpy()
                    == "linked"
                )
                same = np.flatnonzero(t["id"].to_numpy() == row["road"])
                other_x = [seg_pos[t["base_id"].iat[j]] for j in same if X[j] and j != row["row"]]
                other_a = [seg_pos[t["base_id"].iat[j]] for j in same if A[j] and j != row["row"]]
                extra = [(net.lines[x], "#8e44ad") for x in other_a]
                p = load_engine(d, SEED)["probability"].iat[row["row"]]
                if row["route"] == "via_virtual":
                    V = virtual.city_virtual(d)["pieces"]
                    MM = virtual.city_virtual(d)["members"]
                    vids = set(MM.loc[MM["seg"] == s, "vid"])
                    extra += [(gm, "#16a085") for gm in V.loc[V["vid"].isin(vids), "geometry_m"]]
                focus = [(s, 0)] + [(x, 1) for x in other_x if x != s]
                case = f"{'AD' if kind == 'added' else 'LO'}{len(cases) + 1:02d}"
                title = f"{case} {d.split('_')[1]} {row['route']} p={p:.2f}\nroad {str(row['road'])[:18]}"
                cases.append(
                    {
                        "dataset": d,
                        "box": box,
                        "title": title,
                        "focus": tuple(focus),
                        "focus_roads": (r,),
                        "extra": extra,
                    }
                )
                rec.append({"case": case, **row.to_dict(), "p": round(float(p), 3)})
        for k in range(0, len(cases), 9):
            audit2.page(cases[k : k + 9], folder / f"{kind}_{k // 9 + 1}.png")
    pd.DataFrame(rec).to_csv(folder / "change_sample.csv", index=False)


_T: dict = {}


def _table(d: str) -> pd.DataFrame:
    if d not in _T:
        from linking import engine_inputs

        _T[d] = engine_inputs(d)["table"][["id", "base_id"]]
    return _T[d]


def report(verdicts: Path, folder: Path) -> None:
    V = pd.read_csv(verdicts)
    print(V.groupby(["kind", "route"])["verdict"].value_counts().unstack(fill_value=0).to_string())
    add = V[V["kind"] == "added"]
    lost = V[V["kind"] == "lost"]
    print(f"added wrong {int((add['verdict'] == 'wrong').sum())} of {len(add)} (bar: 2 or fewer)")
    sc = int((lost["verdict"] == "second_carriageway").sum())
    print(f"lost second carriageways {sc} of {len(lost)} (bar: a third or fewer)")
