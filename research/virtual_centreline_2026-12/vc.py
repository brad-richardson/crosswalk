"""E6, virtual centrelines: one subcommand per step (steps 1 and 2 so far).

Run from the repository root, after #574's ``picker_reeval.py`` has filled its ``out/``
(``SPLIT_CW_REEVAL_OUT`` names another checkout's, as for #576):

    V=research/virtual_centreline_2026-12/vc.py
    nice -n 10 uv run python $V reproduce        # step 1: arm A against #574, junctions check
    nice -n 10 uv run python $V chains           # step 2: chains and runs per city
    nice -n 10 uv run python $V census           # step 2: runs against today's exception links
    nice -n 10 uv run python $V audit_draw       # step 2: draw 110 runs and 40 ends
    uv run python $V audit_report                # step 2: verdicts against stopping rule 1

Outputs go to ``out/`` (gitignored). #576's modules (``research/split_carriageways_2026-12``)
are imported by path and never write here or there: this script calls their functions only.
Nothing here changes ``engine/``, a model or a label.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLIT_CW = HERE.parent / "split_carriageways_2026-12"
if str(SPLIT_CW) not in sys.path:
    sys.path.insert(0, str(SPLIT_CW))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import FLOOR, SEEDS, cities, load_engine  # noqa: E402

OUT = HERE / "out"

# #574's engine run, mean of seeds 42-46 (its report; #576's base row).
A_TARGET = {"no": 5.8, "competing": 11.2, "match": 303.0, "links": 162_775}


# --- step 1: reproduce arm A -----------------------------------------------------------------


def real_segment_junctions(dataset: str):
    """Junctions of the real Overture segments (``links.find_junctions``), as WKB points in
    longitude and latitude for ``pick_links(segment_junctions=...)``.

    ``find_junctions`` works in metres, so each junction is mapped back to the segment end it
    was rounded from, and that end's own longitude and latitude is passed: projected again by
    ``pick_links`` it lands on the same point.
    """
    import shapely
    from common import load_networks, project
    from crosswalk_engine.links import find_junctions
    from scipy.spatial import cKDTree

    roads, segments = load_networks(dataset)
    _, sl = project(roads, segments)
    found = find_junctions(sl, segments["class"].to_numpy(object))
    ok = ~shapely.is_missing(sl)
    ends_m = np.concatenate(
        [shapely.get_coordinates(shapely.get_point(sl[ok], k)) for k in (0, -1)]
    )
    lonlat = segments.geometry.to_numpy()[ok]
    ends_ll = np.concatenate(
        [shapely.get_coordinates(shapely.get_point(lonlat, k)) for k in (0, -1)]
    )
    dist, at = cKDTree(ends_m).query(found)
    if len(found) and dist.max() > 0.1:
        raise SystemExit(f"{dataset}: a junction lies {dist.max():.2f} m from every segment end")
    return pd.DataFrame({"geometry": shapely.to_wkb(shapely.points(ends_ll[at]))})


def reproduce_city(dataset: str) -> dict:
    from crosswalk_engine.links import pick_links
    from linking import city_context, engine_inputs, measure

    inputs = engine_inputs(dataset)
    junctions = real_segment_junctions(dataset)
    city = city_context(dataset)
    rows = []
    folder = OUT / "arm_a" / dataset
    folder.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        engine = load_engine(dataset, seed)
        cached = engine["drop_reason"].fillna("linked").to_numpy()
        reasons = {}
        for name, extra in (("base", {}), ("real_junctions", {"segment_junctions": junctions})):
            table = inputs["table"].copy()
            table["probability"] = engine["probability"].to_numpy()
            table["physical_conflict"] = inputs["conflict"]
            every = pick_links(
                table,
                FLOOR,
                roads=inputs["networks"][0],
                segments=inputs["networks"][1],
                keep_dropped=True,
                **extra,
            )
            reasons[name] = every["drop_reason"].fillna("linked").to_numpy()
        pd.DataFrame({"reason": reasons["base"]}).to_parquet(folder / f"base_{seed}.parquet")
        m = measure(reasons["base"], city)
        m.pop("wrong_rows")
        rows.append(
            {
                "dataset": dataset,
                "seed": seed,
                **m,
                "differs_from_574": int((reasons["base"] != cached).sum()),
                "junctions_differ": int((reasons["real_junctions"] != reasons["base"]).sum()),
                "n_junctions": len(junctions),
            }
        )
    return {"dataset": dataset, "rows": rows}


def cmd_reproduce(args: argparse.Namespace) -> None:
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(reproduce_city, args.cities))
    T = pd.DataFrame([r for res in results for r in res["rows"]])
    (OUT / "arm_a").mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "arm_a" / "arm_a.csv", index=False)
    per_seed = T.groupby("seed")[["no", "no_m", "competing", "competing_m", "match", "links"]].sum()
    mean = per_seed.mean()
    print(per_seed.to_string())
    print("mean:", mean.round(1).to_dict())
    print("target:", A_TARGET)
    print("rows differing from #574's drop reasons:", int(T["differs_from_574"].sum()))
    print("rows changed by real-segment junctions:", int(T["junctions_differ"].sum()))
    ok = all(abs(mean[k] - v) < 0.05 for k, v in A_TARGET.items())
    print("arm A reproduces #574:", ok and int(T["differs_from_574"].sum()) == 0)


# --- step 2 ----------------------------------------------------------------------------------


def cmd_chains(args: argparse.Namespace) -> None:
    import chains

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(chains.city_runs_summary, args.cities))
    chains.report_runs(results, OUT / "chains")


def cmd_census(args: argparse.Namespace) -> None:
    import chains

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(chains.census_city, args.cities))
    chains.report_census(results, OUT / "census")


def cmd_audit_draw(args: argparse.Namespace) -> None:
    import sample

    sample.draw_audit(args.cities, args.seed, OUT / "audit")


def cmd_audit_report(args: argparse.Namespace) -> None:
    import sample

    sample.audit_report(HERE / "audit_verdicts.csv", OUT / "audit")


STEPS = {
    "reproduce": cmd_reproduce,
    "chains": cmd_chains,
    "census": cmd_census,
    "audit_draw": cmd_audit_draw,
    "audit_report": cmd_audit_report,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("step", choices=list(STEPS))
    parser.add_argument("cities", nargs="*")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261213, help="audit_draw: the draw's seed")
    args = parser.parse_args()
    args.cities = args.cities or cities()
    STEPS[args.step](args)


if __name__ == "__main__":
    main()
