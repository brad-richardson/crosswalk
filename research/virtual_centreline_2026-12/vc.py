"""E6, virtual centrelines: one subcommand per step.

Run from the repository root, after #574's ``picker_reeval.py`` has filled its ``out/``
(``SPLIT_CW_REEVAL_OUT`` names another checkout's, as for #576):

    V=research/virtual_centreline_2026-12/vc.py
    nice -n 10 uv run python $V reproduce        # step 1: arm A against #574, junctions check
    nice -n 10 uv run python $V chains           # step 2: chains and runs per city
    nice -n 10 uv run python $V census           # step 2: runs against today's exception links
    nice -n 10 uv run python $V audit_draw       # step 2: draw 110 runs and 40 ends
    uv run python $V audit_report                # step 2: verdicts against stopping rule 1

The second detector (segment pairing, after the review of #581):

    nice -n 10 uv run python $V segruns              # runs per city (about 20 s)
    nice -n 10 uv run python $V segcensus            # runs against today's exception links
    nice -n 10 uv run --extra dev python $V audit2_draw --seed 20261214   # 110 runs
    uv run python $V audit2_report                   # the draws against the 108-of-110 bar
    nice -n 10 uv run python $V audit2_removed --seed 20261215   # runs the second revision removes

Linking through virtual centrelines (after the audit passed):

    nice -n 10 uv run python $V virtual              # pieces, scores, gates per city
    nice -n 10 uv run python $V arms                 # arms B, C, C0, R x 5 seeds
    nice -n 10 uv run --extra dev python $V change_draw   # 60 added, 60 lost links (arm C)
    uv run python $V change_report                   # verdicts against stopping rules 3 and 4
    nice -n 10 uv run --extra dev python $V bcheck_draw   # 300 added links of arm B
    nice -n 10 uv run --extra dev python $V bcheck_redraw BC051 ...   # cases whose frame cut the overlap
    uv run python $V bcheck_report                   # their verdicts against 3 of 300
    nice -n 10 uv run python $V arms --arms B,B10 --arms-out arms_b10.json   # the last round
    nice -n 10 uv run python $V b10_kept             # B's added links that B10 keeps, and km
    nice -n 10 uv run --extra dev python $V b10_draw # 300 added links of B10 (fixed frames)
    uv run python $V b10_report                      # their verdicts against 3 of 300
    nice -n 10 uv run python $V e2                   # arm E2 x 5 seeds (v5 runs; from AUDIT.md)
    nice -n 10 uv run --extra dev python $V e2_draw  # 300 added + 60 lost, uniform (seed 20261218)
    uv run python $V e2_report                       # added against 3 of 300, lost against 6 of 60
    nice -n 10 uv run --extra dev python $V e2b_draw # second check: 100 outside SG/TN (20261219)
    uv run python $V e2b_report                      # against 1 of 100
    nice -n 10 uv run python $V e2_diag              # rule 4 extension on/off (diagnosis only)

Arm D (``armd.py``: E5's twin with the E6 tag, on arm B's linking):

    nice -n 10 uv run python $V armd_tag --data-dir DATA   # DATA: a checkout's data/
    nice -n 10 uv run python $V armd_pairs                 # pair level, LORO, 5 seeds
    nice -n 10 uv run python $V armd_links                 # twin models, #574's linking
    nice -n 10 uv run python $V armd_arms                  # arm D against arm A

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


# --- second detector (segment pairing) and its audit ----------------------------------------


def _segruns_city(dataset: str) -> dict:
    import segruns

    f = segruns.city_runs(dataset)
    R = f["runs"]
    dev = R[~R["test_tile"]]
    acc = dev[dev["accepted"]]
    named = acc["agree_m"] >= 0.5 * acc["metres"]
    return {
        "dataset": dataset,
        "runs": len(dev),
        "accepted": len(acc),
        "km": round(acc["metres"].sum() / 1000, 1),
        "short_closed": int((acc["metres"] < 30).sum()),
        "unnamed_closed": int((~named).sum()),
        "wedge_heavy": int((acc["wide_m"] > 0.5 * acc["metres"]).sum()),
        "hand_left": f["hand_left"],
        "left_share": round(f["left_share"], 3),
    }


def cmd_segruns(args: argparse.Namespace) -> None:
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_segruns_city, args.cities))
    T = pd.DataFrame(rows)
    (OUT / "segruns").mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "segruns" / "summary.csv", index=False)
    print(T.to_string())
    print(
        T[["runs", "accepted", "km", "short_closed", "unnamed_closed", "wedge_heavy"]]
        .sum()
        .to_dict()
    )


def cmd_segcensus(args: argparse.Namespace) -> None:
    import segcensus

    segcensus.report(args.cities, OUT / "segruns")


def cmd_audit2_draw(args: argparse.Namespace) -> None:
    import audit2

    audit2.draw(args.cities, args.seed, OUT / "audit2" / f"seed{args.seed}", exclude=args.exclude)


def cmd_audit2_report(args: argparse.Namespace) -> None:
    import audit2

    audit2.report(HERE / "audit2_verdicts.csv", OUT / "audit2")


def cmd_audit2_removed(args: argparse.Namespace) -> None:
    import audit2

    audit2.removed(args.cities, "v3", "v4", args.seed, OUT / "audit2" / "removed_v4")


# --- linking through virtual centrelines (stage 2, steps 3-5) ------------------------------


def _virtual_city(dataset: str) -> dict:
    import entity
    import virtual
    import vscore

    V = virtual.city_virtual(dataset)["pieces"]
    S = vscore.city_scores(dataset)
    G = entity.gates(dataset)
    row = {"dataset": dataset, "pieces": len(V), "km": round(V["length"].sum() / 1000, 1)}
    row["v_rows"] = len(S)
    row["free_ok"] = int(G["free_ok"].sum())
    for seed in SEEDS:
        row[f"fits_{seed}"] = int((G["free_ok"].to_numpy() & (S[f"p_{seed}"] >= 0.8)).sum())
    return row


def cmd_virtual(args: argparse.Namespace) -> None:
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        T = pd.DataFrame(list(pool.map(_virtual_city, args.cities)))
    (OUT / "entity").mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "entity" / "virtual.csv", index=False)
    print(T.to_string())


def _arms_city(job: tuple) -> list[dict]:
    import entity

    dataset, arms = job
    return entity.run_city(dataset, arms=arms)


def cmd_arms(args: argparse.Namespace) -> None:
    import json

    import report

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(c, tuple(args.arms.split(","))) for c in args.cities]
        rows = [r for city in pool.map(_arms_city, jobs) for r in city]
    (OUT / "entity").mkdir(parents=True, exist_ok=True)
    (OUT / "entity" / args.arms_out).write_text(json.dumps(rows, default=str))
    report.arms(rows, OUT / "entity")


def cmd_change_draw(args: argparse.Namespace) -> None:
    import changes

    changes.draw(args.cities, changes.SEED, OUT / "changes", arm="C")


def cmd_change_report(args: argparse.Namespace) -> None:
    import changes

    changes.report(HERE / "change_verdicts.csv", OUT / "changes")


def cmd_bcheck_draw(args: argparse.Namespace) -> None:
    import bcheck

    bcheck.draw(args.cities, OUT / "bcheck", HERE / "change_verdicts.csv")


def cmd_b10_draw(args: argparse.Namespace) -> None:
    import bcheck

    bcheck.draw(
        args.cities,
        OUT / "b10check",
        [HERE / "change_verdicts.csv", HERE / "bcheck_cases.csv"],
        arm="B10",
        seed=bcheck.SEED_B10,
        prefix="TC",
    )


def cmd_b10_kept(args: argparse.Namespace) -> None:
    import bcheck

    K = bcheck.kept(args.cities)
    (OUT / "b10check").mkdir(parents=True, exist_ok=True)
    K.to_csv(OUT / "b10check" / "kept.csv", index=False)
    per_seed = K.groupby("seed").sum(numeric_only=True)
    print(per_seed.to_string())
    print(per_seed.mean().round(2).to_string())
    print(K.groupby("dataset").mean(numeric_only=True).drop(columns="seed").round(1).to_string())


def cmd_b10_report(args: argparse.Namespace) -> None:
    import bcheck

    bcheck.report(OUT / "b10check" / "cases.csv", HERE / "b10check_verdicts.csv")


def _e2_city(dataset: str) -> list[dict]:
    import entity

    return entity.run_e2(dataset)


def _e2_prep(dataset: str) -> str:
    import entity
    import vscore

    vscore.city_scores(dataset, entity.E2_TAG)
    entity.gates(dataset, entity.E2_TAG)
    return dataset


def cmd_e2(args: argparse.Namespace) -> None:
    import json

    import report

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(_e2_prep, args.cities))  # v5 runs, pieces, scores, gates (cached)
        rows = [r for city in pool.map(_e2_city, args.cities) for r in city]
    (OUT / "entity").mkdir(parents=True, exist_ok=True)
    (OUT / "entity" / "e2.json").write_text(json.dumps(rows, default=str))
    report.e2(rows, OUT / "entity")


def cmd_e2_draw(args: argparse.Namespace) -> None:
    import bcheck

    bcheck.draw_uniform(
        args.cities,
        OUT / "e2check",
        [HERE / "change_verdicts.csv", HERE / "bcheck_cases.csv", HERE / "b10check_cases.csv"],
    )


def cmd_e2_report(args: argparse.Namespace) -> None:
    import bcheck

    bcheck.report_e2(OUT / "e2check" / "cases.csv", HERE / "e2check_verdicts.csv")


def _e2b_exclude() -> list[Path]:
    return [
        HERE / "change_verdicts.csv",
        HERE / "bcheck_cases.csv",
        HERE / "b10check_cases.csv",
        HERE / "e2check_cases.csv",
    ]


def cmd_e2b_draw(args: argparse.Namespace) -> None:
    import bcheck

    bcheck.draw_e2b(args.cities, OUT / "e2bcheck", _e2b_exclude())


def cmd_e2b_report(args: argparse.Namespace) -> None:
    import bcheck

    bcheck.report_e2b(OUT / "e2bcheck" / "cases.csv", HERE / "e2bcheck_verdicts.csv")


def _e2_diag_city(job) -> list[dict]:
    import entity

    dataset, extend, donate = job
    return entity.run_e2(dataset, seeds=(42,), extend=extend, donate=donate)


def cmd_e2_diag(args: argparse.Namespace) -> None:
    """Rule 4's extended exception on and off, with arm A's and E2's probabilities (seed 42)."""
    import json

    jobs = [(d, e, p) for d in args.cities for e, p in ((True, False), (False, True))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for city in pool.map(_e2_diag_city, jobs) for r in city]
    (OUT / "entity" / "e2_diag.json").write_text(json.dumps(rows, default=str))


def cmd_bcheck_redraw(args: argparse.Namespace) -> None:
    import bcheck

    bcheck.redraw(OUT / "bcheck", args.cities)


def cmd_bcheck_report(args: argparse.Namespace) -> None:
    import bcheck

    bcheck.report(OUT / "bcheck" / "cases.csv", HERE / "bcheck_verdicts.csv")


import armd  # noqa: E402

STEPS = {
    **armd.STEPS,
    "reproduce": cmd_reproduce,
    "chains": cmd_chains,
    "census": cmd_census,
    "audit_draw": cmd_audit_draw,
    "audit_report": cmd_audit_report,
    "segruns": cmd_segruns,
    "segcensus": cmd_segcensus,
    "audit2_draw": cmd_audit2_draw,
    "audit2_report": cmd_audit2_report,
    "audit2_removed": cmd_audit2_removed,
    "virtual": cmd_virtual,
    "arms": cmd_arms,
    "change_draw": cmd_change_draw,
    "change_report": cmd_change_report,
    "bcheck_draw": cmd_bcheck_draw,
    "bcheck_redraw": cmd_bcheck_redraw,
    "b10_draw": cmd_b10_draw,
    "b10_kept": cmd_b10_kept,
    "b10_report": cmd_b10_report,
    "e2": cmd_e2,
    "e2_draw": cmd_e2_draw,
    "e2_report": cmd_e2_report,
    "e2b_draw": cmd_e2b_draw,
    "e2b_report": cmd_e2b_report,
    "e2_diag": cmd_e2_diag,
    "bcheck_report": cmd_bcheck_report,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("step", choices=list(STEPS))
    parser.add_argument("cities", nargs="*")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--exclude", default="", help="audit2_draw: strata to cut, comma-separated")
    parser.add_argument("--seed", type=int, default=20261213, help="audit_draw: the draw's seed")
    parser.add_argument("--arms", default="B,C,C0,R", help="arms: which arms, comma-separated")
    parser.add_argument("--arms-out", default="arms.json", help="arms: output file name")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="armd_tag: data/")
    parser.add_argument("--e5-tags", type=Path, default=None, help="armd_tag: E5's tags.parquet")
    args = parser.parse_args()
    args.cities = args.cities or cities()
    STEPS[args.step](args)


if __name__ == "__main__":
    main()
