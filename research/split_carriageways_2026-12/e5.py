"""E5: the leave-one-region-out twin without centreline-to-carriageway pairs.

Brad's hypothesis: the model learned to accept a 2-10 m offset from the pairs where one network
draws a centreline and the other one carriageway (MI-2), and that tolerance lets parallel
roads through. The twin is trained without those pairs; everything else is #574's recipe.

    python research/split_carriageways_2026-12/split_cw.py e5_tag --data-dir DATA
    python research/split_carriageways_2026-12/split_cw.py e5_pairs
    python research/split_carriageways_2026-12/split_cw.py e5_links
    python research/split_carriageways_2026-12/split_cw.py e5_report   # tables again, no fits

``DATA`` is a checkout's ``data/`` (raw networks of every labelled dataset). Nothing is written
to ``labels/``: the tags are a research table in ``out/e5/``.
"""

from __future__ import annotations

import argparse
import json
import types
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from common import OUT, SEEDS, lateral, log, reeval, segment_oneway

E5 = OUT / "e5"
TAG_OFFSET_M = (2.0, 10.0)  # the design note's bands: matches at 2-5 and 5-10 m, none above 10 m
CROP_M = 150.0  # segments this close to a labelled segment are enough to find its sibling
VARIANTS = {"base": None, "twin": "match", "twin_all": "all"}  # which tagged rows leave training


def eval_frame():
    from crosswalk.config import ENGINE_PHYSICAL_FEATURES, FEATURE_COLUMNS
    from crosswalk.evaluation.harness import engine_osm_rows, load_eval_frame

    frame = load_eval_frame("labels", feature_names=[*FEATURE_COLUMNS, *ENGINE_PHYSICAL_FEATURES])
    check_labels(frame)
    extra = engine_osm_rows("labels", frame.feature_names)
    return frame, extra


def check_labels(frame) -> None:
    """The labels must be the ones #574's models were trained on (its ``models/frame.json``)."""
    from common import reeval_out

    from crosswalk.evaluation.report import labels_fingerprint

    pinned = json.loads((reeval_out() / "models" / "frame.json").read_text())
    found = labels_fingerprint(frame.meta)
    if found != pinned["labels_sha256"] or len(frame.y) != pinned["n_rows"]:
        raise SystemExit(
            f"labels {found[:12]} ({len(frame.y)} rows) differ from #574's "
            f"{pinned['labels_sha256'][:12]} ({pinned['n_rows']} rows): rerun #574 first"
        )


# --- tagging --------------------------------------------------------------------------------------


def tag_dataset(dataset: str, rows: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Tag each label row of one dataset; ``rows`` has gers_id, target_id and the offset."""
    from crosswalk_engine.projection import project_area_to_metres
    from steps import find_siblings

    out = rows[["row"]].copy()
    for col in ("segment_found", "road_found", "oneway", "in_sibling_pair", "between"):
        out[col] = False
    try:
        roads, segments = reeval().load_networks(data_dir, dataset)
    except Exception as error:  # noqa: BLE001 - a dataset without raw files is reported, not fatal
        out["error"] = str(error)[:200]
        return out
    seg_pos = {s: i for i, s in enumerate(segments["id"])}
    road_pos = {r: i for i, r in enumerate(roads["id"])}
    s_idx = np.array([seg_pos.get(str(g), -1) for g in rows["gers_id"]])
    r_idx = np.array([road_pos.get(str(t), -1) for t in rows["target_id"]])
    out["segment_found"] = s_idx >= 0
    out["road_found"] = r_idx >= 0
    if not (s_idx >= 0).any():
        return out
    road_lines, seg_lines = project_area_to_metres(
        roads.geometry.to_numpy(), segments.geometry.to_numpy()
    )
    labelled = np.unique(s_idx[s_idx >= 0])
    area = shapely.union_all(shapely.buffer(seg_lines[labelled], CROP_M))
    near = np.flatnonzero(shapely.intersects(seg_lines, area))
    crop = segments.iloc[near].reset_index(drop=True)
    travel = segment_oneway(crop)
    sib = find_siblings(crop, seg_lines[near], travel, use_oneway=True)
    sibling_of: dict[int, list[int]] = {}
    for a, b in zip(near[sib["i"]], near[sib["j"]], strict=True):
        sibling_of.setdefault(int(a), []).append(int(b))
        sibling_of.setdefault(int(b), []).append(int(a))
    full_travel = np.zeros(len(segments), dtype=int)
    full_travel[near] = travel
    out["oneway"] = np.where(s_idx >= 0, full_travel[np.maximum(s_idx, 0)] != 0, False)
    out["in_sibling_pair"] = [s in sibling_of for s in s_idx]
    between = np.zeros(len(rows), dtype=bool)
    for k, (s, r) in enumerate(zip(s_idx, r_idx, strict=True)):
        if s < 0 or r < 0 or s not in sibling_of:
            continue
        road = road_lines[r]
        mid = shapely.line_interpolate_point(seg_lines[s], 0.5, normalized=True)
        at = np.array([shapely.line_locate_point(road, mid)])
        side, _ = lateral(np.array([road]), at, np.array([seg_lines[s]]))
        for o in sibling_of[s]:
            other, _ = lateral(np.array([road]), at, np.array([seg_lines[o]]))
            if side[0] * other[0] < 0:
                between[k] = True
                break
    out["between"] = between
    return out


def cmd_e5_tag(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor

    frame, _ = eval_frame()
    meta = frame.meta.reset_index(drop=True).copy()
    meta["row"] = np.arange(len(meta))
    offset = frame.X[:, list(frame.feature_names).index("lateral_offset_m")]
    meta["offset_m"] = offset
    jobs = [(d, g, args.data_dir) for d, g in meta.groupby("dataset")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        parts = list(pool.map(_tag_job, jobs))
    tags = pd.concat(parts).set_index("row").sort_index()
    tags = meta.set_index("row").join(tags)
    lo, hi = TAG_OFFSET_M
    tags["band"] = (tags["offset_m"] >= lo) & (tags["offset_m"] <= hi)
    tags["tag"] = tags["oneway"] & tags["in_sibling_pair"] & tags["between"] & tags["band"]
    E5.mkdir(parents=True, exist_ok=True)
    tags.drop(columns=["seg_group"]).to_parquet(E5 / "tags.parquet")
    report_tags(tags)


def _tag_job(job: tuple) -> pd.DataFrame:
    dataset, group, data_dir = job
    result = tag_dataset(dataset, group, data_dir)
    log(f"{dataset}: {int(result['segment_found'].sum())} of {len(group)} segments found")
    return result


def report_tags(tags: pd.DataFrame) -> None:
    steps = [
        ("label rows", np.ones(len(tags), dtype=bool)),
        ("segment and road found", tags["segment_found"] & tags["road_found"]),
        ("segment one-way", tags["segment_found"] & tags["road_found"] & tags["oneway"]),
        ("in a detected sibling pair", tags["oneway"] & tags["in_sibling_pair"]),
        ("city line between the two", tags["oneway"] & tags["in_sibling_pair"] & tags["between"]),
        ("offset 2-10 m: tagged", tags["tag"]),
    ]
    rows = [
        {
            "step": name,
            "match": int((m & (tags["label"] == "match")).sum()),
            "no_match": int((m & (tags["label"] != "match")).sum()),
        }
        for name, m in steps
    ]
    print(pd.DataFrame(rows).to_string(index=False))
    t = tags[tags["tag"]]
    print(t.groupby(["dataset", "label"]).size().unstack(fill_value=0).to_string())
    # The design note's offset bands for one-way segments in a sibling pair, for comparison.
    s = tags[tags["oneway"] & tags["in_sibling_pair"]]
    bands = pd.cut(s["offset_m"], [-np.inf, 2, 5, 10, np.inf], labels=["<2", "2-5", "5-10", ">10"])
    print(s.groupby([bands, "label"], observed=False).size().unstack(fill_value=0).to_string())


# --- pair level: LORO out-of-fold scores --------------------------------------------------------


def _fold_job(X, y, fold, cols, params, seed, extra, regions):
    from crosswalk.evaluation.harness import _fit_fold

    return _fit_fold(X, y, fold, cols, params, seed, extra, regions)


def cmd_e5_pairs(args: argparse.Namespace) -> None:
    """Out-of-fold raw scores per seed for the baseline and the twins (harness recipe)."""
    from dataclasses import replace

    from joblib import Parallel, delayed

    from crosswalk.config import ENGINE_MODEL_FEATURES, SPARK_PORTABLE_XGB_PARAMS
    from crosswalk.evaluation.folds import make_folds

    frame, extra = eval_frame()
    tags = pd.read_parquet(E5 / "tags.parquet")
    assert (
        tags["gers_id"].astype(str).to_numpy() == frame.meta["gers_id"].astype(str).to_numpy()
    ).all()
    tagged = tags["tag"].to_numpy(bool)
    match = frame.y == 1
    cols = frame.columns(list(ENGINE_MODEL_FEATURES))
    folds = make_folds(frame, "loro")
    params = dict(SPARK_PORTABLE_XGB_PARAMS)
    region = frame.meta["region"].to_numpy().astype(str)
    oof = {}
    for name, drop in VARIANTS.items():
        out_rows = np.zeros(len(frame.y), dtype=bool)
        if drop == "match":
            out_rows = tagged & match
        elif drop == "all":
            out_rows = tagged
        vfolds = [replace(f, train_idx=f.train_idx[~out_rows[f.train_idx]]) for f in folds]
        jobs = [(f, s) for s in SEEDS for f in vfolds]
        results = Parallel(n_jobs=args.workers)(
            delayed(_fold_job)(
                frame.X, frame.y, f, cols, params, s, extra, frozenset(region[f.test_idx])
            )
            for f, s in jobs
        )
        for seed in SEEDS:
            oof[(name, seed)] = np.full(len(frame.y), np.nan)
        for (_f, s), (test_idx, p) in zip(jobs, results, strict=True):
            oof[(name, s)][test_idx] = p
        log(f"{name}: {len(jobs)} fits, {int(out_rows.sum())} rows left out of training")
    table = pd.DataFrame({f"{n}_{s}": v for (n, s), v in oof.items()})
    table["label_y"] = frame.y
    table["tag"] = tagged
    table["dataset"] = frame.meta["dataset"].to_numpy()
    table["region"] = region
    table.to_parquet(E5 / "oof.parquet")
    report_pairs(table)


def report_pairs(table: pd.DataFrame) -> None:
    y = table["label_y"].to_numpy() == 1
    tag = table["tag"].to_numpy(bool)
    recs = []
    for name in VARIANTS:
        for seed in SEEDS:
            p = table[f"{name}_{seed}"].to_numpy() >= 0.5
            for subset, m in (
                ("like-for-like", ~tag),
                ("tagged", tag),
                ("all", np.ones(len(y), bool)),
            ):
                recs.append(
                    {
                        "variant": name,
                        "seed": seed,
                        "subset": subset,
                        "wrong": int((p & ~y & m).sum()),
                        "missed": int((~p & y & m).sum()),
                        "n": int(m.sum()),
                    }
                )
    R = pd.DataFrame(recs)
    R.to_csv(E5 / "pairs_by_seed.csv", index=False)
    piv = R.pivot_table(index=["subset", "seed"], columns="variant", values=["wrong", "missed"])
    print(piv.to_string())
    mean = R.groupby(["subset", "variant"])[["wrong", "missed"]].agg(["mean", "min", "max"])
    print(mean.to_string())
    # Per dataset, like-for-like, mean of seeds.
    per = []
    for name in VARIANTS:
        for seed in SEEDS:
            p = table[f"{name}_{seed}"].to_numpy() >= 0.5
            d = pd.DataFrame(
                {
                    "dataset": table["dataset"],
                    "wrong": p & ~y & ~tag,
                    "missed": ~p & y & ~tag,
                    "t_missed": ~p & y & tag,
                    "t_wrong": p & ~y & tag,
                }
            )
            g = d.groupby("dataset").sum().assign(variant=name, seed=seed)
            per.append(g.reset_index())
    P = (
        pd.concat(per)
        .groupby(["dataset", "variant"])[["wrong", "missed", "t_wrong", "t_missed"]]
        .mean()
        .unstack()
    )
    P.to_csv(E5 / "pairs_by_dataset.csv")
    report_bands(table)
    print(P.round(1).to_string())


# --- link level on #574's setup -----------------------------------------------------------------


def cmd_e5_links(args: argparse.Namespace) -> None:
    """Calibrated twin models for the 11 cities' regions, #574's picks with their scores."""
    from concurrent.futures import ProcessPoolExecutor

    from joblib import Parallel, delayed

    from crosswalk.config import ENGINE_MODEL_FEATURES

    pr = reeval()
    frame, extra = eval_frame()
    tags = pd.read_parquet(E5 / "tags.parquet")
    keep = ~(tags["tag"].to_numpy(bool) & (frame.y == 1))
    sub = types.SimpleNamespace(
        X=frame.X[keep], y=frame.y[keep], meta=frame.meta[keep].reset_index(drop=True)
    )
    cols = frame.columns(list(ENGINE_MODEL_FEATURES))
    models = E5 / "twin_models"
    (models / "models").mkdir(parents=True, exist_ok=True)
    regions = sorted({pr.region_of(d) for d in pr.CITIES})
    jobs = [
        (r, s) for s in SEEDS for r in regions if not (models / "models" / f"{r}_{s}.json").exists()
    ]
    if jobs:
        Parallel(n_jobs=args.workers)(delayed(_fit_twin)(j, sub, extra, cols, models) for j in jobs)
    log(f"twin models ready ({len(jobs)} fitted, {int((~keep).sum())} tagged matches out)")
    with ProcessPoolExecutor(max_workers=min(args.workers, 3)) as pool:
        results = list(pool.map(_link_city, args.cities))
    (E5 / "links.json").write_text(json.dumps(results, default=int))
    from steps import report_variants

    report_variants(results, ["base", "e5_twin"], E5)


def _fit_twin(job, sub, extra, cols, models: Path):
    pr = reeval()
    original = pr.OUT
    pr.OUT = models  # _fit writes to OUT/models
    try:
        return pr._fit(job, sub, extra, cols)
    finally:
        pr.OUT = original


def _twin_model(region: str, seed: int):
    import xgboost as xgb
    from crosswalk_engine.model import MatchModel

    folder = E5 / "twin_models" / "models"
    booster = xgb.Booster({"nthread": 1})
    booster.load_model(bytearray((folder / f"{region}_{seed}.json").read_bytes()))
    knots = json.loads((folder / f"{region}_{seed}_calibration.json").read_text())
    return MatchModel(
        booster,
        np.asarray(knots["x_thresholds"], float),
        np.asarray(knots["y_thresholds"], float),
        f"twin-{region}-{seed}",
    )


def _link_city(dataset: str) -> dict:
    from common import load_engine, reeval_out
    from crosswalk_engine.contract import MODEL_FEATURE_NAMES
    from linking import city_context, engine_inputs, measure, run_variant

    pr = reeval()
    matrix = pd.read_parquet(
        reeval_out() / "cands" / dataset / "pairs.parquet",
        columns=[f"f:{n}" for n in MODEL_FEATURE_NAMES],
    ).to_numpy(float)
    region = pr.region_of(dataset)
    probs = {}
    for seed in SEEDS:
        model = _twin_model(region, seed)
        probs[seed] = model.calibrate(model.predict_raw_scores(matrix))
    del matrix
    inputs = engine_inputs(dataset)
    city = city_context(dataset)
    base = run_variant(dataset, "base", None, inputs=inputs)
    twin = run_variant(dataset, "e5_twin", None, probability=probs, inputs=inputs)
    result = {"dataset": dataset, "variants": {}}
    for name, reasons in (("base", base), ("e5_twin", twin)):
        result["variants"][name] = {
            "seeds": {s: measure(reasons[s], city) for s in SEEDS},
            "linked": {s: np.flatnonzero(reasons[s] == "linked").tolist() for s in SEEDS},
            "stats": {},
        }
    # Base probabilities for reference: how many pairs cross the floor either way.
    crossed = {}
    for s in SEEDS:
        b = np.nan_to_num(load_engine(dataset, s)["probability"].to_numpy())
        t = np.nan_to_num(probs[s])
        crossed[s] = {
            "up": int(((b < 0.5) & (t >= 0.5)).sum()),
            "down": int(((b >= 0.5) & (t < 0.5)).sum()),
        }
    result["crossed"] = crossed
    return result


def report_bands(table: pd.DataFrame) -> None:
    """Like-for-like errors by offset band, and what the tag leaves in the 2-10 m band."""
    tags = pd.read_parquet(E5 / "tags.parquet")
    y = table["label_y"].to_numpy() == 1
    tag = table["tag"].to_numpy(bool)
    band = pd.cut(
        tags["offset_m"].to_numpy(),
        [-np.inf, 2, 5, 10, np.inf],
        labels=["<2", "2-5", "5-10", ">10"],
    ).astype(str)
    recs = []
    for name in VARIANTS:
        for seed in SEEDS:
            p = table[f"{name}_{seed}"].to_numpy() >= 0.5
            for b in ("<2", "2-5", "5-10", ">10"):
                m = (band == b) & ~tag
                recs.append(
                    {
                        "variant": name,
                        "seed": seed,
                        "band": b,
                        "wrong": int((p & ~y & m).sum()),
                        "missed": int((~p & y & m).sum()),
                    }
                )
    B = pd.DataFrame(recs).groupby(["band", "variant"])[["wrong", "missed"]].mean().unstack()
    B.to_csv(E5 / "pairs_by_band.csv")
    print(B.round(1).to_string())
    mid = np.isin(band, ["2-5", "5-10"])
    oneway = tags["oneway"].to_numpy(bool)
    paired = tags["in_sibling_pair"].to_numpy(bool)
    counts = {
        "like_for_like_no_match_2_10m": int((mid & ~tag & ~y).sum()),
        "untagged_match_2_10m": int((mid & ~tag & y).sum()),
        "untagged_match_2_10m_oneway_not_paired": int((mid & ~tag & y & oneway & ~paired).sum()),
        "untagged_match_2_10m_oneway_paired": int((mid & ~tag & y & oneway & paired).sum()),
        "untagged_match_2_10m_two_way": int((mid & ~tag & y & ~oneway).sum()),
    }
    for name in ("twin", "twin_all"):
        shift = np.mean(
            [table[f"{name}_{s}"].to_numpy() - table[f"base_{s}"].to_numpy() for s in SEEDS], axis=0
        )
        counts[f"{name}_score_shift_like_for_like_no_match_2_10m"] = round(
            float(shift[mid & ~tag & ~y].mean()), 4
        )
        counts[f"{name}_score_shift_tagged_match"] = round(float(shift[tag & y].mean()), 4)
        counts[f"{name}_tagged_matches_still_accepted_mean"] = round(
            float(
                np.mean([(table[f"{name}_{s}"].to_numpy()[tag & y] >= 0.5).sum() for s in SEEDS])
            ),
            1,
        )
    (E5 / "band_counts.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1))


def cmd_e5_report(args: argparse.Namespace) -> None:
    """The pair-level tables again from ``out/e5/oof.parquet``, without refitting."""
    report_pairs(pd.read_parquet(E5 / "oof.parquet"))


STEPS = {
    "e5_tag": cmd_e5_tag,
    "e5_pairs": cmd_e5_pairs,
    "e5_links": cmd_e5_links,
    "e5_report": cmd_e5_report,
}
