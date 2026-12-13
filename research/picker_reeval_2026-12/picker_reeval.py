"""Engine vs lab link picking on the 38-feature engine model (re-run of PR #511's comparison).

PR #511 compared the two link pickers on 12 development road cities with the old 83-feature
model. This script re-runs that comparison with the engine model's recipe: the 38 features,
the automatic OSM rows and FEATURE_VERSION 2026-12-10.3. README.md beside it has the method
and the results.

Steps, each cached under ``out/`` (gitignored). Run them from the repository root:

    python research/picker_reeval_2026-12/picker_reeval.py train
    python research/picker_reeval_2026-12/picker_reeval.py candidates --data-dir DATA
    python research/picker_reeval_2026-12/picker_reeval.py pick
    python research/picker_reeval_2026-12/picker_reeval.py report [--old-human-dir DIR]

``DATA`` is a checkout's ``data/`` folder; its ``raw/`` holds each city's lines and Overture
segments. Every step uses at most ``--workers`` processes (default 8), one thread each.

- ``train`` fits, for each region of the cities and each seed, the model that
  ``crosswalk eval --scheme loro --feature-set spark`` fits for that region (the CI accuracy
  floor's recipe), plus an isotonic calibration made the way the shipped engine model's is.
  ``train --check`` also runs the harness itself for seed 42 and compares.
- ``candidates`` crops each city as #511 did, pairs every road with the Overture segments
  within 50 m (the stitch gate's engine settings) and computes the engine's features once.
- ``pick`` scores the pairs with each seed's model for the city's region and picks links with
  both pickers from the same scores: ``crosswalk_engine.links.pick_links`` and the lab's
  grouping optimizer (glue prune, then the resolver prune where the allowlist names the
  dataset, then the bridge's own filter), through the adapter in ``lab_results``.
- ``report`` prints the tables in README.md.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

# #511's 12 vehicle-road cities less Mumbai (removed from the repo on 2026-12-12), with
# #511's crops: the city's roads within this many metres of a road that a stitching label
# names, and the segments in the same area. None keeps the whole city.
CITIES: dict[str, float | None] = {
    "au_sydney_roads": 2000.0,
    "br_sao_paulo_roads": 2000.0,
    "fi_helsinki_roads": 300.0,
    "gb_london_roads": 2000.0,
    "hk_hongkong_roads": 2000.0,
    "nl_amsterdam_roads": 2000.0,
    "sg_singapore_roads": 2000.0,
    "tn_tunis_ml_roads": 2000.0,
    "us_boston_streets": None,
    "us_fort_collins_streets": 2000.0,
    "us_montana_missoula": 2000.0,
}
SEEDS = (42, 43, 44, 45, 46)  # the CI accuracy floor's seed, then the next four
RADIUS_M = 50.0  # src/crosswalk/evaluation/stitch_gate.toml, [engine]
FLOOR = 0.5  # pick_links' default probability floor
CHUNK = 5_000
# The MatchResult features the grouping optimizer and its resolver prune read (the rank's
# aligned metres, and the exact-name test of the prune's orphan rescue).
LAB_FEATURES = (
    "aligned_length_m",
    "has_name_ref",
    "has_name_target",
    "name_is_generic",
    "name_levenshtein",
    "name_jaro_winkler",
    "name_token_sort",
    "name_soundex",
    "name_metaphone",
)
SPANS = ("start", "end", "base_start", "base_end")


def region_of(dataset: str) -> str:
    from crosswalk.evaluation.regions import dataset_geography

    return dataset_geography(dataset)["region"]


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


# --- train ---------------------------------------------------------------------------------


def _fit(job: tuple[str, int], frame: Any, extra: Any, cols: np.ndarray) -> dict[str, Any]:
    """One region's model for one seed, as the harness fits it, and its calibration."""
    import xgboost as xgb
    from sklearn.model_selection import GroupKFold

    from crosswalk.config import SPARK_PORTABLE_XGB_PARAMS
    from crosswalk.evaluation.harness import _xgb_params
    from crosswalk.labeling.osm_physical import osm_weights
    from crosswalk.matching.calibration import fit_isotonic_oof

    region, seed = job
    start = time.time()
    meta = frame.meta
    train = (meta["region"] != region).to_numpy()
    keep = extra.region != region
    X_h, y_h = frame.X[np.ix_(train, cols)], frame.y[train]
    X_o, y_o, g_o = extra.X[np.ix_(keep, cols)], extra.y[keep], extra.group[keep]
    X = np.concatenate([X_h, X_o])
    y = np.concatenate([y_h, y_o])
    weight = np.concatenate([np.ones(len(y_h), np.float32), osm_weights(g_o, len(y_h))])
    # harness._fit_fold: its parameters, then the classes balanced by weight.
    params = _xgb_params(SPARK_PORTABLE_XGB_PARAMS, seed, y)
    params["scale_pos_weight"] = float(weight[y == 0].sum() / weight[y == 1].sum())
    model = xgb.XGBClassifier(**params)
    model.fit(X, y, sample_weight=weight, verbose=False)

    # The shipped model's calibration (MLMatcher refit): isotonic on 5-fold OOF scores,
    # folds grouped by segment group (human) and OSM group, the OSM rows weighted against
    # each fold's human rows, fitted on the human rows only.
    n_h = len(y_h)
    groups = np.array(
        [f"human:{g}" for g in meta["seg_group"].to_numpy()[train]] + [f"osm:{g}" for g in g_o]
    )
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        human = tr < n_h
        w = np.ones(len(tr), np.float32)
        w[~human] = osm_weights(g_o[tr[~human] - n_h], int(human.sum()))
        inner = xgb.XGBClassifier(**params)
        inner.fit(X[tr], y[tr], sample_weight=w, verbose=False)
        oof[te] = inner.predict_proba(X[te])[:, 1]
    calibrator = fit_isotonic_oof(oof[:n_h], y_h)
    assert calibrator is not None
    test = ~train
    name = f"{region}_{seed}"
    (OUT / "models" / f"{name}.json").write_bytes(bytes(model.get_booster().save_raw("json")))
    knots = calibrator.to_knots()
    (OUT / "models" / f"{name}_calibration.json").write_text(
        json.dumps(
            {
                **knots,
                "scale_pos_weight": params["scale_pos_weight"],
                "n_human": int(n_h),
                "n_osm": int(len(y_o)),
                "seconds": round(time.time() - start, 1),
            }
        )
    )
    pd.DataFrame(
        {
            "row": np.flatnonzero(test),
            "p": model.predict_proba(frame.X[np.ix_(test, cols)])[:, 1],
        }
    ).to_parquet(OUT / "models" / f"{name}_test.parquet")
    return {"job": name, "seconds": round(time.time() - start, 1)}


def cmd_train(args: argparse.Namespace) -> None:
    from crosswalk_engine.contract import MODEL_FEATURE_NAMES
    from joblib import Parallel, delayed

    from crosswalk.config import ENGINE_MODEL_FEATURES, ENGINE_PHYSICAL_FEATURES, FEATURE_COLUMNS
    from crosswalk.evaluation.harness import engine_osm_rows, load_eval_frame
    from crosswalk.evaluation.report import labels_fingerprint

    assert tuple(ENGINE_MODEL_FEATURES) == MODEL_FEATURE_NAMES
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    # As run_scheme_eval loads them: the current holdout (test tiles) is left out.
    frame = load_eval_frame("labels", feature_names=[*FEATURE_COLUMNS, *ENGINE_PHYSICAL_FEATURES])
    extra = engine_osm_rows("labels", frame.feature_names)
    cols = frame.columns(list(ENGINE_MODEL_FEATURES))
    regions = sorted({region_of(ds) for ds in CITIES})
    log(f"{len(frame.y)} human rows, {len(extra.y)} OSM rows; regions {regions}")
    jobs = [(r, s) for s in args.seeds for r in regions]
    done = Parallel(n_jobs=args.workers)(delayed(_fit)(j, frame, extra, cols) for j in jobs)
    for d in done:
        log(f"  {d['job']}: {d['seconds']} s")
    (OUT / "models" / "frame.json").write_text(
        json.dumps({"labels_sha256": labels_fingerprint(frame.meta), "n_rows": len(frame.y)})
    )
    frame.meta.assign(label_y=frame.y).to_parquet(OUT / "models" / "frame_meta.parquet")
    if args.check:
        _check_against_harness(frame, extra)


def _check_against_harness(frame: Any, extra: Any) -> None:
    """Seed 42's models against ``run_oof`` (the CI floor's run), on the cities' regions."""
    from crosswalk.config import ENGINE_MODEL_FEATURES, SPARK_PORTABLE_XGB_PARAMS
    from crosswalk.evaluation.harness import run_oof

    oof = run_oof(
        frame,
        "loro",
        features=list(ENGINE_MODEL_FEATURES),
        params=dict(SPARK_PORTABLE_XGB_PARAMS),
        seeds=(42,),
        extra=extra,
        n_workers=8,
    )
    pred = frame.y == 1
    wrong = int(((oof >= 0.5) & ~pred).sum())
    missed = int(((oof < 0.5) & pred).sum())
    worst = 0.0
    for region in sorted({region_of(ds) for ds in CITIES}):
        test = pd.read_parquet(OUT / "models" / f"{region}_42_test.parquet")
        worst = max(worst, float(np.abs(oof[test["row"]] - test["p"]).max()))
    log(f"harness loro/spark seed 42: wrong {wrong}, missed {missed} of {len(oof)} rows")
    log(f"largest difference from this script's seed-42 models: {worst:.2e}")
    (OUT / "models" / "harness_check.json").write_text(
        json.dumps({"wrong": wrong, "missed": missed, "n": len(oof), "max_abs_diff": worst})
    )


def load_model(region: str, seed: int) -> Any:
    """A seed's model for ``region`` as a ``MatchModel``, so scoring is score_pairs' own."""
    import xgboost as xgb
    from crosswalk_engine.model import MatchModel

    booster = xgb.Booster({"nthread": 1})
    booster.load_model(bytearray((OUT / "models" / f"{region}_{seed}.json").read_bytes()))
    knots = json.loads((OUT / "models" / f"{region}_{seed}_calibration.json").read_text())
    return MatchModel(
        booster,
        np.asarray(knots["x_thresholds"], dtype=float),
        np.asarray(knots["y_thresholds"], dtype=float),
        f"loro-{region}-{seed}",
    )


# --- candidates ----------------------------------------------------------------------------


def load_networks(data_dir: Path, dataset: str) -> tuple[Any, Any]:
    """``engine_stitch.load_networks`` with an explicit data folder."""
    import geopandas as gpd

    from crosswalk.datasets.loader import DatasetLoader
    from crosswalk.utils.geometry import filter_to_linestrings

    loader = DatasetLoader(data_dir / "raw")
    frames = []
    for path, name in (
        (loader.find_target_path(dataset), "target"),
        (loader.find_reference_path(dataset), "reference"),
    ):
        frame = gpd.read_parquet(path)
        frame = frame[~frame.geometry.isna()]
        frame = filter_to_linestrings(frame, source_name=name).to_crs(4326)
        frames.append(frame.reset_index(drop=True))
    roads, segments = frames
    if "subtype" in segments.columns:  # the engine takes road segments only
        segments = segments[segments["subtype"].fillna("road") == "road"].reset_index(drop=True)
    keep = ["id", "names", "class", "subclass", "oneway_lr", "geometry"]
    roads, segments = (f[[c for c in keep if c in f.columns]].copy() for f in (roads, segments))
    for frame in (roads, segments):
        frame["id"] = frame["id"].astype(str)
    return roads, segments


def stitching_labels(dataset: str) -> pd.DataFrame:
    from crosswalk.labeling.stitching_store import StitchingLabelStore

    labels = StitchingLabelStore.load_all()
    return labels[labels["dataset_id"] == dataset].reset_index(drop=True)


def _json_list(value: Any) -> list:
    if not isinstance(value, str) or not value.strip():
        return []
    return json.loads(value)


def crop(dataset: str, roads: Any, segments: Any) -> tuple[Any, Any]:
    """#511's crop: roads and segments near the roads a stitching label names."""
    import geopandas as gpd

    distance = CITIES[dataset]
    if distance is None:
        return roads, segments
    labels = stitching_labels(dataset)
    ids: set[str] = set()
    for edges in labels["selected_edges"]:
        ids |= {str(e["target_id"]) for e in _json_list(edges)}
    for targets in labels["target_ids"]:
        ids |= {str(t) for t in _json_list(targets)}
    utm = roads.estimate_utm_crs()
    named = roads[roads["id"].isin(ids)].to_crs(utm)
    area = named.geometry.buffer(distance).union_all()
    keep_roads = roads.to_crs(utm).intersects(area).to_numpy()
    keep_segments = segments.to_crs(utm).intersects(area).to_numpy()
    log(f"{dataset}: {len(named)} of {len(ids)} labelled roads found; crop {distance:g} m")
    return (
        roads[keep_roads].reset_index(drop=True),
        gpd.GeoDataFrame(segments[keep_segments].reset_index(drop=True)),
    )


def _features(chunk: pd.DataFrame) -> tuple[np.ndarray, ...]:
    """score_pairs' work without the model: overlaps, direction, conflict and the matrix."""
    from crosswalk_engine.physical import physical_conflict
    from crosswalk_engine.scoring import pair_features

    result = pair_features(chunk)
    n = len(chunk)
    spans = np.full((n, 4), np.nan)
    reversed_ = np.full(n, np.nan)
    conflict = physical_conflict(result.physical).astype(float)
    for i, a in enumerate(result.alignments):
        if a is None:
            conflict[i] = np.nan
            continue
        spans[i] = (
            a.dataset_start_frac,
            a.dataset_end_frac,
            a.overture_start_frac,
            a.overture_end_frac,
        )
        reversed_[i] = a.is_reversed
    return spans, reversed_, conflict, result.model_matrix


def _check_reconstruction(chunk: pd.DataFrame, parts: tuple[np.ndarray, ...]) -> None:
    """The stored columns, scored here, give what score_pairs gives (bundled model)."""
    from crosswalk_engine.model import MatchModel
    from crosswalk_engine.scoring import score_pairs

    model = MatchModel.load_bundled()
    expected = score_pairs(chunk, model)
    spans, reversed_, conflict, matrix = parts
    prob = model.calibrate(model.predict_raw_scores(matrix))
    assert np.allclose(expected["probability"], prob, equal_nan=True, rtol=0, atol=0)
    assert np.allclose(expected[list(SPANS)].to_numpy(float), spans, equal_nan=True, rtol=0, atol=0)
    got = pd.array(np.where(np.isnan(conflict), None, conflict == 1), dtype="boolean")
    assert (expected["physical_conflict"].fillna(False) == got.fillna(False)).all()
    assert (expected["physical_conflict"].isna().to_numpy() == np.isnan(conflict)).all()


def cmd_candidates(args: argparse.Namespace) -> None:
    from crosswalk_engine.contract import MODEL_FEATURE_NAMES

    from crosswalk.evaluation.engine_stitch import find_pairs

    for dataset in args.cities:
        start = time.time()
        folder = OUT / "cands" / dataset
        folder.mkdir(parents=True, exist_ok=True)
        roads, segments = crop(dataset, *load_networks(args.data_dir, dataset))
        for name, frame in (("roads", roads), ("segments", segments)):
            dup = frame[frame["id"].duplicated(keep=False)]
            if len(dup):
                raise ValueError(f"{dataset}: {dup['id'].nunique()} {name} ids repeat")
        pairs = find_pairs(roads, segments, RADIUS_M).reset_index(drop=True)
        log(f"{dataset}: {len(roads)} roads, {len(segments)} segments, {len(pairs)} pairs")
        chunks = [pairs.iloc[i : i + CHUNK] for i in range(0, len(pairs), CHUNK)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            parts = list(pool.map(_features, chunks))
        _check_reconstruction(chunks[0], parts[0])
        spans = np.concatenate([p[0] for p in parts])
        out = pairs[["id", "base_id", "geometry", "base_geometry"]].copy()
        for i, name in enumerate(SPANS):
            out[name] = spans[:, i]
        out["is_reversed"] = np.concatenate([p[1] for p in parts])
        out["physical_conflict"] = np.concatenate([p[2] for p in parts])
        matrix = np.concatenate([p[3] for p in parts])
        for i, name in enumerate(MODEL_FEATURE_NAMES):
            out[f"f:{name}"] = matrix[:, i]
        out.to_parquet(folder / "pairs.parquet")
        roads.to_parquet(folder / "roads.parquet")
        segments.to_parquet(folder / "segments.parquet")
        seconds = round(time.time() - start, 1)
        (folder / "candidates.json").write_text(
            json.dumps(
                {
                    "pairs": len(pairs),
                    "roads": len(roads),
                    "segments": len(segments),
                    "seconds": seconds,
                }
            )
        )
        log(f"{dataset}: candidates in {seconds} s")


# --- pick ----------------------------------------------------------------------------------


def _directions(frame: Any, ids: pd.Series, start: pd.Series, end: pd.Series) -> pd.Series | None:
    """Each line's one-way value along its overlap, or None when the network has no one-way
    column (engine_stitch._directions). As in run_on_networks, a None leaves the column out
    of pick_links' input, since pick_links reads the column's presence as one-way data."""
    from crosswalk.evaluation.engine_stitch import _directions as directions

    values = directions(frame, ids, start, end)
    if values is None:
        return None
    return pd.Series(values, index=ids.index, dtype=object)


def lab_results(
    pairs: pd.DataFrame,
    probability: np.ndarray,
    road_pos: dict[str, int],
    segment_pos: dict[str, int],
) -> list[Any]:
    """The adapter: engine score rows as the lab's ``MatchResult``s.

    ``ref_id`` = ``base_id`` (the Overture segment), ``target_id`` = ``id`` (the city's
    road), ``confidence`` = ``probability`` rounded to float32 (the lab's dtype); ``decision`` from it with the lab scorer's
    thresholds (``scoring_match_threshold``, ``scoring_review_threshold``);
    ``gers_start_frac``/``gers_end_frac`` = ``base_start``/``base_end`` and
    ``local_start_frac``/``local_end_frac`` = ``start``/``end`` (NaN becomes None);
    ``ref_idx``/``target_idx`` = the lines' rows in the projected networks; ``features`` =
    the engine's values of ``LAB_FEATURES``. Rows without a probability (unusable) are left
    out, as the lab never scores them. ``physical_conflict`` has no lab counterpart: it is
    false or missing on every row here (no road declares a physical domain).
    """
    from crosswalk.config import settings
    from crosswalk.matching.types import MatchDecision, MatchResult

    def fraction(value: float) -> float | None:
        return None if np.isnan(value) else float(value)

    feats = pairs[[f"f:{n}" for n in LAB_FEATURES]].to_numpy(float)
    spans = pairs[list(SPANS)].to_numpy(float)
    ids, base_ids = pairs["id"].to_numpy(), pairs["base_id"].to_numpy()
    results = []
    for i in np.flatnonzero(np.isfinite(probability)):
        # float32, as the lab scorer stores confidences: the glue threshold is a float32
        # isotonic plateau value that many edges hit exactly (runner.py).
        p = float(np.float32(probability[i]))
        decision = (
            MatchDecision.MATCH
            if p >= settings.scoring_match_threshold
            else MatchDecision.REVIEW
            if p >= settings.scoring_review_threshold
            else MatchDecision.NO_MATCH
        )
        results.append(
            MatchResult(
                ref_id=base_ids[i],
                target_id=ids[i],
                decision=decision,
                confidence=p,
                score_breakdown={},
                features={n: float(v) for n, v in zip(LAB_FEATURES, feats[i], strict=True)},
                ref_idx=segment_pos[base_ids[i]],
                target_idx=road_pos[ids[i]],
                gers_start_frac=fraction(spans[i, 2]),
                gers_end_frac=fraction(spans[i, 3]),
                local_start_frac=fraction(spans[i, 0]),
                local_end_frac=fraction(spans[i, 1]),
            )
        )
    return results


def pick_lab(
    dataset: str, results: list[Any], roads_m: Any, segments_m: Any, model: Any
) -> pd.DataFrame:
    """The lab default (settings.link_assignment="grouping"), as optimize_and_export runs it.

    Grouping optimizer with min_confidence 0.1 and the glue prune at the calibrated image of
    raw 0.5 under this model; then the resolver prune where the allowlist names the dataset
    (the model is calibrated, so it applies); then generate_bridge_file's filter (not
    NO_MATCH, confidence at least bridge_min_confidence). REVIEW links stay, as in the
    bridge.
    """
    from crosswalk.config import DEFAULT_SNAP_TOLERANCE_M, settings
    from crosswalk.matching.optimizer import (
        apply_confidence_drop_prune,
        optimize_matches_with_grouping,
    )
    from crosswalk.matching.types import MatchDecision

    if settings.optimizer_glue_min_confidence is not None:
        glue = settings.optimizer_glue_min_confidence
    else:
        raw = np.array([settings.optimizer_glue_min_confidence_raw], dtype=np.float64)
        glue = float(np.float32(model.calibrate(raw)[0]))
    optimized = optimize_matches_with_grouping(
        results,
        reference=segments_m,
        target=roads_m,
        min_confidence=0.1,
        glue_min_confidence=glue,
        contiguity_tolerance=DEFAULT_SNAP_TOLERANCE_M,
        ref_id_column="id",
        target_id_column="id",
    )
    threshold = 0.0
    if settings.resolver_prune_enabled:
        threshold = max(0.0, float(settings.resolver_prune_overrides.get(dataset, 0.0)))
    if threshold > 0:
        optimized, _ = apply_confidence_drop_prune(optimized, threshold)
    floor = settings.bridge_min_confidence
    kept = [
        r
        for r in optimized
        if r.decision != MatchDecision.NO_MATCH and (floor is None or r.confidence >= floor)
    ]
    return pd.DataFrame(
        {
            "base_id": [str(r.ref_id) for r in kept],
            "id": [str(r.target_id) for r in kept],
            "confidence": [float(r.confidence) for r in kept],
            "decision": [r.decision.value for r in kept],
            "match_type": [str(r.features.get("match_type", "1:1")) for r in kept],
            "glue": glue,
            "prune": threshold,
        }
    )


def carriageway_pairs(
    pairs: pd.DataFrame, roads: Any, segments: Any, rows: np.ndarray
) -> pd.DataFrame:
    """Pairs of candidate rows that rule 4's carriageway test holds for, both ways round.

    ``centreline``: one two-way road, two one-way segments over a shared stretch of it,
    travelling opposite ways along it, on opposite sides and each at least 2 m off it (rule
    4's exception, the engine's own test). ``split_city``: the mirror, two one-way roads on
    one two-way segment. The cities' roads carry almost no one-way data, so
    ``split_city_geometry`` drops the travel test: two roads on opposite sides of one two-way
    segment, each at least 2 m off it, over a shared stretch. Only ``rows`` (candidates likely
    enough to matter) are tested.
    """
    from crosswalk_engine import links as L
    from crosswalk_engine.projection import project_area_to_metres

    road_lines, segment_lines = project_area_to_metres(
        roads.geometry.to_numpy(), segments.geometry.to_numpy()
    )
    R = L._Lines.build(L.Network(list(roads["id"]), road_lines, roads["class"].to_numpy(object)))
    S = L._Lines.build(
        L.Network(list(segments["id"]), segment_lines, segments["class"].to_numpy(object))
    )
    sub = pairs.iloc[rows]
    road_travel = L._directions_of_travel(sub, "oneway")
    segment_travel = L._directions_of_travel(sub, "base_oneway")
    road = L._make_side(
        R, R.find(sub["id"].to_numpy()), sub[["start", "end"]].to_numpy(float), road_travel
    )
    seg = L._make_side(
        S,
        S.find(sub["base_id"].to_numpy()),
        sub[["base_start", "base_end"]].to_numpy(float),
        segment_travel,
    )
    frames = []
    for kind, line, other in (
        ("centreline", road, seg),
        ("split_city", seg, road),
        ("split_city_geometry", seg, road),
    ):
        a, b, compete, shared = L._share_a_stretch(line)
        same_way, left = L._compare_lines(other, line)
        travel = other.oneway * np.where(same_way, 1, -1)
        apart = np.minimum(np.abs(left[a]), np.abs(left[b])) >= L.CARRIAGEWAY_MIN_OFFSET_M
        opposite_travel = travel[a] * travel[b] < 0
        if kind == "split_city_geometry":
            opposite_travel = np.ones(len(a), dtype=bool)
        hit = (
            compete
            & (line.oneway[a] == 0)
            & (line.oneway[b] == 0)
            & opposite_travel
            & (left[a] * left[b] < 0)
            & apart
        )
        frames.append(
            pd.DataFrame(
                {
                    "kind": kind,
                    "row_a": rows[a[hit]],
                    "row_b": rows[b[hit]],
                    "left_a": left[a[hit]],
                    "left_b": left[b[hit]],
                    "shared_m": shared[hit],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def cmd_pick(args: argparse.Namespace) -> None:
    import shapely
    from crosswalk_engine.links import pick_links

    for dataset in args.cities:
        folder = OUT / "cands" / dataset
        picks = OUT / "picks" / dataset
        picks.mkdir(parents=True, exist_ok=True)
        import geopandas as gpd

        pairs = pd.read_parquet(folder / "pairs.parquet")
        roads = gpd.read_parquet(folder / "roads.parquet")
        segments = gpd.read_parquet(folder / "segments.parquet")
        region = region_of(dataset)
        from crosswalk_engine.contract import MODEL_FEATURE_NAMES

        matrix = pairs[[f"f:{n}" for n in MODEL_FEATURE_NAMES]].to_numpy(float)
        known: dict[str, bool] = {}
        for name, frame, prefix in (("oneway", roads, ""), ("base_oneway", segments, "base_")):
            ids = pairs[f"{prefix}id" if prefix else "id"]
            values = _directions(frame, ids, pairs[f"{prefix}start"], pairs[f"{prefix}end"])
            pairs[name] = values if values is not None else pd.Series(None, index=pairs.index)
            known[name] = values is not None
        conflict = pd.array(
            np.where(np.isnan(pairs["physical_conflict"]), None, pairs["physical_conflict"] == 1),
            dtype="boolean",
        )
        networks = [
            pd.DataFrame(
                {
                    "id": f["id"],
                    "geometry": shapely.to_wkb(f.geometry.to_numpy()),
                    "class": f["class"],
                }
            )
            for f in (roads, segments)
        ]
        utm = roads.estimate_utm_crs()
        roads_m, segments_m = roads.to_crs(utm), segments.to_crs(utm)
        road_pos = {i: n for n, i in enumerate(roads_m["id"])}
        segment_pos = {i: n for n, i in enumerate(segments_m["id"])}
        engine_cols = [
            "id",
            "base_id",
            "geometry",
            "base_geometry",
            *SPANS,
            *(name for name in ("oneway", "base_oneway") if known[name]),
        ]
        timing = []
        for seed in args.seeds:
            model = load_model(region, seed)
            start = time.time()
            raw = model.predict_raw_scores(matrix)
            probability = model.calibrate(raw)
            scored = time.time() - start
            table = pairs[engine_cols].copy()
            table["probability"] = probability
            table["physical_conflict"] = conflict
            start = time.time()
            every = pick_links(
                table, FLOOR, roads=networks[0], segments=networks[1], keep_dropped=True
            )
            engine_s = time.time() - start
            pd.DataFrame(
                {
                    "raw": raw,
                    "probability": probability,
                    "drop_reason": every["drop_reason"].to_numpy(),
                }
            ).to_parquet(picks / f"engine_{seed}.parquet")
            start = time.time()
            results = lab_results(pairs, probability, road_pos, segment_pos)
            lab = pick_lab(dataset, results, roads_m, segments_m, model)
            lab_s = time.time() - start
            lab.to_parquet(picks / f"lab_{seed}.parquet")
            n_engine = int(every["drop_reason"].isna().sum())
            timing.append({"seed": seed, "score_s": scored, "engine_s": engine_s, "lab_s": lab_s})
            log(
                f"{dataset} seed {seed}: engine {n_engine} links ({engine_s:.1f} s), "
                f"lab {len(lab)} ({lab_s:.1f} s), glue {lab['glue'].iloc[0] if len(lab) else 'n/a'}"
            )
        pairs[["oneway", "base_oneway"]].to_parquet(picks / "oneway.parquet")
        (picks / "timing.json").write_text(json.dumps(timing))
    cmd_carriageways(args)


def cmd_carriageways(args: argparse.Namespace) -> None:
    """Carriageway pairs among candidates that any seed scores at least 0.1."""
    import geopandas as gpd

    for dataset in args.cities:
        folder, picks = OUT / "cands" / dataset, OUT / "picks" / dataset
        pairs = pd.read_parquet(folder / "pairs.parquet", columns=["id", "base_id", *SPANS])
        pairs = pairs.join(pd.read_parquet(picks / "oneway.parquet"))
        roads = gpd.read_parquet(folder / "roads.parquet")
        segments = gpd.read_parquet(folder / "segments.parquet")
        top = np.zeros(len(pairs))
        for seed in args.seeds:
            p = pd.read_parquet(picks / f"engine_{seed}.parquet", columns=["probability"])
            top = np.fmax(top, p["probability"].to_numpy())
        table = carriageway_pairs(pairs, roads, segments, np.flatnonzero(top >= 0.1))
        table.to_parquet(picks / "carriageways.parquet")
        log(f"{dataset}: {table.groupby('kind').size().to_dict()}")


# --- report --------------------------------------------------------------------------------

PICKERS = ("lab", "engine")


def development_labels(labels: pd.DataFrame, name: str) -> pd.DataFrame:
    """Match and no-match labels whose target line is on a development tile.

    The loaders already leave the test tiles out; a line with no stored tile is left out
    here too (fail closed). Prints how many rows of the cities each side has (rows only:
    no verdict of a test-tile row is read).
    """
    from crosswalk.evaluation.tile_split import pair_sides

    labels = labels[labels["dataset"].isin(list(CITIES))]
    side = pair_sides(labels, "labels")["side"].to_numpy()
    print(
        f"{name} label rows in these cities by tile side: {pd.Series(side).value_counts().to_dict()}"
    )
    labels = labels[side == "development"]
    labels = labels[labels["label"].isin(["match", "no_match"])].copy()
    labels["gers_id"] = labels["gers_id"].astype(str)
    labels["target_id"] = labels["target_id"].astype(str)
    keys = ["dataset", "gers_id", "target_id"]
    labels = labels.drop_duplicates([*keys, "label"])
    if labels.duplicated(keys).any():
        raise SystemExit(f"{name}: pairs carry both match and no_match labels")
    return labels


def city_tables(dataset: str) -> dict[str, Any]:
    """Pairs with their overlaps in metres, the labels on them, and the curated links."""
    import geopandas as gpd
    from crosswalk_engine.projection import project_area_to_metres

    folder = OUT / "cands" / dataset
    pairs = pd.read_parquet(folder / "pairs.parquet", columns=["id", "base_id", *SPANS])
    roads = gpd.read_parquet(folder / "roads.parquet")
    segments = gpd.read_parquet(folder / "segments.parquet")
    road_lines, segment_lines = project_area_to_metres(
        roads.geometry.to_numpy(), segments.geometry.to_numpy()
    )
    import shapely

    road_len = dict(zip(roads["id"], shapely.length(road_lines), strict=True))
    seg_len = dict(zip(segments["id"], shapely.length(segment_lines), strict=True))
    for prefix, lengths, ids in (("", road_len, pairs["id"]), ("base_", seg_len, pairs["base_id"])):
        a = pairs[f"{prefix}start"].fillna(0.0).to_numpy()
        b = pairs[f"{prefix}end"].fillna(1.0).to_numpy()
        length = ids.map(lengths).to_numpy(float)
        pairs[f"{prefix}t0"] = np.minimum(a, b) * length
        pairs[f"{prefix}t1"] = np.maximum(a, b) * length
    pairs["overlap_m"] = np.minimum(pairs["t1"] - pairs["t0"], pairs["base_t1"] - pairs["base_t0"])
    row_of = {k: i for i, k in enumerate(zip(pairs["base_id"], pairs["id"], strict=True))}
    return {"pairs": pairs, "row_of": row_of}


def curated_rows(dataset: str, row_of: dict) -> tuple[np.ndarray, int]:
    """Rows of the links that pair stitching labels select, and how many links they select."""
    labels = stitching_labels(dataset)
    edges = set()
    for semantics, selected in zip(
        labels["label_semantics"], labels["selected_edges"], strict=True
    ):
        if semantics != "pair":
            continue
        edges |= {(str(e["ref_id"]), str(e["target_id"])) for e in _json_list(selected)}
    rows = np.array(sorted(row_of[e] for e in edges if e in row_of), dtype=int)
    return rows, len(edges)


def competing(links: np.ndarray, curated: np.ndarray, pairs: pd.DataFrame) -> np.ndarray:
    """Links on a curated road that aren't curated and overlap a curated link on that road.

    #511's measure: by more than min(5 m, 30% of the link's stretch of the road).
    """
    road = pairs["id"].to_numpy()
    t0, t1 = pairs["t0"].to_numpy(), pairs["t1"].to_numpy()
    by_road: dict[str, list[int]] = {}
    for r in curated:
        by_road.setdefault(road[r], []).append(r)
    cur = set(curated.tolist())
    hits = []
    for e in links:
        if e in cur or road[e] not in by_road:
            continue
        c = np.array(by_road[road[e]])
        shared = np.minimum(t1[e], t1[c]) - np.maximum(t0[e], t0[c])
        if shared.max() > min(5.0, 0.3 * (t1[e] - t0[e])):
            hits.append(e)
    return np.array(hits, dtype=int)


def measure(links: np.ndarray, city: dict[str, Any], labels: pd.DataFrame) -> dict[str, float]:
    pairs = city["pairs"]
    linked = np.zeros(len(pairs), dtype=bool)
    linked[links] = True
    match, no = (
        labels["row"][labels["label"] == "match"],
        labels["row"][labels["label"] == "no_match"],
    )
    comp = competing(links, city["curated"], pairs)
    wrong_no = no[linked[no]].to_numpy()
    return {
        "links": len(links),
        "match": int(linked[match].sum()),
        "match_n": len(match),
        "no": int(linked[no].sum()),
        "no_n": len(no),
        "no_m": float(pairs["overlap_m"].to_numpy()[wrong_no].sum()),
        "competing": len(comp),
        "competing_m": float(pairs["overlap_m"].to_numpy()[comp].sum()),
        "curated_found": int(linked[city["curated"]].sum()),
        "curated_n": len(city["curated"]),
    }


def _lab_rows(lab: pd.DataFrame, row_of: dict, firm: bool = False) -> np.ndarray:
    if firm:
        lab = lab[lab["decision"] == "match"]
    return np.array([row_of[k] for k in zip(lab["base_id"], lab["id"], strict=True)], dtype=int)


def _md(frame: pd.DataFrame, digits: int = 1) -> str:
    """A markdown table (pandas' to_markdown needs tabulate, which isn't a dependency)."""
    frame = frame.round(digits)
    names = [
        str(n) for n in (frame.index.names if frame.index.name or frame.index.nlevels > 1 else [""])
    ]
    head = [
        *names,
        *(" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in frame.columns),
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key, row in zip(frame.index, frame.itertuples(index=False), strict=True):
        keys = key if isinstance(key, tuple) else (key,)
        lines.append("| " + " | ".join(str(v) for v in (*keys, *row)) + " |")
    return "\n".join(lines)


def cmd_report(args: argparse.Namespace) -> None:
    from crosswalk.labeling.label_store import LabelStore

    current = development_labels(LabelStore.load_human_labels(), "current")
    old = None
    if args.old_human_dir is not None:
        old = development_labels(LabelStore.load_human_labels(args.old_human_dir), "#511-era")
    rows, drops, label_drops, fc, carriage, drift, flips, counts = [], [], [], [], [], [], [], []
    for dataset in args.cities:
        city = city_tables(dataset)
        pairs, row_of = city["pairs"], city["row_of"]
        city["curated"], n_curated_labels = curated_rows(dataset, row_of)
        labels = current[current["dataset"] == dataset].copy()
        labels["row"] = [
            row_of.get(k) for k in zip(labels["gers_id"], labels["target_id"], strict=True)
        ]
        labels = labels.dropna(subset=["row"]).astype({"row": int})
        counts.append(
            {
                "city": dataset,
                "now_match": int(
                    (current["dataset"].eq(dataset) & current["label"].eq("match")).sum()
                ),
                "now_no": int(
                    (current["dataset"].eq(dataset) & current["label"].eq("no_match")).sum()
                ),
                "now_match_on_candidates": int((labels["label"] == "match").sum()),
                "now_no_on_candidates": int((labels["label"] == "no_match").sum()),
            }
        )
        if old is not None:
            o = old[old["dataset"] == dataset]
            counts[-1]["old_match"] = int((o["label"] == "match").sum())
            counts[-1]["old_no"] = int((o["label"] == "no_match").sum())
            o = o[
                np.array(
                    [k in row_of for k in zip(o["gers_id"], o["target_id"], strict=True)],
                    dtype=bool,
                )
            ]
            merged = o[["gers_id", "target_id", "label"]].merge(
                labels[["gers_id", "target_id", "label"]],
                on=["gers_id", "target_id"],
                how="outer",
                suffixes=("_old", "_now"),
            )
            drift.append(merged.fillna("absent").assign(dataset=dataset))
            changed = merged[merged["label_old"] != merged["label_now"]].dropna()
            changed_rows = [
                row_of[(g, t)] for g, t in zip(changed["gers_id"], changed["target_id"])
            ]
        else:
            changed_rows = []
        cw = pd.read_parquet(OUT / "picks" / dataset / "carriageways.parquet")
        verdict = dict(zip(labels["row"], labels["label"], strict=True))
        for seed in args.seeds:
            engine = pd.read_parquet(OUT / "picks" / dataset / f"engine_{seed}.parquet")
            lab = pd.read_parquet(OUT / "picks" / dataset / f"lab_{seed}.parquet")
            picked = {
                "lab": _lab_rows(lab, row_of),
                "engine": np.flatnonzero(engine["drop_reason"].isna().to_numpy()),
                "lab firm (MATCH only)": _lab_rows(lab, row_of, firm=True),
            }
            for picker, links in picked.items():
                rows.append(
                    {
                        "city": dataset,
                        "seed": seed,
                        "picker": picker,
                        **measure(links, city, labels),
                    }
                )
            # Drop reasons of the engine, over pairs at or above the floor.
            p = engine["probability"].to_numpy()
            reason = engine["drop_reason"].fillna("linked").to_numpy()
            above = np.isfinite(p) & (p >= FLOOR)
            for r, n in pd.Series(reason[above]).value_counts().items():
                drops.append({"city": dataset, "seed": seed, "reason": r, "n": n})
            for lab_name in ("match", "no_match"):
                lr = labels["row"][labels["label"] == lab_name].to_numpy()
                lr = lr[above[lr]]
                for r, n in pd.Series(reason[lr]).value_counts().items():
                    label_drops.append(
                        {"city": dataset, "seed": seed, "label": lab_name, "reason": r, "n": n}
                    )
            # Labels corrected since #511: what each picker does with them now.
            lab_linked = set(picked["lab"].tolist())
            for r in changed_rows:
                flips.append(
                    {
                        "city": dataset,
                        "seed": seed,
                        "engine": reason[r]
                        if np.isfinite(p[r]) and p[r] >= FLOOR
                        else "below_floor",
                        "lab_linked": r in lab_linked,
                    }
                )
            # Matches the lab links and the engine doesn't, by the engine's reason.
            lab_set = set(picked["lab"].tolist())
            for r in labels["row"][labels["label"] == "match"]:
                if (r in lab_set) != (reason[r] == "linked"):
                    fc.append(
                        {
                            "city": dataset,
                            "seed": seed,
                            "who": "lab only" if r in lab_set else "engine only",
                            "reason": reason[r],
                            "p": p[r],
                            "overlap_m": pairs["overlap_m"].iat[r],
                        }
                    )
            # Carriageways.
            linked = {k: np.isin(np.arange(len(pairs)), v) for k, v in picked.items()}
            for kind, g in cw.groupby("kind"):
                a, b = g["row_a"].to_numpy(), g["row_b"].to_numpy()
                pa, pb = np.nan_to_num(p[a]), np.nan_to_num(p[b])
                hi, lo = np.where(pa >= pb, a, b), np.where(pa >= pb, b, a)
                one_side = (np.maximum(pa, pb) >= FLOOR) & (np.minimum(pa, pb) < FLOOR)
                both = np.minimum(pa, pb) >= FLOOR
                line = "id" if kind == "centreline" else "base_id"
                rec = {"city": dataset, "seed": seed, "kind": kind, "candidate_pairs": len(g)}
                for picker in ("engine", "lab"):
                    l2 = linked[picker]
                    rec[f"both_linked_{picker}"] = int((l2[a] & l2[b]).sum())
                    rec[f"lines_both_linked_{picker}"] = len(
                        set(pairs[line].to_numpy()[a[l2[a] & l2[b]]])
                    )
                    both_rows = np.concatenate([a[l2[a] & l2[b]], b[l2[a] & l2[b]]])
                    lv = pd.Series([verdict.get(r, "unlabelled") for r in both_rows]).value_counts()
                    rec[f"both_linked_{picker}_labels"] = dict(lv)
                rec["both_above"] = int(both.sum())
                rec["one_above_one_below"] = int(one_side.sum())
                rec["lines_one_below"] = len(set(pairs[line].to_numpy()[a[one_side]]))
                low = pd.Series([verdict.get(r, "unlabelled") for r in lo[one_side]]).value_counts()
                rec["below_sibling_labels"] = dict(low)
                rec["below_sibling_p_ge_0.3"] = int((np.minimum(pa, pb)[one_side] >= 0.3).sum())
                near = np.maximum(np.abs(g["left_a"]), np.abs(g["left_b"])).to_numpy() <= 15.0
                rec["one_below_within_15m"] = int((one_side & near).sum())
                rec["above_sibling_linked_engine"] = int(linked["engine"][hi[one_side]].sum())
                # Both above the floor, but the engine links only one of them: why not the other.
                le = linked["engine"]
                half = both & (le[a] ^ le[b])
                rec["both_above_one_linked_engine"] = int(half.sum())
                other = np.where(le[a], b, a)[half]
                rec["unlinked_reason"] = dict(pd.Series(reason[other]).value_counts())
                carriage.append(rec)
    R = pd.DataFrame(rows)
    seeds = R["seed"].nunique()
    total = R.groupby(["picker", "seed"]).sum(numeric_only=True).groupby(level=0).mean()
    spread = (
        R.groupby(["picker", "seed"]).sum(numeric_only=True).groupby(level=0).agg(["min", "max"])
    )
    print(f"## Totals: {len(args.cities)} cities, mean of {seeds} seeds\n")
    cols = [
        "match",
        "match_n",
        "no",
        "no_n",
        "no_m",
        "competing",
        "competing_m",
        "curated_found",
        "curated_n",
        "links",
    ]
    print(_md(total[cols]))
    print("\nSeed range (min, max):\n")
    print(_md(spread[[(c, s) for c in ("match", "no", "competing") for s in ("min", "max")]], 0))
    per_city = R.groupby(["city", "picker"]).mean(numeric_only=True)[cols]
    print("\n## Per city (mean over seeds)\n")
    print(_md(per_city))
    D = pd.DataFrame(drops).groupby(["reason", "city"])["n"].sum().unstack(fill_value=0) / seeds
    D["all"] = D.sum(axis=1)
    print("\n## Engine: pairs at or above the floor, by drop reason (mean per seed)\n")
    print(_md(D.sort_values("all", ascending=False)))
    LD = (
        pd.DataFrame(label_drops)
        .groupby(["label", "reason"])["n"]
        .sum()
        .unstack(level=0, fill_value=0)
        / seeds
    )
    print("\n## Engine: labelled pairs at or above the floor, by drop reason (mean per seed)\n")
    print(_md(LD))
    F = pd.DataFrame(fc)
    if len(F):
        print("\n## Match labels one picker links and the other doesn't (mean per seed)\n")
        print(_md(F.groupby(["city", "who", "reason"]).size().unstack(fill_value=0) / seeds))
        F.to_parquet(OUT / "match_differences.parquet")
    C = pd.DataFrame(carriage)
    C.to_json(OUT / "carriageways.json", orient="records", indent=1, default_handler=str)
    num = C.drop(columns=["seed"]).groupby(["kind", "city"]).mean(numeric_only=True)
    print("\n## Carriageways (mean per seed)\n")
    print(_md(num))
    print(_md(C.drop(columns=["seed", "city"]).groupby("kind").sum(numeric_only=True) / seeds))
    for kind in sorted(C["kind"].unique()):
        sub = C[C["kind"] == kind]
        for col in (
            "below_sibling_labels",
            "both_linked_engine_labels",
            "both_linked_lab_labels",
            "unlinked_reason",
        ):
            acc: dict[str, float] = {}
            for d in sub[col]:
                for k, v in d.items():
                    acc[k] = acc.get(k, 0) + v / seeds
            print(f"{kind} {col}: {acc}")
    K = pd.DataFrame(counts).set_index("city")
    K.loc["all"] = K.sum()
    print("\n## Labels in these cities (development tiles), and on the candidate pairs\n")
    print(_md(K, 0))
    if drift:
        T = pd.concat(drift)
        print("\n## Label drift on these candidate pairs (development tiles only)\n")
        print(_md(T.groupby(["label_old", "label_now"]).size().to_frame("pairs"), 0))
        print(_md(T.groupby(["dataset", "label_old", "label_now"]).size().unstack(fill_value=0), 0))
    if flips:
        X = pd.DataFrame(flips)
        print(
            "\n## Labels changed since #511 (any direction): engine reason, lab links (per seed)\n"
        )
        print(_md(X.groupby(["city", "engine"]).size().unstack(fill_value=0) / seeds))
        print(_md(X.groupby("city")["lab_linked"].sum().to_frame("lab links") / seeds))
    R.to_parquet(OUT / "measures.parquet")
    timing = {d: json.loads((OUT / "picks" / d / "timing.json").read_text()) for d in args.cities}
    cand = {d: json.loads((OUT / "cands" / d / "candidates.json").read_text()) for d in args.cities}
    print("\n## Timing\n")
    for d in args.cities:
        t = [x for x in timing[d] if "seed" in x]
        print(
            f"{d}: {cand[d]['pairs']} pairs, candidates {cand[d]['seconds']} s, "
            f"engine {np.mean([x['engine_s'] for x in t]):.1f} s/seed, "
            f"lab {np.mean([x['lab_s'] for x in t]):.1f} s/seed"
        )


# --- main ----------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("step", choices=["train", "candidates", "pick", "carriageways", "report"])
    parser.add_argument("cities", nargs="*", help="default: all of CITIES")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="a checkout's data/")
    parser.add_argument("--workers", type=int, default=8, help="processes (one thread each)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--check", action="store_true", help="train: compare with the harness")
    parser.add_argument("--old-human-dir", type=Path, help="report: #511-era human labels")
    args = parser.parse_args()
    args.cities = args.cities or list(CITIES)
    unknown = set(args.cities) - set(CITIES)
    if unknown:
        parser.error(f"unknown cities: {sorted(unknown)}")
    steps = {
        "train": cmd_train,
        "candidates": cmd_candidates,
        "pick": cmd_pick,
        "carriageways": cmd_carriageways,
        "report": cmd_report,
    }
    steps[args.step](args)


if __name__ == "__main__":
    main()
