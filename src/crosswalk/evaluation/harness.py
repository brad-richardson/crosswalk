"""Load the labelled pairs once and score feature/parameter sets out of fold."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from ..config import ENGINE_PHYSICAL_FEATURES, FEATURE_COLUMNS, PENDING_BACKFILL_FEATURES
from .folds import KFOLD_SCHEMES, Fold, make_folds
from .holdout import check_no_holdout_city_overlap
from .regions import dataset_geography

H3_RES = 6  # ~36 km2 cells for the spatial scheme


@dataclass
class EvalFrame:
    """Human-labelled pairs, preprocessed exactly as ``MLMatcher.train`` does.

    ``meta`` holds one row per pair: dataset, gers_id, target_id, label,
    seg_group, city, country, region, type_group, lon, lat, h3_6.
    ``X`` columns follow ``feature_names``.
    """

    meta: pd.DataFrame
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]

    def columns(self, names: list[str]) -> np.ndarray:  # noqa: D102
        missing = [n for n in names if n not in self.feature_names]
        if missing:
            raise ValueError(f"Features not in the frame: {missing}")
        return np.array([self.feature_names.index(n) for n in names])


@dataclass
class ExtraTrainingRows:
    """Rows that only ever train (the engine model's automatic OSM rows), never score.

    ``X`` has the frame's ``feature_names`` columns. A fold leaves out the rows whose
    ``region`` is the region of any of its test rows, so no OSM area near a held-out city
    trains its fold. Each fold weighs them with ``labeling.osm_physical.osm_weights``
    against its own human training rows.
    """

    X: np.ndarray
    y: np.ndarray
    region: np.ndarray
    group: np.ndarray


def engine_osm_rows(
    labels_dir: str | Path, feature_names: list[str], *, include_holdout: bool = False
) -> ExtraTrainingRows:
    """The engine model's OSM training rows (physical values hidden on half), as extra rows.

    Rows in a test tile are left out unless ``include_holdout``.
    """
    from ..labeling.osm_physical import load_engine_osm_examples
    from ..matching.ml import MLMatcher

    rows = load_engine_osm_examples(labels_dir, exclude_test_tiles=not include_holdout)
    X = MLMatcher()._cap_infinities(rows.reindex(columns=feature_names).to_numpy(np.float32))
    return ExtraTrainingRows(
        X=X,
        y=(rows["label"] == "match").astype(int).to_numpy(),
        region=rows["region"].astype(str).to_numpy(),
        group=rows["osm_group"].to_numpy(),
    )


def _pair_midpoints(labels_dir: Path, meta: pd.DataFrame) -> pd.DataFrame:
    """Lon/lat of each pair's reference midpoint (target centroid as fallback)."""
    import shapely

    frames = []
    for path in sorted((labels_dir / "data").glob("dataset=*/data.parquet")):
        ds = path.parent.name.split("=", 1)[1]
        if ds not in set(meta["dataset"]):
            continue
        d = pd.read_parquet(
            path, columns=["gers_id", "target_id", "ref_geometry", "target_geometry"]
        )
        ref = shapely.from_wkb(d["ref_geometry"].to_numpy())
        tgt = shapely.from_wkb(d["target_geometry"].to_numpy())
        pt = shapely.line_interpolate_point(ref, 0.5, normalized=True)
        bad = shapely.is_missing(pt) | shapely.is_empty(pt)
        if bad.any():
            pt[bad] = shapely.centroid(tgt[bad])
        frames.append(
            pd.DataFrame(
                {
                    "dataset": ds,
                    "gers_id": d["gers_id"].astype(str).to_numpy(),
                    "target_id": d["target_id"].astype(str).to_numpy(),
                    "lon": shapely.get_x(pt),
                    "lat": shapely.get_y(pt),
                }
            ).drop_duplicates(["gers_id", "target_id"], keep="last")
        )
    if not frames:
        return pd.DataFrame(columns=["dataset", "gers_id", "target_id", "lon", "lat"])
    return pd.concat(frames, ignore_index=True)


def load_eval_frame(
    labels_dir: str | Path = "labels",
    feature_names: list[str] | None = None,
    *,
    max_hausdorff_m: float = 1000.0,
    allow_stale_features: bool = False,
    include_holdout: bool = False,
) -> EvalFrame:
    """Load human match/no_match labels with ``train()``'s preprocessing.

    The current holdout is left out unless ``include_holdout``: the test tiles' pairs
    (``crosswalk.evaluation.tile_split``) and any held-out datasets
    (:data:`~crosswalk.evaluation.holdout.HOLDOUT_DATASETS`), whose labels and features
    aren't loaded. Leaving it out also refuses a labelled dataset that shares a city with a
    held-out dataset.
    """
    import h3

    from ..eval_utils import classify_dataset_type_group
    from ..labeling.label_store import LabelStore
    from ..matching.ml import MLMatcher, _canonicalize_training_frame, create_segment_groups

    labels_dir = Path(labels_dir)
    names = list(feature_names or FEATURE_COLUMNS)
    matcher = MLMatcher()
    if not include_holdout:
        check_no_holdout_city_overlap(labels_dir)
    df = LabelStore.load_all(
        labels_dir,
        skip_errors=False,
        include_holdout=include_holdout,
    )
    if df.empty or "label" not in df.columns:
        raise ValueError(f"No labels found under {labels_dir}")
    df = df[df["label"].isin({"match", "no_match"})].copy()
    if include_holdout:
        # The test-tile pairs an audit picked by model or rule are never scored.
        from .holdout import drop_unscored_test_pairs

        df = drop_unscored_test_pairs(df)
    if df.empty:
        raise ValueError(f"No match/no_match labels under {labels_dir}")
    matcher._check_feature_versions(df, allow_stale_features=allow_stale_features)
    df = matcher._validate_training_pairs(df, max_hausdorff_m=max_hausdorff_m)
    df = _canonicalize_training_frame(df, source="Evaluation").reset_index(drop=True)

    # Like train(): a missing feature column is an error unless it is pending backfill.
    # The engine's physical features are for OSM targets only: city labels read NaN.
    df[ENGINE_PHYSICAL_FEATURES] = np.nan
    optional = PENDING_BACKFILL_FEATURES
    missing = sorted(set(names) - set(df.columns) - optional)
    if missing:
        raise ValueError(
            f"Labels are missing {len(missing)} features: {missing}. Run crosswalk backfill."
        )
    X = matcher._cap_infinities(df.reindex(columns=names).to_numpy(dtype=np.float32))
    y = (df["label"] == "match").astype(int).to_numpy()

    meta = df[["dataset", "gers_id", "target_id", "label"]].copy()
    meta["gers_id"] = meta["gers_id"].astype(str)
    meta["target_id"] = meta["target_id"].astype(str)
    meta["seg_group"] = create_segment_groups(df).to_numpy()
    datasets = sorted(meta["dataset"].unique())
    geo = pd.DataFrame(
        [
            {"dataset": d, **dataset_geography(d), "type_group": classify_dataset_type_group(d)}
            for d in datasets
        ]
    )
    meta = meta.merge(geo, on="dataset", how="left", validate="many_to_one")
    mids = _pair_midpoints(labels_dir, meta)
    meta = meta.merge(mids, on=["dataset", "gers_id", "target_id"], how="left", validate="1:1")
    meta["h3_6"] = [
        h3.latlng_to_cell(lat, lon, H3_RES) if np.isfinite(lat) and np.isfinite(lon) else f"nan:{i}"
        for i, (lat, lon) in enumerate(zip(meta["lat"], meta["lon"], strict=True))
    ]
    n_missing = int(meta["lat"].isna().sum())
    if n_missing:
        logger.warning(f"{n_missing} pairs have no stored geometry; each is its own spatial cell")
    return EvalFrame(meta=meta, X=X, y=y, feature_names=names)


def base_xgb_params(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """``DEFAULT_XGB_PARAMS`` overridden by ``params``, the base merge ``MLMatcher.train`` does.

    ``_xgb_params`` then sets the per-fold keys (objective, eval_metric, seed, one thread,
    ``scale_pos_weight``), which win over ``params``; ``train()`` lets its kwargs win instead.
    Neither parameter set names those keys, so the result is the same.
    """
    from ..matching.ml import DEFAULT_XGB_PARAMS

    return {**DEFAULT_XGB_PARAMS, **(params or {})}


def _xgb_params(base: dict[str, Any] | None, seed: int, y_train: np.ndarray) -> dict[str, Any]:
    n_pos = int(y_train.sum())
    return {
        **base_xgb_params(base),
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": seed,
        # One thread per fit; folds run in parallel. n_jobs=-1 oversubscribes on
        # shared machines (one fit measured 292 s vs 1.4 s with one thread).
        "n_jobs": 1,
        "scale_pos_weight": (len(y_train) - n_pos) / n_pos if n_pos else 1.0,
    }


def _fit_fold(
    X,
    y,
    fold: Fold,
    cols: np.ndarray,
    params,
    seed: int,
    extra: ExtraTrainingRows | None = None,
    test_regions: frozenset[str] = frozenset(),
) -> tuple[np.ndarray, np.ndarray]:
    import xgboost as xgb

    if not len(fold.test_idx) or len(np.unique(y[fold.train_idx])) < 2:
        return fold.test_idx, np.full(len(fold.test_idx), np.nan)
    X_train, y_train = X[np.ix_(fold.train_idx, cols)], y[fold.train_idx]
    fit_kwargs = {}
    if extra is not None:
        from ..labeling.osm_physical import osm_weights

        keep = ~np.isin(extra.region, list(test_regions))
        weights = np.concatenate(
            [np.ones(len(y_train), np.float32), osm_weights(extra.group[keep], len(y_train))]
        )
        X_train = np.concatenate([X_train, extra.X[np.ix_(keep, cols)]])
        y_train = np.concatenate([y_train, extra.y[keep]])
        fit_kwargs["sample_weight"] = weights
    params = _xgb_params(params, seed, y_train)
    if extra is not None:  # balance classes by weight, as train() does by count
        positive = fit_kwargs["sample_weight"][y_train == 1].sum()
        negative = fit_kwargs["sample_weight"][y_train == 0].sum()
        params["scale_pos_weight"] = float(negative / positive) if positive else 1.0
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, verbose=False, **fit_kwargs)
    return fold.test_idx, model.predict_proba(X[np.ix_(fold.test_idx, cols)])[:, 1]


def run_oof(
    frame: EvalFrame,
    scheme: str,
    *,
    features: list[str] | None = None,
    params: dict[str, Any] | None = None,
    seeds: tuple[int, ...] = (0,),
    k: int = 5,
    manifest: dict | None = None,
    n_workers: int | None = None,
    extra: ExtraTrainingRows | None = None,
) -> np.ndarray:
    """Seed-averaged out-of-fold P(match) for every row of ``frame`` under ``scheme``.

    Raw (uncalibrated) probabilities, so feature and parameter comparisons aren't
    confounded by calibration. ``extra`` rows join every fold's training (see
    :class:`ExtraTrainingRows`).
    """
    import os

    from joblib import Parallel, delayed

    if not seeds:
        raise ValueError("run_oof needs at least one seed")
    if extra is not None and scheme in KFOLD_SCHEMES:
        raise ValueError(
            f"extra rows are kept out of a fold by region; {scheme} folds span every region"
        )
    cols = frame.columns(list(features or frame.feature_names))
    folds = make_folds(frame, scheme, k=k, manifest=manifest)
    workers = n_workers or min(8, os.cpu_count() or 1)
    jobs = [(fold, seed) for seed in seeds for fold in folds]
    results = Parallel(n_jobs=workers)(
        delayed(_fit_fold)(
            frame.X,
            frame.y,
            fold,
            cols,
            params,
            seed,
            extra,
            frozenset(frame.meta["region"].to_numpy()[fold.test_idx].astype(str)),
        )
        for fold, seed in jobs
    )
    total = np.zeros(len(frame.y))
    count = np.zeros(len(frame.y))
    for test_idx, probs in results:
        ok = np.isfinite(probs)
        total[test_idx[ok]] += probs[ok]
        count[test_idx[ok]] += 1
    with np.errstate(invalid="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)
