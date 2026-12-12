"""``crosswalk eval --scheme``: run the harness and write its results."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from ..config import (
    ENGINE_MODEL_FEATURES,
    ENGINE_PHYSICAL_FEATURES,
    FEATURE_COLUMNS,
    FEATURE_VERSION,
    SPARK_PORTABLE_XGB_PARAMS,
)
from ..labeling.osm_physical import engine_osm_examples_present
from .folds import (
    KFOLD_SCHEMES,
    build_manifest,
    cluster_labels,
    make_folds,
    manifest_coverage,
    pair_keys,
    without_datasets,
)
from .harness import (
    EvalFrame,
    ExtraTrainingRows,
    base_xgb_params,
    engine_osm_rows,
    load_eval_frame,
    run_oof,
)
from .holdout import excluded_datasets, holdout_record
from .metrics import summarize

FEATURE_SETS = {"full": list(FEATURE_COLUMNS), "spark": list(ENGINE_MODEL_FEATURES)}
#: The XGBoost parameters each feature set is fitted with, by name: the 83 with the native
#: model's ``DEFAULT_XGB_PARAMS``, the engine's 38 with ``SPARK_PORTABLE_XGB_PARAMS`` over
#: those defaults, as ``crosswalk export-spark-model`` fits the shipped Spark model. The
#: spark set also trains each fold on the engine's automatic OSM rows, as that model does
#: (``harness.ExtraTrainingRows``); only human labels are scored.
FEATURE_SET_PARAMS: dict[str, tuple[str, dict[str, Any] | None]] = {
    "full": ("DEFAULT_XGB_PARAMS", None),
    "spark": ("SPARK_PORTABLE_XGB_PARAMS", dict(SPARK_PORTABLE_XGB_PARAMS)),
}
DEFAULT_MANIFEST_DIR = Path("eval/manifests")


def manifest_path(scheme: str, k: int, manifest_dir: Path = DEFAULT_MANIFEST_DIR) -> Path:
    return manifest_dir / f"{scheme}-k{k}.json"


def load_manifest(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def freeze_manifest(
    labels_dir: Path,
    scheme: str,
    k: int = 5,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    *,
    include_holdout: bool = False,
) -> tuple[Path, dict]:
    """Write the current fold assignment for a k-fold scheme; bump the version on change.

    Without ``include_holdout`` the holdout's labels aren't loaded, and its frozen
    assignments in the existing manifest are carried over unchanged.
    """
    if scheme not in KFOLD_SCHEMES:
        raise ValueError(f"Only k-fold schemes have manifests ({KFOLD_SCHEMES}), not {scheme!r}")
    frame = load_eval_frame(labels_dir, include_holdout=include_holdout)
    path = manifest_path(scheme, k, manifest_dir)
    manifest = build_manifest(
        frame,
        scheme,
        k,
        previous=load_manifest(path),
        carry_datasets=excluded_datasets(include_holdout),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return path, manifest


@dataclass
class SchemeResult:
    scheme: str
    feature_set: str
    summary: dict[str, Any]
    n_folds: int
    manifest_version: int | None
    oof: pd.DataFrame
    n_seeds: int = 1
    first_seed: int = 0
    k: int | None = None
    manifest_file: str | None = None
    manifest_coverage: dict[str, float] | None = None
    labels_sha256: str = ""
    params_name: str = "DEFAULT_XGB_PARAMS"
    xgb_params: dict[str, Any] = field(default_factory=dict)
    #: What the run did with the current holdout (see ``holdout.holdout_record``).
    holdout: dict[str, Any] = field(default_factory=dict)
    #: Hashes of every input that moves the numbers, and the versions that fit them
    #: (see :func:`input_fingerprints`).
    fingerprints: dict[str, Any] = field(default_factory=dict)


def labels_fingerprint(meta: pd.DataFrame) -> str:
    """sha256 over the sorted (pair key, label) rows: ties a number to a label set."""
    import hashlib

    rows = sorted(zip(pair_keys(meta).tolist(), meta["label"].astype(str), strict=True))
    return hashlib.sha256("\n".join(f"{k}\t{v}" for k, v in rows).encode()).hexdigest()


def _sha256(*parts: Any) -> str:
    """sha256 over arrays in order: floats as little-endian float64 with one NaN pattern."""
    import hashlib

    h = hashlib.sha256()
    for part in parts:
        a = np.asarray(part)
        h.update(f"{a.dtype.kind}{a.shape}".encode())
        if a.dtype.kind == "f":
            a = np.ascontiguousarray(a, dtype="<f8")
            h.update(np.where(np.isnan(a), np.nan, a).tobytes())
        else:
            h.update("\x1f".join(map(str, a.ravel().tolist())).encode())
        h.update(b"\x1e")
    return h.hexdigest()


def input_fingerprints(
    frame: EvalFrame, extra: ExtraTrainingRows | None, features: list[str]
) -> dict[str, Any]:
    """What a run's numbers depend on beyond the labels, for ``scripts/check_loro_floor.py``.

    - ``features_sha256``: the scored rows in training order (pair key, label and the
      stored values of the features used);
    - ``osm_rows_sha256``: the automatic OSM training rows in order (the features used,
      label, region and weight group), None without them;
    - ``regions_sha256``: each dataset's region, which the loro folds follow;
    - ``feature_list_sha256``: the feature names in model order;
    - the xgboost and numpy versions and the platform (``system-machine``): float
      results may differ between them.
    """
    import platform

    import xgboost

    cols = frame.columns(features)
    names = np.array(features)
    regions = sorted(set(zip(frame.meta["dataset"].astype(str), frame.meta["region"].astype(str))))
    return {
        "features_sha256": _sha256(names, pair_keys(frame.meta), frame.y, frame.X[:, cols]),
        "osm_rows_sha256": None
        if extra is None
        else _sha256(names, extra.X[:, cols], extra.y, extra.region, extra.group),
        "regions_sha256": _sha256(np.array([f"{d}\t{r}" for d, r in regions])),
        "feature_list_sha256": _sha256(names),
        "xgboost_version": xgboost.__version__,
        "numpy_version": np.__version__,
        "platform": f"{platform.system()}-{platform.machine()}",
    }


def run_scheme_eval(
    labels_dir: Path,
    scheme: str,
    *,
    feature_set: str = "full",
    n_seeds: int = 1,
    first_seed: int = 0,
    k: int = 5,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    n_boot: int = 1000,
    include_holdout: bool = False,
) -> SchemeResult:
    """Out-of-fold scoring of one feature set under one scheme, with summary metrics.

    The current holdout is left out unless ``include_holdout``; the result's
    ``holdout`` records which.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}; choose from {list(FEATURE_SETS)}")
    if n_seeds < 1:
        raise ValueError("--seeds must be at least 1")
    frame = load_eval_frame(
        labels_dir,
        feature_names=[*FEATURE_COLUMNS, *ENGINE_PHYSICAL_FEATURES],
        include_holdout=include_holdout,
    )
    kfold = scheme in KFOLD_SCHEMES
    extra = None
    if feature_set == "spark":
        if kfold:
            # OSM rows are kept out of a fold by region, and a k-fold test fold spans every
            # region: almost none would remain, at the whole OSM weight.
            logger.warning(
                f"--scheme {scheme} trains on human labels only; the engine model also "
                "trains on OSM rows, so use --scheme loro, locity or lodo to measure it"
            )
        elif engine_osm_examples_present(labels_dir):
            extra = engine_osm_rows(
                labels_dir, frame.feature_names, include_holdout=include_holdout
            )
        else:
            logger.warning(f"No engine OSM examples under {labels_dir}/auto: human labels only")
    holdout = holdout_record(labels_dir, include_holdout)
    mpath = manifest_path(scheme, k, manifest_dir) if kfold else None
    manifest = load_manifest(mpath) if kfold else None
    # Left-out datasets' frozen pairs are absent on purpose, not "no longer labelled".
    manifest = without_datasets(manifest, excluded_datasets(include_holdout))
    seeds = tuple(range(first_seed, first_seed + n_seeds))
    params_name, params = FEATURE_SET_PARAMS[feature_set]
    probs = run_oof(
        frame,
        scheme,
        features=FEATURE_SETS[feature_set],
        params=params,
        seeds=seeds,
        k=k,
        manifest=manifest,
        extra=extra,
    )
    scored = np.isfinite(probs)
    meta, y, p = frame.meta[scored].reset_index(drop=True), frame.y[scored], probs[scored]
    summary = summarize(meta, y, p, n_boot=n_boot)
    summary["n_unscored"] = int((~scored).sum())
    summary["osm_training_rows"] = 0 if extra is None else int(len(extra.y))
    oof = frame.meta[["dataset", "gers_id", "target_id", "region", "city"]].copy()
    oof["pair_key"] = pair_keys(frame.meta)
    oof["label"] = frame.y
    oof["p"] = probs
    oof["cluster"] = cluster_labels(frame, scheme)
    return SchemeResult(
        scheme=scheme,
        feature_set=feature_set,
        summary=summary,
        n_folds=len(make_folds(frame, scheme, k=k, manifest=manifest)),
        manifest_version=(manifest or {}).get("version"),
        oof=oof,
        n_seeds=n_seeds,
        first_seed=first_seed,
        k=k if kfold else None,
        manifest_file=str(mpath) if manifest is not None else None,
        manifest_coverage=manifest_coverage(frame.meta, manifest),
        labels_sha256=labels_fingerprint(frame.meta),
        params_name=params_name,
        xgb_params=base_xgb_params(params),
        holdout=holdout,
        fingerprints=input_fingerprints(frame, extra, FEATURE_SETS[feature_set]),
    )


def write_result(result: SchemeResult, output_dir: Path) -> Path:
    """Write summary JSON, per-dataset/region/type CSVs and the OOF parquet."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = output_dir / "harness" / f"{stamp}_{result.scheme}_{result.feature_set}"
    out.mkdir(parents=True, exist_ok=True)
    s = result.summary
    for name in ("by_dataset", "by_region", "by_type_group"):
        s[name].to_csv(out / f"{name}.csv", index=False)
    from ..provenance import source_commit_provenance

    prov = source_commit_provenance()
    payload = {
        "scheme": result.scheme,
        "feature_set": result.feature_set,
        "feature_version": FEATURE_VERSION,
        "xgb_params_name": result.params_name,
        "xgb_params": result.xgb_params,
        "xgb_per_fold": "objective binary:logistic, eval_metric logloss, random_state = seed, "
        "n_jobs 1, scale_pos_weight = negatives / positives in the training fold"
        + (
            " (by weight); the engine's OSM rows train every fold outside their region"
            if result.feature_set == "spark"
            else ""
        ),
        "n_seeds": result.n_seeds,
        "first_seed": result.first_seed,
        "k": result.k,
        "threshold": 0.5,
        "probabilities": "raw (uncalibrated) out-of-fold",
        "labels_sha256": result.labels_sha256,
        "source_commit": prov.get("sha"),
        "tracked_dirty": prov.get("tracked_dirty"),
        "n_folds": result.n_folds,
        "manifest_file": result.manifest_file,
        "manifest_version": result.manifest_version,
        "manifest_coverage": result.manifest_coverage,
        **result.holdout,
        **result.fingerprints,
        "n_unscored": s["n_unscored"],
        "osm_training_rows": s.get("osm_training_rows", 0),
        "n_regions": s["n_regions"],
        "n_datasets": s["n_datasets"],
        "pooled": s["pooled"],
        "pooled_ci90_region_bootstrap": s["pooled_ci90_region_bootstrap"],
        "pooled_ci90_dataset_bootstrap": s["pooled_ci90_dataset_bootstrap"],
        "macro_by_dataset": s["macro_by_dataset"],
        "macro_by_region": s["macro_by_region"],
        "macro_groups_by_dataset": s["macro_groups_by_dataset"],
        "macro_groups_by_region": s["macro_groups_by_region"],
    }
    (out / "summary.json").write_text(
        json.dumps(payload, indent=2, allow_nan=True) + "\n", encoding="utf-8"
    )
    result.oof.to_parquet(out / "oof.parquet", index=False)
    return out
