"""``crosswalk eval --scheme``: run the harness and write its results."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import FEATURE_COLUMNS, FEATURE_VERSION, SPARK_PORTABLE_FEATURES
from .folds import KFOLD_SCHEMES, build_manifest, cluster_labels, make_folds, pair_keys
from .harness import load_eval_frame, run_oof
from .metrics import summarize

FEATURE_SETS = {"full": list(FEATURE_COLUMNS), "spark": list(SPARK_PORTABLE_FEATURES)}
DEFAULT_MANIFEST_DIR = Path("eval/manifests")


def manifest_path(scheme: str, k: int, manifest_dir: Path = DEFAULT_MANIFEST_DIR) -> Path:
    return manifest_dir / f"{scheme}-k{k}.json"


def load_manifest(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def freeze_manifest(
    labels_dir: Path, scheme: str, k: int = 5, manifest_dir: Path = DEFAULT_MANIFEST_DIR
) -> tuple[Path, dict]:
    """Write the current fold assignment for a k-fold scheme; bump the version on change."""
    if scheme not in KFOLD_SCHEMES:
        raise ValueError(f"Only k-fold schemes have manifests ({KFOLD_SCHEMES}), not {scheme!r}")
    frame = load_eval_frame(labels_dir)
    path = manifest_path(scheme, k, manifest_dir)
    manifest = build_manifest(frame, scheme, k, previous=load_manifest(path))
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


def run_scheme_eval(
    labels_dir: Path,
    scheme: str,
    *,
    feature_set: str = "full",
    n_seeds: int = 1,
    k: int = 5,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    n_boot: int = 1000,
) -> SchemeResult:
    """Out-of-fold scoring of one feature set under one scheme, with summary metrics."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set!r}; choose from {list(FEATURE_SETS)}")
    frame = load_eval_frame(labels_dir)
    manifest = (
        load_manifest(manifest_path(scheme, k, manifest_dir)) if scheme in KFOLD_SCHEMES else None
    )
    seeds = tuple(range(n_seeds))
    probs = run_oof(
        frame, scheme, features=FEATURE_SETS[feature_set], seeds=seeds, k=k, manifest=manifest
    )
    scored = np.isfinite(probs)
    meta, y, p = frame.meta[scored].reset_index(drop=True), frame.y[scored], probs[scored]
    summary = summarize(meta, y, p, n_boot=n_boot)
    summary["n_unscored"] = int((~scored).sum())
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
    )


def write_result(result: SchemeResult, output_dir: Path) -> Path:
    """Write summary JSON, per-dataset/region/type CSVs and the OOF parquet."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = output_dir / "harness" / f"{stamp}_{result.scheme}_{result.feature_set}"
    out.mkdir(parents=True, exist_ok=True)
    s = result.summary
    for name in ("by_dataset", "by_region", "by_type_group"):
        s[name].to_csv(out / f"{name}.csv", index=False)
    payload = {
        "scheme": result.scheme,
        "feature_set": result.feature_set,
        "feature_version": FEATURE_VERSION,
        "n_folds": result.n_folds,
        "manifest_version": result.manifest_version,
        "n_unscored": s["n_unscored"],
        "pooled": s["pooled"],
        "pooled_ci90_region_bootstrap": s["pooled_ci90_region_bootstrap"],
        "macro_by_dataset": s["macro_by_dataset"],
        "macro_by_region": s["macro_by_region"],
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    result.oof.to_parquet(out / "oof.parquet", index=False)
    return out
