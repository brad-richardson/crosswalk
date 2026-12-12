"""The test tiles' first numbers (2026-12-12): a development baseline and one test-tile read.

See ``README.md`` beside this file. Two measurements, each run once:

``loro OUT``
    ``crosswalk eval --scheme loro --feature-set spark --seed 42`` on development labels (the
    test tiles left out), with the harness capped at 2 worker processes for a shared machine
    (the scores don't depend on it: every fit is single-threaded and seeded).
``test OUT``
    Train the development twin once: the recipe of ``export-spark-model --ship``
    (``refit_full=True``, OSM rows, ``engine_physical=True``, ``SPARK_PORTABLE_XGB_PARAMS``,
    seed 42) on development labels only (``exclude_holdout=True``, so no test-tile pair and no
    OSM row in a test tile). Then score every test-tile pair once, raw probability at 0.5,
    as the LORO baseline scores. The bundled model isn't touched.
``counts OUT``
    Test-set size and verdict mix per dataset and region, on the labels training can use.

Run with ``nice -n 10`` and 2 threads::

    nice -n 10 uv run python research/tile_split_2026-12/measure.py loro OUT
    nice -n 10 uv run python research/tile_split_2026-12/measure.py test OUT
"""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import numpy as np

LABELS = Path(__file__).parents[2] / "labels"
SEED = 42
WORKERS = 2


def _counts(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score

    pred = (p >= 0.5).astype(int)
    return {
        "n": int(len(y)),
        "match": int(y.sum()),
        "no_match": int((1 - y).sum()),
        "wrong": int(((pred == 1) & (y == 0)).sum()),
        "missed": int(((pred == 0) & (y == 1)).sum()),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(y, pred)), 4),
    }


def cmd_loro(out: Path) -> dict:
    from crosswalk.evaluation import harness, report

    report.run_oof = functools.partial(harness.run_oof, n_workers=WORKERS)
    result = report.run_scheme_eval(LABELS, "loro", feature_set="spark", first_seed=SEED)
    report.write_result(result, out)
    oof = result.oof
    y, p = oof["label"].to_numpy(), oof["p"].to_numpy()
    ok = np.isfinite(p)
    summary = {
        "command": "crosswalk eval --scheme loro --feature-set spark --seed 42",
        "labels": int(len(y)),
        "datasets": int(oof["dataset"].nunique()),
        "regions": int(oof["region"].nunique()),
        "unscored": int((~ok).sum()),
        "osm_training_rows": result.summary["osm_training_rows"],
        "holdout": result.holdout,
        **_counts(y[ok], p[ok]),
    }
    print(json.dumps(summary, indent=2))
    return summary


def cmd_test(out: Path) -> dict:
    from crosswalk.config import (
        ENGINE_PHYSICAL_FEATURES,
        FEATURE_COLUMNS,
        SPARK_PORTABLE_FEATURES,
        SPARK_PORTABLE_XGB_PARAMS,
    )
    from crosswalk.evaluation.harness import load_eval_frame
    from crosswalk.evaluation.tile_split import pairs_in_test_tiles
    from crosswalk.matching.ml import MLMatcher

    out.mkdir(parents=True, exist_ok=True)
    matcher = MLMatcher()
    matcher.train(
        labels_dir=str(LABELS),
        test_size=0.2,
        binary=True,
        exclude_features=[f for f in FEATURE_COLUMNS if f not in SPARK_PORTABLE_FEATURES],
        seed=SEED,
        refit_full=True,
        osm_examples=True,
        engine_physical=True,
        exclude_holdout=True,
        n_jobs=WORKERS,
        **SPARK_PORTABLE_XGB_PARAMS,
    )
    options = matcher.training_metadata["training_options"]
    assert options["test_split"] is not None, "the twin must leave the test tiles out"

    names = [*FEATURE_COLUMNS, *ENGINE_PHYSICAL_FEATURES]
    full = load_eval_frame(LABELS, names, include_holdout=True)
    dev = load_eval_frame(LABELS, names)
    test = pairs_in_test_tiles(full.meta, LABELS)
    keys = ["dataset", "gers_id", "target_id"]
    dev_keys = set(map(tuple, dev.meta[keys].to_numpy()))
    assert not any(tuple(k) in dev_keys for k in full.meta.loc[test, keys].to_numpy())
    assert len(dev.y) + int(test.sum()) == len(full.y)

    X = full.X[np.ix_(np.flatnonzero(test), full.columns(matcher.feature_names))]
    p = matcher.model.predict_proba(X)[:, 1]
    y = full.y[test]
    meta = full.meta.loc[test, [*keys, "region", "label"]].assign(p=p)
    meta.to_parquet(out / "test_tile_scores.parquet")
    by_region = {
        region: _counts(g["label"].eq("match").astype(int).to_numpy(), g["p"].to_numpy())
        for region, g in meta.groupby("region")
    }
    summary = {
        "model": "development twin, seed 42, refit on development labels only",
        "training_human_labels": matcher.training_metadata["counts"]["human_labeled"],
        "test_split": options["test_split"],
        **_counts(y, p),
        "by_region": by_region,
    }
    print(json.dumps(summary, indent=2))
    return summary


def cmd_counts(out: Path) -> dict:
    from crosswalk.evaluation.tile_split import split_report

    report = split_report(LABELS)
    out.mkdir(parents=True, exist_ok=True)
    (out / "split_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("by_")}, indent=2))
    return report


if __name__ == "__main__":
    command, target = sys.argv[1], Path(sys.argv[2])
    result = {"loro": cmd_loro, "test": cmd_test, "counts": cmd_counts}[command](target)
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{command}.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
