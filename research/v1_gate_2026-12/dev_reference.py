"""Development reference numbers for the v1.0 holdout registration.

See ``docs/V1_HOLDOUT_REGISTRATION.md``. Everything here reads **development labels only**:
``load_eval_frame`` and ``MLMatcher.train`` with their defaults, which leave out the current
holdout and the reserved datasets (``crosswalk.evaluation.holdout``). Nothing here takes
``include_holdout`` or a non-development ``purpose``.

The v1.0 holdout rejoined development after its read (2026-12-11), so the current holdout is
empty. Every label load here runs inside ``holdout.v1_read_holdout()``, which makes the v1.0
holdout (``V1_READ_REGIONS``) current again, so the twin and its folds are rebuilt on the
development labels of the read.

The model is the *development twin* of the shipped engine model: the recipe of
``crosswalk export-spark-model --ship`` (``MLMatcher.train`` with ``refit_full=True``,
``osm_examples=True``, ``engine_physical=True``, ``SPARK_PORTABLE_XGB_PARAMS``, the pinned
``ENGINE_SCALE_POS_WEIGHT``, isotonic calibration on grouped out-of-fold scores of the human
rows), with the holdout left out (``exclude_holdout=True``).

Subcommands (``uv run python research/v1_gate_2026-12/dev_reference.py ...``):

``twin OUT``
    Build the seed-42 twin with ``MLMatcher.train`` and write ``model.json`` and
    ``manifest.json`` (as ``export-spark-model`` would), print their sha256, and check that
    :func:`twin_fit` below (used for the folds) gives the same raw scores and calibration
    knots on every development row.
``folds OUT [WORKERS]``
    Fit the twin recipe once per held-out unit and seed, for leave-one-city-out and
    leave-one-region-out, and write every development row's out-of-fold raw and calibrated
    probability to ``OUT/oof.parquet``.
``harness OUT [WORKERS]``
    The same development rows under ``run_oof`` as ``crosswalk eval --scheme loro|locity
    --feature-set spark --seeds 5`` fits them (class weight balanced per fold, raw scores, no
    calibration), for comparison with earlier harness numbers. Called directly rather than
    through the CLI, whose run record counts the holdout's label rows.
``summarize OUT JSON``
    Metrics at the production operating point, per unit and macro, by dataset type, the
    city bootstrap and the 7-city read simulation behind the proposed bars.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from crosswalk.config import (
    ENGINE_MODEL_FEATURES,
    ENGINE_PHYSICAL_FEATURES,
    ENGINE_SCALE_POS_WEIGHT,
    FEATURE_COLUMNS,
    SPARK_PORTABLE_FEATURES,
    SPARK_PORTABLE_XGB_PARAMS,
)

LABELS = Path("labels")
SEEDS = (42, 43, 44, 45, 46)
TWIN_SEED = 42
#: The operating point: ``pick_links``'s default ``min_probability`` on the calibrated
#: ``probability`` column (manifest ``threshold``), a pair with ``physical_conflict`` never
#: linked. City rows carry no physical values, so the flag is never set on them.
THRESHOLD = 0.5
SCHEMES = {"locity": "city", "loro": "region"}
N_BOOT = 10_000


def feature_names() -> list[str]:
    """The engine model's columns in ``MLMatcher.train``'s order."""
    names = [f for f in FEATURE_COLUMNS if f in SPARK_PORTABLE_FEATURES]
    names += list(ENGINE_PHYSICAL_FEATURES)
    assert names == list(ENGINE_MODEL_FEATURES), "feature order differs from the engine model"
    return names


def twin_params(seed: int, n_jobs: int = 1) -> dict:
    """``MLMatcher.train``'s parameters for the engine model (kwargs win, as there)."""
    from crosswalk.matching.ml import DEFAULT_XGB_PARAMS

    return {
        **DEFAULT_XGB_PARAMS,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": seed,
        "n_jobs": n_jobs,
        "scale_pos_weight": ENGINE_SCALE_POS_WEIGHT,
        **SPARK_PORTABLE_XGB_PARAMS,
    }


def load_frames():
    """(development eval frame, OSM rows in ``train()``'s canonical order)."""
    from crosswalk.evaluation.harness import load_eval_frame
    from crosswalk.evaluation.holdout import v1_read_holdout
    from crosswalk.labeling.osm_physical import load_engine_osm_examples
    from crosswalk.matching.ml import _canonicalize_training_frame

    with v1_read_holdout():
        frame = load_eval_frame(LABELS, feature_names())  # development: holdout left out
    phys = frame.columns(list(ENGINE_PHYSICAL_FEATURES))
    assert np.isnan(frame.X[:, phys]).all(), "city rows must carry no physical values"
    # The v1.0 read had no test tiles: every OSM row trained the twin.
    osm = _canonicalize_training_frame(
        load_engine_osm_examples(LABELS, exclude_test_tiles=False), source="OSM-drift"
    )
    return frame, osm.reset_index(drop=True)


def osm_arrays(osm: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Features, labels, fold groups (target way) and weight groups of the OSM rows."""
    from crosswalk.matching.ml import MLMatcher

    X = MLMatcher()._cap_infinities(osm.reindex(columns=feature_names()).to_numpy(np.float32))
    y = (osm["label"] == "match").astype(int).to_numpy()
    return X, y, osm["target_id"].astype(str).to_numpy(), osm["osm_group"].to_numpy()


def twin_fit(Xh, yh, groups_h, Xo, yo, groups_o, weight_groups_o, seed: int, n_jobs: int = 1):
    """``MLMatcher._refit_on_all_labels`` for the engine model: (XGBClassifier, calibrator)."""
    import xgboost as xgb
    from sklearn.model_selection import GroupKFold

    from crosswalk.labeling.osm_physical import osm_weights
    from crosswalk.matching.calibration import fit_isotonic_oof
    from crosswalk.matching.ml import _fold_weights, _with_osm_groups

    params = twin_params(seed, n_jobs)
    X = np.concatenate([Xh, Xo])
    y = np.concatenate([yh, yo])
    weights = np.concatenate([np.ones(len(Xh), np.float32), osm_weights(weight_groups_o, len(Xh))])
    groups = _with_osm_groups(pd.Series(groups_h), groups_o)
    oof = np.full(len(X), np.nan)
    for tr, te in GroupKFold(n_splits=min(5, int(groups.nunique()))).split(X, y, groups):
        fold = xgb.XGBClassifier(**{**params, "n_jobs": 1})
        fold.fit(X[tr], y[tr], **_fold_weights(tr, len(Xh), weight_groups_o))
        oof[te] = fold.predict_proba(X[te])[:, 1]
    calibrator = fit_isotonic_oof(oof[: len(Xh)], yh)
    model = xgb.XGBClassifier(**params)
    model.fit(X, y, verbose=False, sample_weight=weights)
    return model, calibrator


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_twin(out: Path, seed: int = TWIN_SEED):
    """Train the twin through the shipping code path; write ``model.json`` and
    ``manifest.json`` (as ``export-spark-model`` would) under ``out``. Returns the matcher."""
    from crosswalk_engine.model import MODEL_DIGEST_KEY, model_digest

    from crosswalk.evaluation.holdout import v1_read_holdout
    from crosswalk.matching.ml import MLMatcher
    from crosswalk.model_export import build_spark_model_manifest

    out.mkdir(parents=True, exist_ok=True)
    exclude = [f for f in FEATURE_COLUMNS if f not in SPARK_PORTABLE_FEATURES]
    matcher = MLMatcher()
    # export-spark-model --ship's call, except exclude_holdout=True (the development
    # default) and n_jobs capped for a shared machine (the model bytes don't depend on it).
    # The v1.0 holdout is made current again, as it was when the twin was pinned.
    with v1_read_holdout():
        matcher.train(
            labels_dir=str(LABELS),
            test_size=0.2,
            binary=True,
            exclude_features=exclude,
            seed=seed,
            refit_full=True,
            osm_examples=True,
            engine_physical=True,
            exclude_holdout=True,
            n_jobs=4,
            **SPARK_PORTABLE_XGB_PARAMS,
        )
    assert matcher.feature_names == feature_names()
    matcher.model.get_booster().save_model(str(out / "model.json"))
    manifest = build_spark_model_manifest(matcher)
    manifest[MODEL_DIGEST_KEY] = model_digest((out / "model.json").read_bytes())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return matcher


def calibration_sha256(manifest: dict) -> str:
    """The pinned hash of a manifest's calibration knots."""
    canonical = json.dumps(manifest["calibration"], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def cmd_twin(out: Path) -> None:
    """Build the seed-42 twin through the shipping code path and check :func:`twin_fit`."""
    matcher = build_twin(out)
    manifest = json.loads((out / "manifest.json").read_text())

    frame, osm = load_frames()
    Xo, yo, go, wo = osm_arrays(osm)
    model, calibrator = twin_fit(
        frame.X, frame.y, frame.meta["seg_group"].to_numpy(), Xo, yo, go, wo, TWIN_SEED, 4
    )
    a = matcher.model.predict_proba(frame.X)[:, 1]
    b = model.predict_proba(frame.X)[:, 1]
    same_knots = np.array_equal(
        matcher.calibrator.x_thresholds, calibrator.x_thresholds
    ) and np.array_equal(matcher.calibrator.y_thresholds, calibrator.y_thresholds)
    record = {
        "model_sha256": _sha256(out / "model.json"),
        "manifest_sha256": _sha256(out / "manifest.json"),
        "calibration_sha256": calibration_sha256(manifest),
        "human_rows": int(len(frame.y)),
        "osm_rows": int(len(osm)),
        "twin_fit_max_abs_raw_diff": float(np.max(np.abs(a - b))),
        "twin_fit_same_calibration": bool(same_knots),
        "refit": manifest["training_metadata"].get("refit", {}).get("counts", {}),
        "class_weight": manifest["training_metadata"].get("class_weight"),
        "hyperparams": manifest["hyperparams"],
    }
    (out / "twin_record.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(json.dumps(record, indent=2, default=str))


def _fold_job(frame_X, frame_y, seg, Xo, yo, go, wo, test, keep_osm, seed):
    train = ~test
    model, calibrator = twin_fit(
        frame_X[train],
        frame_y[train],
        seg[train],
        Xo[keep_osm],
        yo[keep_osm],
        go[keep_osm],
        wo[keep_osm],
        seed,
    )
    raw = model.predict_proba(frame_X[test])[:, 1]
    return np.flatnonzero(test), raw, calibrator.transform(raw)


def cmd_folds(out: Path, workers: int) -> None:
    """Out-of-fold scores of the twin recipe for every development row, unit and seed."""
    from joblib import Parallel, delayed

    out.mkdir(parents=True, exist_ok=True)
    frame, osm = load_frames()
    Xo, yo, go, wo = osm_arrays(osm)
    seg = frame.meta["seg_group"].to_numpy()
    meta = frame.meta
    jobs = []
    for scheme, column in SCHEMES.items():
        for unit in sorted(meta[column].astype(str).unique()):
            test = (meta[column].astype(str) == unit).to_numpy()
            if scheme == "locity":
                # Leave out the OSM areas of the held-out city's country (MLMatcher.train's
                # rule for exclude_datasets; it covers every OSM area within 100 km of a
                # development city).
                keep = ~osm["country"].isin(set(meta.loc[test, "country"])).to_numpy()
            else:
                # As `crosswalk eval --scheme loro --feature-set spark`: OSM rows of the region.
                keep = (osm["region"].astype(str) != unit).to_numpy()
            for seed in SEEDS:
                jobs.append((scheme, unit, seed, test, keep))
    print(f"{len(jobs)} fits of the twin recipe, {workers} workers", flush=True)
    results = Parallel(n_jobs=workers, verbose=5)(
        delayed(_fold_job)(frame.X, frame.y, seg, Xo, yo, go, wo, test, keep, seed)
        for _, _, seed, test, keep in jobs
    )
    rows = []
    for (scheme, unit, seed, _, keep), (idx, raw, cal) in zip(jobs, results, strict=True):
        rows.append(
            pd.DataFrame(
                {
                    "scheme": scheme,
                    "unit": unit,
                    "seed": seed,
                    "row": idx,
                    "raw": raw,
                    "probability": cal,
                    "osm_rows": int(keep.sum()),
                }
            )
        )
    oof = pd.concat(rows, ignore_index=True)
    base = meta[["dataset", "city", "country", "region", "type_group"]].copy()
    base["y"] = frame.y
    base["type"] = [dataset_type(d) for d in base["dataset"]]
    base.reset_index(names="row").to_parquet(out / "rows.parquet")
    oof.to_parquet(out / "oof.parquet")
    print(f"wrote {len(oof)} out-of-fold scores to {out}")


def cmd_harness(out: Path, workers: int) -> None:
    """``crosswalk eval --feature-set spark --seeds 5`` scores for loro and locity."""
    from crosswalk.evaluation.harness import engine_osm_rows, load_eval_frame, run_oof
    from crosswalk.evaluation.holdout import v1_read_holdout
    from crosswalk.evaluation.report import FEATURE_SET_PARAMS

    out.mkdir(parents=True, exist_ok=True)
    with v1_read_holdout():
        frame = load_eval_frame(LABELS, [*FEATURE_COLUMNS, *ENGINE_PHYSICAL_FEATURES])
    extra = engine_osm_rows(LABELS, frame.feature_names, include_holdout=True)  # no tiles in v1.0
    _, params = FEATURE_SET_PARAMS["spark"]
    result = frame.meta[["dataset", "city", "region"]].copy()
    result["y"] = frame.y
    for scheme in SCHEMES:
        result[scheme] = run_oof(
            frame,
            scheme,
            features=list(ENGINE_MODEL_FEATURES),
            params=params,
            seeds=tuple(range(5)),
            extra=extra,
            n_workers=workers,
        )
    result.to_parquet(out / "harness_oof.parquet")
    print(f"wrote {out / 'harness_oof.parquet'}")


def dataset_type(dataset: str) -> str:
    """road, sidewalk, trail (paths and trails) or bike, from the dataset's config."""
    from crosswalk.datasets.schema import get_dataset_config
    from crosswalk.eval_utils import TYPE_OVERRIDES

    kind = TYPE_OVERRIDES.get(dataset)
    if kind is None:
        config = get_dataset_config(dataset)
        kind = config.type if config is not None else "unknown"
    return str(kind)


# --- metrics -------------------------------------------------------------------------------


def counts(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Confusion counts at the operating point, and the Brier score."""
    pred = p >= THRESHOLD
    y = y.astype(bool)
    return {
        "n": float(len(y)),
        "n_match": float(y.sum()),
        "tp": float((pred & y).sum()),
        "fp": float((pred & ~y).sum()),
        "fn": float((~pred & y).sum()),
        "tn": float((~pred & ~y).sum()),
        "brier_sum": float(np.nansum((p - y) ** 2)),  # over scored rows (NaN: no score)
        "n_scored": float(np.isfinite(p).sum()),
    }


def rates(c: dict[str, float]) -> dict[str, float]:
    """Precision (and wrong-match share), recall, false-positive rate, MCC, F1s, Brier."""
    tp, fp, fn, tn, n = c["tp"], c["fp"], c["fn"], c["tn"], c["n"]

    def div(a, b):
        return a / b if b else float("nan")

    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "n": n,
        "n_match": c["n_match"],
        "wrong": fp,
        "missed": fn,
        "precision": precision,
        "wrong_share": 1 - precision if np.isfinite(precision) else float("nan"),
        "fpr": div(fp, fp + tn),
        "recall": recall,
        "f1": div(2 * tp, 2 * tp + fp + fn),
        "f1_no_match": div(2 * tn, 2 * tn + fn + fp),
        "mcc": div(tp * tn - fp * fn, mcc_den),
        "brier": div(c["brier_sum"], c["n_scored"]),
    }


METRICS = ("precision", "fpr", "recall", "mcc", "f1", "f1_no_match", "brier")


def unit_table(df: pd.DataFrame, by: str, prob: str) -> pd.DataFrame:
    """One row of rates per ``by`` value."""
    out = []
    for key, g in df.groupby(by, sort=True):
        out.append({by: key, **rates(counts(g["y"].to_numpy(), g[prob].to_numpy()))})
    return pd.DataFrame(out)


def macro(table: pd.DataFrame) -> dict[str, float]:
    return {m: float(table[m].mean(skipna=True)) for m in METRICS} | {
        "units": int(len(table)),
        "units_without_predicted_match": int(table["precision"].isna().sum()),
    }


def bootstrap_macro(table: pd.DataFrame, metric: str, rng, n_boot: int = N_BOOT) -> np.ndarray:
    """Percentile bootstrap over units of the macro mean of ``metric``."""
    v = table[metric].dropna().to_numpy()
    draws = rng.integers(0, len(v), size=(n_boot, len(v)))
    return v[draws].mean(axis=1)


#: The holdout's composition by type, per region, from the dataset names in holdout.py:
#: Berlin, Tokyo and Nairobi (roads), Bogotá (roads and a bike network), Seattle
#: (sidewalks), Geneva (a pedestrian network and hiking routes) and Frisco (trails).
#: Development has no trail labels, so the matched draw takes four road-only cities and
#: three with sidewalk labels (the nearest development analogue for the off-road three).
TYPE_DRAW = (("road_only", 4), ("sidewalk", 3))


def city_kinds(rows: pd.DataFrame) -> dict[str, str]:
    kinds = {}
    for city, g in rows.groupby("city"):
        types = set(g["type"])
        if "trail" in types:
            kinds[city] = "trail"
        elif "sidewalk" in types:
            kinds[city] = "sidewalk"
        elif types <= {"road"}:
            kinds[city] = "road_only"
        else:
            kinds[city] = "other"
    return kinds


def simulate_reads(table: pd.DataFrame, kinds: dict[str, str], rng, n_sim=4000, n_inner=2000):
    """Simulated 7-city reads from the development cities' LOCO results.

    Returns, per draw, the macro of each metric and the one-sided 90% and 95% lower bounds
    (10th and 5th percentiles) of macro precision from an inner percentile bootstrap over
    the 7 drawn cities. Draws are without replacement; ``matched`` follows :data:`TYPE_DRAW`.
    """
    t = table.set_index("city")
    out = {}
    for mode in ("any", "matched"):
        macros = {m: np.empty(n_sim) for m in ("precision", "recall", "mcc")}
        lower10 = np.empty(n_sim)
        lower5 = np.empty(n_sim)
        for i in range(n_sim):
            if mode == "any":
                pick = rng.choice(t.index.to_numpy(), size=7, replace=False)
            else:
                pick = np.concatenate(
                    [
                        rng.choice([c for c in t.index if kinds.get(c) == k], size=n, replace=False)
                        for k, n in TYPE_DRAW
                    ]
                )
            sub = t.loc[pick]
            for m in macros:
                macros[m][i] = sub[m].mean(skipna=True)
            v = sub["precision"].dropna().to_numpy()
            boots = v[rng.integers(0, len(v), size=(n_inner, len(v)))].mean(axis=1)
            lower10[i] = np.percentile(boots, 10)
            lower5[i] = np.percentile(boots, 5)
        out[mode] = {"macro": macros, "lower10": lower10, "lower5": lower5}
    return out


#: The registration's bar options ("approved" on 2026-12-11; the others considered): point
#: macro precision, its one-sided 90% lower bound (None: not required), point macro recall and
#: point macro MCC.
OPTIONS = {
    "strict": {"precision": 0.90, "lower90": 0.85, "recall": 0.87, "mcc": 0.75},
    "approved": {"precision": 0.88, "lower90": 0.80, "recall": 0.85, "mcc": 0.72},
    "lenient": {"precision": 0.865, "lower90": None, "recall": 0.84, "mcc": 0.70},
}
SHIFTS = (0.0, 0.02, 0.04, 0.06, 0.08)


def pass_rates(d: dict) -> dict:
    """Share of simulated 7-city reads each option passes, with every city's precision
    lowered by each of :data:`SHIFTS` (recall and MCC as on development)."""
    out = {}
    for name, bar in OPTIONS.items():
        rows = {}
        for shift in SHIFTS:
            primary = d["macro"]["precision"] - shift >= bar["precision"]
            if bar["lower90"] is not None:
                primary &= d["lower10"] - shift >= bar["lower90"]
            guards = (d["macro"]["recall"] >= bar["recall"]) & (d["macro"]["mcc"] >= bar["mcc"])
            rows[f"{shift:.2f}"] = {
                "primary": float(primary.mean()),
                "pass": float((primary & guards).mean()),
            }
        out[name] = rows
    return out


def pct(a: np.ndarray, q) -> list[float]:
    return [float(x) for x in np.percentile(a, q)]


def cmd_summarize(out: Path, json_path: Path) -> None:
    rows = pd.read_parquet(out / "rows.parquet")
    oof = pd.read_parquet(out / "oof.parquet").merge(rows, on="row", how="left", validate="m:1")
    rng = np.random.default_rng(20261211)
    report: dict = {
        "labels": {
            "development_rows": int(len(rows)),
            "datasets": int(rows["dataset"].nunique()),
            "cities": int(rows["city"].nunique()),
            "regions": int(rows["region"].nunique()),
            "by_type": rows.groupby("type")["y"].agg(["size", "sum"]).astype(int).to_dict("index"),
        },
        "operating_point": f"calibrated probability >= {THRESHOLD}",
        "seeds": list(SEEDS),
    }
    for scheme, column in SCHEMES.items():
        s = oof[oof["scheme"] == scheme]
        per_seed = {}
        tables = {}
        for seed, g in s.groupby("seed"):
            prod = unit_table(g, column, "probability")
            raw = unit_table(g, column, "raw")
            tables[seed] = prod
            pooled = rates(counts(g["y"].to_numpy(), g["probability"].to_numpy()))
            per_seed[int(seed)] = {
                "macro": macro(prod),
                "macro_raw_at_0.5": macro(raw),
                "pooled": pooled,
                "by_type": {
                    kind: {
                        **macro(unit_table(gt, column, "probability")),
                        "pooled": rates(counts(gt["y"].to_numpy(), gt["probability"].to_numpy())),
                    }
                    for kind, gt in g.groupby("type")
                },
            }
        twin = tables[TWIN_SEED]
        across = {
            m: {
                "mean": float(np.mean([per_seed[k]["macro"][m] for k in per_seed])),
                "min": float(np.min([per_seed[k]["macro"][m] for k in per_seed])),
                "max": float(np.max([per_seed[k]["macro"][m] for k in per_seed])),
            }
            for m in METRICS
        }
        boot = {
            m: pct(bootstrap_macro(twin, m, rng), [5, 10, 50, 90, 95])
            for m in ("precision", "recall", "mcc")
        }
        entry = {
            "per_seed": per_seed,
            "macro_across_seeds": across,
            "per_unit_seed42": twin.to_dict("records"),
            "per_unit_seed_range": {
                m: s.groupby(["seed", column])
                .apply(
                    lambda g, m=m: rates(counts(g["y"].to_numpy(), g["probability"].to_numpy()))[m],
                    include_groups=False,
                )
                .groupby(column)
                .agg(["min", "max"])
                .to_dict("index")
                for m in ("precision", "recall")
            },
            "unit_bootstrap_seed42_percentiles_5_10_50_90_95": boot,
        }
        if scheme == "locity":
            kinds = city_kinds(rows)
            sim = simulate_reads(twin, kinds, rng)
            entry["city_kinds"] = kinds
            entry["seven_city_reads"] = {
                mode: {
                    **{
                        f"macro_{m}_pct_1_5_10_50": pct(v, [1, 5, 10, 50])
                        for m, v in d["macro"].items()
                    },
                    "precision_lower90_pct_1_5_10_50": pct(d["lower10"], [1, 5, 10, 50]),
                    "precision_lower95_pct_1_5_10_50": pct(d["lower5"], [1, 5, 10, 50]),
                    "pass_rates_by_precision_shift": pass_rates(d),
                }
                for mode, d in sim.items()
            }
            np.savez(
                out / "seven_city_reads.npz",
                **{
                    f"{mode}_{k}": v
                    for mode, d in sim.items()
                    for k, v in [
                        *d["macro"].items(),
                        ("lower10", d["lower10"]),
                        ("lower5", d["lower5"]),
                    ]
                },
            )
        report[scheme] = entry
    harness = out / "harness_oof.parquet"
    if harness.is_file():
        h = pd.read_parquet(harness)
        report["harness_raw_at_0.5_5seed_mean_probability"] = {
            scheme: {
                "macro": macro(unit_table(h, column, scheme)),
                "pooled": rates(counts(h["y"].to_numpy(), h[scheme].to_numpy())),
            }
            for scheme, column in SCHEMES.items()
        }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(f"wrote {json_path}")


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        raise SystemExit(__doc__)
    cmd, out = argv[0], Path(argv[1])
    if cmd == "twin":
        cmd_twin(out)
    elif cmd == "folds":
        cmd_folds(out, int(argv[2]) if len(argv) > 2 else 5)
    elif cmd == "harness":
        cmd_harness(out, int(argv[2]) if len(argv) > 2 else 5)
    elif cmd == "summarize":
        cmd_summarize(out, Path(argv[2]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
