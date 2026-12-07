"""Feature-study harness (docs/FEATURE_STUDY.md, revision 2).

Reads human labels joined to S1 snapshot features, checks every partition's
snapshot marker, keeps the frozen holdout out of stages 0-3, and runs
geography-grouped CV with nested calibration. Comparisons are
reduced - full, macro over development regions, with a region bootstrap.

Usage: set CROSSWALK_REPO (default: the current directory) and import.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("LOGURU_LEVEL", "WARNING")
from loguru import logger  # noqa: E402

logger.remove()
logger.add(lambda m: None, level="ERROR")

from crosswalk.config import FEATURE_CATEGORIES, FEATURE_COLUMNS, FEATURE_VERSION  # noqa: E402
from crosswalk.labeling.label_store import LabelStore  # noqa: E402
from crosswalk.matching.calibration import fit_isotonic_oof  # noqa: E402
from crosswalk.matching.ml import DEFAULT_XGB_PARAMS, MLMatcher, create_segment_groups  # noqa: E402

REPO = Path(os.environ.get("CROSSWALK_REPO", ".")).resolve()
LABELS = REPO / "labels"
STUDY = REPO / "research" / "feature_study_2026-12"
SNAPSHOT_ID = "S1"
N_JOBS = int(os.environ.get("STUDY_N_JOBS", "8"))
SEEDS = (0, 1, 2, 3, 4)
SIDECAR = Path(os.environ.get("STUDY_SIDECAR", "sidecar/revived.parquet"))
REVIVED_P = [
    "length_ratio", "centroid_distance_m", "overlap_ratio", "oneway_match",
    "speed_limit_similarity", "same_traffic_tier", "tier_incompatible",
    "projection_distance_m", "cardinal_direction_mismatch",
]  # fmt: skip
REVIVED_N = ["alignment_at_intersection"]  # junction_angle_similarity: definition lost
REVIVED = REVIVED_P + REVIVED_N

CATEGORIES = {
    k.lower().replace(" ", "_").replace("/", "_"): list(v) for k, v in FEATURE_CATEGORIES.items()
}

# Development regions: a city, or a natural area. Datasets that share one are
# held out together (Boston streets/sidewalks/bike, Singapore, Fort Collins).
REGION_OVERRIDES = {
    "us_montana_helena": "us_helena",
    "us_montana_missoula": "us_missoula",
    "us_usfs_flathead": "us_usfs_flathead",
    "us_usfs_lolo": "us_usfs_lolo",
    "us_fort_collins_sidewalks": "us_fort_collins",
    "us_fort_collins_streets": "us_fort_collins",
    "us_utah_slc_roads": "us_salt_lake_city",
}


def holdout() -> dict:
    return json.loads((STUDY / "holdout.json").read_text())


DEV_DATASETS = {
    "au_melbourne_roads",
    "au_sydney_roads",
    "br_sao_paulo_roads",
    "ca_toronto_roads",
    "fi_helsinki_roads",
    "gb_london_roads",
    "hk_hongkong_roads",
    "in_mumbai_streets",
    "ke_kisumu_roads",
    "nl_amsterdam_roads",
    "sg_singapore_footpaths",
    "sg_singapore_roads",
    "tn_tunis_ml_roads",
    "us_austin_sidewalks",
    "us_boston_bike_network",
    "us_boston_sidewalks",
    "us_boston_streets",
    "us_fort_collins_sidewalks",
    "us_fort_collins_streets",
    "us_montana_helena",
    "us_philadelphia_sidewalks",
    "us_usfs_flathead",
    "us_usfs_lolo",
    "us_utah_slc_roads",
}


def region_of(ds: str, ho: dict) -> str:
    for region, members in ho["regions"].items():
        if ds in members:
            return f"holdout:{region}"
    return REGION_OVERRIDES.get(ds, "_".join(ds.split("_")[:2]))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_freeze(ho: dict) -> None:
    """The frozen holdout keys; every frozen row must still exist with its frozen label."""
    path = STUDY / ho["label_keys"]["file"]
    if _sha256(path) != ho["label_keys"]["sha256"]:
        raise RuntimeError("holdout_keys.csv differs from the freeze")
    frozen = pd.read_csv(path, dtype=str)
    for ds, sub in frozen.groupby("dataset"):
        cur = pd.read_csv(LABELS / "human" / f"dataset={ds}" / "data.csv", dtype=str)
        j = sub.merge(cur, on=["gers_id", "target_id"], how="left", suffixes=("", "_now"))
        if (j["label"] != j["label_now"]).any():
            raise RuntimeError(f"{ds}: a frozen holdout label is missing or changed")


def check_markers(datasets: set[str]) -> dict:
    """Every labelled dataset's feature partition must be the S1 snapshot at FEATURE_VERSION."""
    out = {}
    for ds in sorted(datasets):
        mp = LABELS / "features" / f"dataset={ds}" / "snapshot.json"
        if not mp.exists():
            raise RuntimeError(f"{ds}: no snapshot marker (live partition)")
        m = json.loads(mp.read_text())
        if m.get("snapshot_id") != SNAPSHOT_ID or m.get("feature_version") != FEATURE_VERSION:
            raise RuntimeError(f"{ds}: marker {m.get('snapshot_id')}/{m.get('feature_version')}")
        out[ds] = {k: m.get(k) for k in ("n_rows", "n_skipped", "n_parked", "migration_sha256")}
    return out


def load(sidecar: bool = False) -> dict:
    """Development labels joined to S1 features.

    The holdout can't be loaded here: the stage-4 read gets its own script, with a registration.
    A dataset outside DEV_DATASETS and the holdout is an error, because a new dataset in a
    holdout city would otherwise enter development.
    sidecar=True adds the 10 revived features from STUDY_SIDECAR, which isn't in the repo.
    """
    ho = holdout()
    hold = {d for members in ho["regions"].values() for d in members}
    check_freeze(ho)

    df = LabelStore.load_all(LABELS, skip_errors=False, exclude_datasets=hold)
    df = df[df["label"].isin({"match", "no_match"})].copy()
    df["dataset"] = df["dataset"].astype(str)
    unknown = set(df["dataset"]) - DEV_DATASETS
    if unknown:
        raise RuntimeError(f"not a development dataset, check for holdout overlap: {unknown}")
    markers = check_markers(set(df["dataset"]))
    fv = set(df["feature_version"].astype(str))
    if fv != {FEATURE_VERSION}:
        raise RuntimeError(f"feature_version mix: {fv}")
    df = df.reset_index(drop=True)

    m = MLMatcher()
    m.feature_names = list(FEATURE_COLUMNS)
    X, y = m._extract_features_and_labels(df, binary=True)
    X = m._cap_infinities(X)
    names = list(FEATURE_COLUMNS)
    if sidecar:
        sc = pd.read_parquet(SIDECAR)
        if sc["error"].notna().any():
            raise RuntimeError("side-car rows with errors")
        keys = df[["dataset", "gers_id", "target_id"]].astype(str)
        j = keys.merge(sc[["dataset", "gers_id", "target_id", *REVIVED]], how="left",
                       on=["dataset", "gers_id", "target_id"], validate="one_to_one")  # fmt: skip
        if j[REVIVED].isna().all(axis=1).any():
            raise RuntimeError("labels missing from the side-car")
        X = np.hstack([X, j[REVIVED].to_numpy(dtype=float)])
        names += REVIVED
    meta = df[["gers_id", "target_id", "dataset", "label"]].copy()
    meta["region"] = [region_of(d, ho) for d in meta["dataset"]]
    meta["seg_group"] = create_segment_groups(df).to_numpy()
    return {
        "df": meta,
        "X": X.astype(np.float32),
        "y": np.asarray(y, dtype=int),
        "feature_names": names,
        "markers": markers,
    }


# ---------------------------------------------------------------- folds / fit
def folds(data: dict, scheme: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    col = {"loro": "region", "lodo": "dataset"}[scheme]
    vals = data["df"][col].to_numpy()
    idx = np.arange(len(vals))
    return [(str(v), idx[vals != v], idx[vals == v]) for v in sorted(pd.unique(vals))]


def _params(seed: int, spw: float) -> dict:
    p = dict(DEFAULT_XGB_PARAMS)
    for k in ("scale_pos_weight", "random_state", "n_jobs", "objective", "eval_metric"):
        p.pop(k, None)
    p.update(objective="binary:logistic", eval_metric="logloss", random_state=seed, n_jobs=1,
             scale_pos_weight=spw)  # fmt: skip
    return p


def fit_predict(X, y, tr, te, cols_idx, seed, inner_groups) -> np.ndarray:
    """One XGB on tr, isotonic-calibrated on inner segment-grouped OOF (as MLMatcher.train)."""
    import xgboost as xgb
    from sklearn.model_selection import GroupKFold

    Xtr, ytr = X[np.ix_(tr, cols_idx)], y[tr]
    n_pos = int(ytr.sum())
    p = _params(seed, (len(ytr) - n_pos) / n_pos if n_pos else 1.0)
    model = xgb.XGBClassifier(**p).fit(Xtr, ytr)
    raw = model.predict_proba(X[np.ix_(te, cols_idx)])[:, 1]
    oof = np.full(len(tr), np.nan)
    for itr, ite in GroupKFold(n_splits=5).split(Xtr, ytr, inner_groups[tr]):
        oof[ite] = xgb.XGBClassifier(**p).fit(Xtr[itr], ytr[itr]).predict_proba(Xtr[ite])[:, 1]
    cal = fit_isotonic_oof(oof, ytr)
    return cal.transform(raw) if cal is not None else raw


def run(data: dict, cols: list[str], scheme: str = "loro", seeds=SEEDS) -> np.ndarray:
    """OOF calibrated probabilities, shape (n_seeds, n_rows)."""
    from joblib import Parallel, delayed

    fn = data["feature_names"]
    cols_idx = np.array([fn.index(c) for c in cols])
    fl = folds(data, scheme)
    inner = data["df"]["seg_group"].to_numpy()
    jobs = [(s, te, tr) for s in seeds for _, tr, te in fl]
    res = Parallel(n_jobs=N_JOBS)(
        delayed(fit_predict)(data["X"], data["y"], tr, te, cols_idx, s, inner) for s, te, tr in jobs
    )
    out = np.full((len(seeds), len(data["y"])), np.nan)
    for (s, te, _), p in zip(jobs, res, strict=True):
        out[seeds.index(s), te] = p
    return out


# ---------------------------------------------------------------- metrics
def per_region(data: dict, P: np.ndarray, by: str = "region") -> pd.DataFrame:
    """AUC and logloss per unit, each averaged over seeds."""
    from sklearn.metrics import log_loss, roc_auc_score

    y = data["y"]
    rows = []
    for g, sub in data["df"].groupby(by, sort=True):
        ix = sub.index.to_numpy()
        yy = y[ix]
        aucs, lls = [], []
        for p in P:
            pp = np.clip(p[ix], 1e-6, 1 - 1e-6)
            lls.append(log_loss(yy, pp, labels=[0, 1]))
            aucs.append(roc_auc_score(yy, pp) if len(np.unique(yy)) == 2 else np.nan)
        rows.append({by: g, "n": len(ix), "n_pos": int(yy.sum()),
                     "auc": float(np.mean(aucs)), "logloss": float(np.mean(lls))})  # fmt: skip
    return pd.DataFrame(rows).set_index(by)


def compare(data: dict, P_full: np.ndarray, P_red: np.ndarray, n_boot: int = 2000,
            seed: int = 0, by: str = "region") -> dict:  # fmt: skip
    """Δ = reduced - full, macro over units, percentile bootstrap over units."""
    a, b = per_region(data, P_full, by), per_region(data, P_red, by)
    d = (b[["auc", "logloss"]] - a[["auc", "logloss"]]).join(a[["n"]])
    rng = np.random.default_rng(seed)
    out = {"n_units": len(d)}
    for metric in ("auc", "logloss"):
        v = d[metric].dropna().to_numpy()
        boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[f"d_{metric}"] = float(v.mean())
        out[f"d_{metric}_lo"], out[f"d_{metric}_hi"] = float(lo), float(hi)
        out[f"n_units_{metric}"] = len(v)
    return out | {"per_unit": d.reset_index().to_dict("records")}


def pooled(data: dict, P: np.ndarray) -> dict:
    from sklearn.metrics import log_loss, roc_auc_score

    y = data["y"]
    return {
        "auc": float(np.mean([roc_auc_score(y, p) for p in P])),
        "logloss": float(np.mean([log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)) for p in P])),
    }
