"""Pair-level metrics and cluster-bootstrap confidence intervals (roadmap 0.3c)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)

from ..matching.calibration import expected_calibration_error

_EPS = 1e-6


def pair_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Metrics for one set of pairs.

    ``trivial_f1`` is the match-class F1 of predicting "match" for every pair
    (2r / (1 + r) at match rate r): the floor a model must clear on that slice.
    Rank metrics (AUC, PR-AUC) and MCC are NaN when only one class is present, and
    each class's F1 is NaN when that class is absent, so macro means skip the slice
    for every such metric alike (the summary reports how many groups each covers).
    ``logloss`` and ``ece`` are on the probabilities given (raw scores include the
    ``scale_pos_weight`` bias), and per-slice ECE on small slices is biased upward.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    n = len(y)
    rate = float(y.mean()) if n else float("nan")
    n_pos = int(y.sum())
    both = n > 0 and 0 < n_pos < n
    out = {
        "n": float(n),
        "match_rate": rate,
        "f1": f1_score(y, pred, zero_division=0) if n_pos else float("nan"),
        "f1_no_match": f1_score(1 - y, 1 - pred, zero_division=0) if n - n_pos else float("nan"),
        "mcc": matthews_corrcoef(y, pred) if both else float("nan"),
        "accuracy": float((pred == y).mean()) if n else float("nan"),
        "auc": roc_auc_score(y, p) if both else float("nan"),
        "pr_auc": average_precision_score(y, p) if both else float("nan"),
        "logloss": log_loss(y, np.clip(p, _EPS, 1 - _EPS), labels=[0, 1]) if n else float("nan"),
        "brier": brier_score_loss(y, p) if n else float("nan"),
        "ece": expected_calibration_error(p, y) if n else float("nan"),
        "trivial_f1": 2 * rate / (1 + rate) if n else float("nan"),
    }
    return {k: float(v) for k, v in out.items()}


def grouped_metrics(
    meta: pd.DataFrame, y: np.ndarray, p: np.ndarray, by: str, threshold: float = 0.5
) -> pd.DataFrame:
    """One row of :func:`pair_metrics` per value of ``meta[by]``."""
    rows = []
    for value, idx in meta.groupby(by, sort=True).indices.items():
        rows.append({by: value, **pair_metrics(y[idx], p[idx], threshold)})
    return pd.DataFrame(rows)


def _metric_fn(metric: str, threshold: float) -> Callable[[np.ndarray, np.ndarray], float]:
    def fn(y: np.ndarray, p: np.ndarray) -> float:
        return pair_metrics(y, p, threshold)[metric]

    return fn


def cluster_bootstrap_ci(
    y: np.ndarray,
    p: np.ndarray,
    clusters: np.ndarray,
    metric: str = "f1",
    *,
    n_boot: int = 1000,
    seed: int = 0,
    threshold: float = 0.5,
    alpha: float = 0.1,
) -> tuple[float, float, float]:
    """Point estimate and (1 - alpha) CI of a pooled metric, resampling whole clusters."""
    fn = _metric_fn(metric, threshold)
    point = fn(y, p)
    stats = _bootstrap(lambda idx: fn(y[idx], p[idx]), clusters, n_boot, seed)
    lo, hi = np.nanquantile(stats, [alpha / 2, 1 - alpha / 2]) if len(stats) else (np.nan,) * 2
    return point, float(lo), float(hi)


def paired_cluster_bootstrap(
    y: np.ndarray,
    p_base: np.ndarray,
    p_new: np.ndarray,
    clusters: np.ndarray,
    metric: str = "f1",
    *,
    n_boot: int = 1000,
    seed: int = 0,
    threshold: float = 0.5,
    alpha: float = 0.1,
) -> tuple[float, float, float]:
    """Delta (new - base) of a pooled metric with a paired cluster-bootstrap CI."""
    fn = _metric_fn(metric, threshold)
    delta = fn(y, p_new) - fn(y, p_base)
    stats = _bootstrap(
        lambda idx: fn(y[idx], p_new[idx]) - fn(y[idx], p_base[idx]), clusters, n_boot, seed
    )
    lo, hi = np.nanquantile(stats, [alpha / 2, 1 - alpha / 2]) if len(stats) else (np.nan,) * 2
    return float(delta), float(lo), float(hi)


def _bootstrap(stat: Callable[[np.ndarray], float], clusters, n_boot: int, seed: int) -> np.ndarray:
    codes, uniq = pd.factorize(np.asarray(clusters))
    members = [np.flatnonzero(codes == c) for c in range(len(uniq))]
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        out[b] = stat(np.concatenate([members[i] for i in pick]))
    return out


def summarize(
    meta: pd.DataFrame,
    y: np.ndarray,
    p: np.ndarray,
    *,
    threshold: float = 0.5,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Pooled metrics with bootstrap CIs, plus macro means by dataset and region.

    CIs resample whole regions (few, unequal clusters: coarse, conservative) and
    whole datasets (more clusters, but same-city datasets aren't independent).
    """
    pooled = pair_metrics(y, p, threshold)

    def cis(clusters: np.ndarray) -> dict[str, list[float]]:
        return {
            m: list(
                cluster_bootstrap_ci(
                    y, p, clusters, m, n_boot=n_boot, seed=seed, threshold=threshold
                )[1:]
            )
            for m in ("f1", "mcc", "auc", "logloss")
        }

    by_dataset = grouped_metrics(meta, y, p, "dataset", threshold)
    by_region = grouped_metrics(meta, y, p, "region", threshold)
    by_type = grouped_metrics(meta, y, p, "type_group", threshold)
    cols = ["f1", "f1_no_match", "mcc", "auc", "pr_auc", "logloss", "brier", "ece"]
    return {
        "pooled": pooled,
        "pooled_ci90_region_bootstrap": cis(meta["region"].to_numpy()),
        "pooled_ci90_dataset_bootstrap": cis(meta["dataset"].to_numpy()),
        "n_regions": int(meta["region"].nunique()),
        "n_datasets": int(meta["dataset"].nunique()),
        "macro_by_dataset": by_dataset[cols].mean(numeric_only=True).to_dict(),
        "macro_by_region": by_region[cols].mean(numeric_only=True).to_dict(),
        "macro_groups_by_dataset": by_dataset[cols].notna().sum().astype(int).to_dict(),
        "macro_groups_by_region": by_region[cols].notna().sum().astype(int).to_dict(),
        "by_dataset": by_dataset,
        "by_region": by_region,
        "by_type_group": by_type,
    }
