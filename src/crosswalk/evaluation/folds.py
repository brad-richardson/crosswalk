"""Fold builders and frozen split manifests (roadmap 0.3a, 0.3b).

Grouped k-fold schemes (``seg``, ``spatial``) assign each *component* to a fold.
A component is a connected set of pairs: pairs sharing a segment, and for
``spatial`` also pairs in the same H3 res-6 cell. Without a manifest a component
goes to ``sha256(its smallest pair key) % k``. That is deterministic, so a fresh
manifest and no manifest agree.

A manifest freezes pair key -> fold. With one, a component inherits the fold of
any of its pairs already in the manifest, and a new component falls back to the
hash. When a new label links components the manifest put in *different* folds,
no assignment can keep both the frozen folds and component isolation, so
:class:`ManifestConflictError` is raised. Freeze a new manifest version then, and
don't compare numbers across versions.

Leave-one-out schemes hold out one value of a geography column from
``regions.toml`` (``dataset``, ``city``, ``country``, ``region``) and need no manifest.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .harness import EvalFrame

KFOLD_SCHEMES = ("seg", "spatial")
LEAVE_ONE_OUT = {"lodo": "dataset", "locity": "city", "locountry": "country", "loro": "region"}
SCHEMES = (*KFOLD_SCHEMES, *LEAVE_ONE_OUT)
MANIFEST_SCHEMA = 1


class ManifestConflictError(ValueError):
    """New labels merged components that the manifest assigned to different folds."""


@dataclass(frozen=True)
class Fold:
    name: str
    train_idx: np.ndarray
    test_idx: np.ndarray


def pair_keys(meta: pd.DataFrame) -> np.ndarray:
    """Stable pair identity: dataset, gers_id and target_id, tab-separated."""
    return (
        meta["dataset"].astype(str)
        + "\t"
        + meta["gers_id"].astype(str)
        + "\t"
        + meta["target_id"].astype(str)
    ).to_numpy()


def _union(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Union-find over two labelings: rows sharing a label in ``a`` or ``b`` end up together."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in zip(a, b, strict=True):
        ru, rv = find(("a", u)), find(("b", v))
        if ru != rv:
            parent[ru] = rv
    roots = [find(("a", u)) for u in a]
    codes = {r: i for i, r in enumerate(dict.fromkeys(roots))}
    return np.array([codes[r] for r in roots], dtype=np.int64)


def components(meta: pd.DataFrame, scheme: str) -> np.ndarray:
    """Component id per row for a k-fold scheme."""
    seg = meta["seg_group"].to_numpy()
    if scheme == "seg":
        return pd.factorize(seg)[0].astype(np.int64)
    if scheme == "spatial":
        return _union(seg, meta["h3_6"].to_numpy())
    raise ValueError(f"{scheme!r} is not a k-fold scheme ({KFOLD_SCHEMES})")


def _hash_fold(key: str, k: int) -> int:
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % k


def assign_kfold(
    meta: pd.DataFrame, scheme: str, k: int = 5, manifest: dict | None = None
) -> np.ndarray:
    """Fold number per row for ``seg`` / ``spatial``; see the module docstring."""
    if manifest is not None:
        if manifest.get("scheme") != scheme or int(manifest.get("k", -1)) != k:
            raise ValueError(
                f"Manifest is for scheme={manifest.get('scheme')!r} k={manifest.get('k')}, "
                f"not scheme={scheme!r} k={k}"
            )
    frozen = (manifest or {}).get("assignments", {})
    keys = pair_keys(meta)
    comp = components(meta, scheme)
    folds = np.empty(len(meta), dtype=np.int64)
    order = pd.Series(np.arange(len(meta))).groupby(comp).indices
    for rows in order.values():
        prior = {int(frozen[key]) for key in keys[rows] if key in frozen}
        if len(prior) > 1:
            sample = [key.replace("\t", "/") for key in keys[rows][:3]]
            raise ManifestConflictError(
                f"A component of {len(rows)} pairs (e.g. {sample}) spans manifest folds "
                f"{sorted(prior)}: new labels linked components frozen in different folds. "
                f"Freeze a new manifest version (crosswalk eval --scheme {scheme} "
                "--freeze-manifest) and don't compare numbers across versions."
            )
        folds[rows] = prior.pop() if prior else _hash_fold(min(keys[rows]), k)
    return folds


def without_datasets(manifest: dict | None, datasets: Collection[str]) -> dict | None:
    """``manifest`` with the assignments of ``datasets`` dropped (same version)."""
    if manifest is None or not datasets:
        return manifest
    drop = set(datasets)
    kept = {
        key: fold
        for key, fold in manifest.get("assignments", {}).items()
        if key.split("\t", 1)[0] not in drop
    }
    return {**manifest, "assignments": kept, "n_pairs": len(kept)}


def build_manifest(
    frame: EvalFrame,
    scheme: str,
    k: int = 5,
    previous: dict | None = None,
    *,
    carry_datasets: Collection[str] = (),
) -> dict:
    """Freeze the current pair -> fold assignment as a manifest dict (JSON-serialisable).

    With ``previous``, existing pairs keep their frozen folds and new pairs
    inherit their component's fold (or hash to one), so adding labels keeps the
    version. The version bumps when an existing pair changes fold or disappears,
    or when new labels link components frozen in different folds; then every
    fold is re-hashed from scratch.

    ``carry_datasets`` are datasets left out of ``frame`` on purpose (the feature-study
    holdout): their frozen assignments in ``previous`` are copied unchanged and don't
    count as removed pairs.
    """
    carried: dict[str, int] = {}
    if previous is not None and carry_datasets:
        old = previous.get("assignments", {})
        rest = without_datasets(previous, carry_datasets) or {}
        carried = {key: fold for key, fold in old.items() if key not in rest["assignments"]}
        previous = rest
    today = datetime.now(UTC).date().isoformat()
    try:
        folds = assign_kfold(frame.meta, scheme, k, manifest=previous)
        conflict = False
    except ManifestConflictError:
        folds = assign_kfold(frame.meta, scheme, k, manifest=None)
        conflict = True
    assignments = dict(zip(pair_keys(frame.meta).tolist(), folds.tolist(), strict=True))
    version, created = 1, today
    if previous is not None:
        old = previous.get("assignments", {})
        version = int(previous.get("version", 0))
        moved = any(old.get(key, fold) != fold for key, fold in assignments.items())
        removed = not set(old) <= set(assignments)
        if conflict or moved or removed:
            version += 1
        elif old == assignments:
            created = previous.get("created", today)
    assignments.update(carried)
    return {
        "schema": MANIFEST_SCHEMA,
        "scheme": scheme,
        "k": k,
        "version": version,
        "created": created,
        "n_pairs": len(assignments),
        "assignments": dict(sorted(assignments.items())),
    }


def manifest_coverage(meta: pd.DataFrame, manifest: dict | None) -> dict[str, float] | None:
    """Share of current pairs found in the manifest, and of manifest pairs still labelled."""
    if manifest is None:
        return None
    keys = set(pair_keys(meta).tolist())
    frozen = set(manifest.get("assignments", {}))
    return {
        "pairs_in_manifest": len(keys & frozen) / len(keys) if keys else float("nan"),
        "manifest_pairs_present": len(keys & frozen) / len(frozen) if frozen else float("nan"),
    }


def make_folds(
    frame: EvalFrame, scheme: str, k: int = 5, manifest: dict | None = None
) -> list[Fold]:
    """Folds for ``scheme`` (see :data:`SCHEMES`)."""
    meta = frame.meta
    idx = np.arange(len(meta))
    if scheme in KFOLD_SCHEMES:
        folds = assign_kfold(meta, scheme, k, manifest)
        return [
            Fold(f"fold{f}", idx[folds != f], idx[folds == f])
            for f in range(k)
            if (folds == f).any()
        ]
    if scheme in LEAVE_ONE_OUT:
        values = meta[LEAVE_ONE_OUT[scheme]].to_numpy()
        return [Fold(str(v), idx[values != v], idx[values == v]) for v in sorted(set(values))]
    raise ValueError(f"Unknown scheme {scheme!r}; choose from {SCHEMES}")


def cluster_labels(frame: EvalFrame, scheme: str) -> np.ndarray:
    """Bootstrap clusters matching the scheme's grouping unit."""
    if scheme in KFOLD_SCHEMES:
        return components(frame.meta, scheme)
    return frame.meta[LEAVE_ONE_OUT[scheme]].to_numpy()
