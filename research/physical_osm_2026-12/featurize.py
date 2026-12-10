"""Engine features (34) and physical deltas for OSM-way x Overture-segment pairs in metres."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import shapely
from common import OSM_DOMAINS, PHYS_ALL, physical_features
from crosswalk_engine.contract import FEATURE_NAMES
from crosswalk_engine.features import Roads, compute_features
from joblib import Parallel, delayed


def _loads(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return json.loads(v) if isinstance(v, str) else v


def _chunk(df: pd.DataFrame) -> pd.DataFrame:
    ref = shapely.from_wkb(df.ref_wkb.to_numpy())
    tgt = shapely.from_wkb(df.target_wkb.to_numpy())
    res = compute_features(
        Roads(ref, [_loads(n) for n in df.ref_names], list(df.ref_class), list(df.ref_subclass)),
        Roads(
            tgt,
            [None if pd.isna(n) else n for n in df.target_name],
            list(df.target_class),
            list(df.target_subclass),
        ),
    )
    out = pd.DataFrame(res.matrix, columns=list(FEATURE_NAMES), index=df.index)
    al = np.full((len(df), 4), np.nan)
    for i, a in enumerate(res.alignments):
        if a is not None:
            al[i] = (
                a.overture_start_frac,
                a.overture_end_frac,
                a.dataset_start_frac,
                a.dataset_end_frac,
            )
    out[["ref_s", "ref_e", "tgt_s", "tgt_e"]] = al
    phys = [
        physical_features(_loads(rf), _loads(rl), _loads(tf), _loads(tl), *al[i], OSM_DOMAINS)
        for i, (rf, rl, tf, tl) in enumerate(
            zip(df.ref_flags_lr, df.ref_level_lr, df.tgt_flags_lr, df.tgt_level_lr, strict=True)
        )
    ]
    out[list(PHYS_ALL)] = pd.DataFrame(phys, index=df.index)[list(PHYS_ALL)]
    return out


def featurize(df: pd.DataFrame, n_jobs: int = 4, chunk: int = 2000) -> pd.DataFrame:
    """Return the 34 engine features, the alignment fractions and the physical primitives.

    ``df`` needs ref_wkb/target_wkb (UTM metres), ref_names (JSON or struct), ref_class,
    ref_subclass, target_name, target_class, target_subclass and the four physical rule
    lists (ref_flags_lr, ref_level_lr, tgt_flags_lr, tgt_level_lr; JSON or lists).
    """
    parts = [df.iloc[i : i + chunk] for i in range(0, len(df), chunk)]
    outs = Parallel(n_jobs=n_jobs)(delayed(_chunk)(p) for p in parts)
    return pd.concat(outs).loc[df.index]
