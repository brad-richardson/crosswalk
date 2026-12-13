"""Score city lines against the virtual pieces (E6, design section 3).

No retrain and no new feature: candidates are ``engine_stitch.find_pairs`` within 50 m, the
features #574's ``_features`` (score_pairs' own work), and each seed's probability #574's
leave-one-region-out model for the city's region, calibrated. Cached under ``out/vscore/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
RADIUS_M = 50.0
CHUNK = 5_000


def city_scores(dataset: str, tag: str = "v4") -> pd.DataFrame:
    path = OUT / "vscore" / f"{dataset}_{tag}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    import geopandas as gpd
    import virtual
    from common import SEEDS, load_networks, reeval
    from crosswalk_engine.contract import MODEL_FEATURE_NAMES

    from crosswalk.evaluation.engine_stitch import find_pairs

    pr = reeval()
    roads, _ = load_networks(dataset)
    V = virtual.city_virtual(dataset, tag)["pieces"]
    vseg = gpd.GeoDataFrame(
        {
            "id": V["vid"].to_numpy(),
            "names": V["names"].to_numpy(),
            "class": V["class"].to_numpy(),
            "subclass": np.full(len(V), None, dtype=object),
        },
        geometry=gpd.GeoSeries(V["geometry"].to_numpy(), crs=4326),
    )
    pairs = find_pairs(roads, vseg, RADIUS_M).reset_index(drop=True)
    parts = [pr._features(pairs.iloc[i : i + CHUNK]) for i in range(0, len(pairs), CHUNK)]
    out = pairs[["id", "base_id", "geometry", "base_geometry"]].copy()
    if parts:
        spans = np.concatenate([p[0] for p in parts])
        out["is_reversed"] = np.concatenate([p[1] for p in parts])
        out["physical_conflict"] = np.concatenate([p[2] for p in parts])
        matrix = np.concatenate([p[3] for p in parts])
    else:
        spans = np.zeros((0, 4))
        out["is_reversed"] = []
        out["physical_conflict"] = []
        matrix = np.zeros((0, len(MODEL_FEATURE_NAMES)))
    for i, name in enumerate(("start", "end", "base_start", "base_end")):
        out[name] = spans[:, i]
    region = pr.region_of(dataset)
    for seed in SEEDS:
        model = pr.load_model(region, seed)
        out[f"p_{seed}"] = model.calibrate(model.predict_raw_scores(matrix)) if len(out) else []
    for i, name in enumerate(MODEL_FEATURE_NAMES):
        out[f"f:{name}"] = matrix[:, i]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    return out
