"""Label the drift-style pairs built in this study's areas, as select_examples.py does.

Reads <DRIFT_OUT>/<area>_pairs.parquet (from drift_build_pairs.py) and keeps:
  no_match  a way with a new id whose candidate segment's own source way still runs beside it
            (truth < 0 and still >= 0.9), and
  lineage   splits/merges and geometry edits with a node-lineage verdict (truth >= 0).
Vehicle-road ways only, as the committed examples. Unlike select_examples.py every labelled
pair is kept (no per-area quota, several pairs per way). Engine features are recomputed and
physical deltas added. Usage: drift_pairs.py <drift out dir> <out parquet>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import HERE, osm_flags_lr, osm_level_lr
from crosswalk_engine.contract import FEATURE_NAMES
from featurize import featurize

PATHS = {"footway", "path", "steps", "cycleway", "pedestrian", "bridleway", "track"}
NEW_ID = ["along_old", "across_old", "new_road"]


def main():
    src, out = Path(sys.argv[1]), sys.argv[2]
    areas = pd.read_csv(HERE / "areas.csv").set_index("area")
    P = pd.concat(
        [pd.read_parquet(f) for f in sorted(src.glob("*_pairs.parquet"))], ignore_index=True
    )
    P = P.rename(columns={"region": "area"})
    nonmatch = P.type.isin(NEW_ID) & (P.truth < 0) & (P.still >= 0.9)
    lineage = P.type.isin(["split_merge", "geometry_edit"]) & (P.truth >= 0)
    P["kind"] = np.where(nonmatch, "new_id_nonmatch", np.where(lineage, P.type, ""))
    P["y"] = np.where(~nonmatch & (P.truth == 1), 1, 0)
    print("built", len(P), "labelled", int((P.kind != "").sum()))
    P = P[~P.target_class.isin(PATHS) & (P.kind != "") & ~P.rejected].reset_index(drop=True)
    P["epsg"] = P.area.map(
        lambda a: (32600 if areas.lat[a] >= 0 else 32700) + int((areas.lon[a] + 180) // 6) + 1
    )
    P["target_name"] = P.osm_name
    P["ref_flags_lr"] = [
        json.dumps([{**r, "value": sorted(r["value"])} for r in json.loads(v)])
        for v in P.ref_road_flags_lr
    ]
    P["tgt_flags_lr"] = [
        json.dumps(osm_flags_lr(b, t)) for b, t in zip(P.osm_bridge, P.osm_tunnel, strict=True)
    ]
    P["tgt_level_lr"] = [json.dumps(osm_level_lr(x)) for x in P.osm_layer]
    stored = P[list(FEATURE_NAMES)].astype(float).to_numpy()
    F = featurize(P, n_jobs=4)
    same = np.isclose(
        F[list(FEATURE_NAMES)].to_numpy(), stored, rtol=1e-6, atol=1e-6, equal_nan=True
    )
    print("engine vs pipeline features, rows identical:", same.all(axis=1).mean().round(4))
    P = pd.concat([P.drop(columns=[c for c in P.columns if c in F.columns]), F], axis=1)
    P["source"] = "drift_new"
    P["region"] = P.area.map(areas.region)
    P["country"] = P.area.str[:2]
    P["label"] = np.where(P.y == 1, "match", "no_match")
    P.to_parquet(out)
    print(pd.crosstab([P.area], [P.kind, P.y]).to_string())


if __name__ == "__main__":
    main()
