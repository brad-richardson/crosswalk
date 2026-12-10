"""Write every evaluated pair as one table for the production-model scorer (arm P).

The scorer itself (the production model, Feb 2026, 28 features, called through its own
feature code) is not part of this repository. Its input: pair_id, way_wkb and seg_wkb (WKB,
longitude/latitude), way_name, seg_name, way_class, seg_class, way_subclass, seg_subclass.
pair_id is "<set>:<row>" for the study's pair tables.
Usage: prod_inputs.py <data dir> <out parquet>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

SETS = {
    "drift_examples": "pairs_drift_examples.parquet",
    "drift_new": "pairs_drift_new.parquet",
    "source_linked": "pairs_source.parquet",
    "ref_chain": "pairs_chain.parquet",
}


def primary(names):
    if names is None or (isinstance(names, float) and np.isnan(names)):
        return None
    d = json.loads(names) if isinstance(names, str) else names
    return d.get("primary") if isinstance(d, dict) else str(d)


def to_lonlat(wkb, epsg):
    g = shapely.from_wkb(wkb)
    out = np.empty(len(g), object)
    for e in np.unique(epsg):
        m = epsg == e
        t = Transformer.from_crs(int(e), 4326, always_xy=True)
        out[m] = shapely.transform(
            g[m], lambda a, t=t: np.column_stack(t.transform(a[:, 0], a[:, 1]))
        )
    return shapely.to_wkb(out)


def main():
    d, out = Path(sys.argv[1]), sys.argv[2]
    parts = []
    for name, f in SETS.items():
        if not (d / f).exists():
            continue
        P = pd.read_parquet(d / f)
        if "why" in P:  # source-linked and ref chains: drop ambiguous pairs
            P = P[P.truth >= 0]
        parts.append(
            pd.DataFrame(
                {
                    "pair_id": [f"{name}:{i}" for i in P.index],
                    "way_wkb": to_lonlat(P.target_wkb.to_numpy(), P.epsg.to_numpy()),
                    "seg_wkb": to_lonlat(P.ref_wkb.to_numpy(), P.epsg.to_numpy()),
                    "way_name": P.target_name.to_numpy(),
                    "seg_name": [primary(n) for n in P.ref_names],
                    "way_class": P.target_class.to_numpy(),
                    "seg_class": P.ref_class.to_numpy(),
                    "way_subclass": P.target_subclass.to_numpy(),
                    "seg_subclass": P.ref_subclass.to_numpy(),
                }
            )
        )
    C = pd.read_parquet(d / "canary_pairs.parquet")
    parts.append(
        pd.DataFrame(
            {
                "pair_id": [f"canary:{i}" for i in C.index],
                "way_wkb": C.geometry.to_numpy(),
                "seg_wkb": C.base_geometry.to_numpy(),
                "way_name": C.names.to_numpy(),
                "seg_name": [primary(n) for n in C.base_names],
                "way_class": C["class"].to_numpy(),
                "seg_class": C.base_class.to_numpy(),
                "way_subclass": C.subclass.to_numpy(),
                "seg_subclass": C.base_subclass.to_numpy(),
            }
        )
    )
    city = pd.read_parquet(d / "city.parquet")
    lab = []
    for ds in city.dataset.unique():
        x = pd.read_parquet(f"labels/data/dataset={ds}/data.parquet")
        x["dataset"] = ds
        lab.append(x.drop_duplicates(["gers_id", "target_id"], keep="last"))
    lab = pd.concat(lab)
    lab["gers_id"], lab["target_id"] = lab.gers_id.astype(str), lab.target_id.astype(str)
    m = city.reset_index()[["index", "dataset", "gers_id", "target_id"]].merge(
        lab, on=["dataset", "gers_id", "target_id"], how="inner"
    )
    parts.append(
        pd.DataFrame(
            {
                "pair_id": [f"city:{i}" for i in m["index"]],
                "way_wkb": m.target_geometry.to_numpy(),
                "seg_wkb": m.ref_geometry.to_numpy(),
                "way_name": [primary(n) for n in m.target_names],
                "seg_name": [primary(n) for n in m.ref_names],
                "way_class": m.target_class.to_numpy(),
                "seg_class": m.ref_class.to_numpy(),
                "way_subclass": m.target_subclass.to_numpy(),
                "seg_subclass": m.ref_subclass.to_numpy(),
            }
        )
    )
    T = pd.concat(parts, ignore_index=True)
    for c in ("way_subclass", "seg_subclass", "way_class", "seg_class", "way_name", "seg_name"):
        T[c] = T[c].map(
            lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
        )
    T.to_parquet(out)
    print(T.pair_id.str.split(":").str[0].value_counts().to_dict())


if __name__ == "__main__":
    main()
