"""Check each area against the exclusion rules before any data is read.

Hard rules: no area within 50 km of a feature-study holdout city, none within 10 km of a
critical case. Soft: distance to the nearest labelled dataset's bounding box.
Usage: check_areas.py <critical cases dir>
"""

import glob
import json
import sys
from pathlib import Path

import pandas as pd
import shapely
from pyproj import Geod

from crosswalk.datasets.schema import get_dataset_config

HOLDOUT_CITIES = {  # the seven regions of crosswalk.evaluation.holdout
    "berlin": (13.40, 52.52),
    "tokyo": (139.69, 35.69),
    "bogota": (-74.07, 4.71),
    "seattle": (-122.33, 47.61),
    "geneva": (6.14, 46.20),
    "frisco": (-96.82, 33.15),
    "nairobi": (36.82, -1.29),
}
G = Geod(ellps="WGS84")
HERE = Path(__file__).parent


def box(r):
    return shapely.box(
        r.lon - r.half_deg, r.lat - r.half_deg, r.lon + r.half_deg, r.lat + r.half_deg
    )


def km(geom, lon, lat):
    """Geodesic km from a point to the nearest point of a lon/lat geometry."""
    p = shapely.Point(lon, lat)
    if geom.contains(p):
        return 0.0
    q = shapely.ops.nearest_points(geom, p)[0]
    return G.inv(lon, lat, q.x, q.y)[2] / 1000


def main():
    import shapely.ops  # noqa: F401

    areas = pd.read_csv(HERE / "areas.csv")
    cases = [
        c
        for f in sorted(glob.glob(f"{sys.argv[1]}/*.json"))
        for c in json.loads(Path(f).read_text())["cases"]
    ]
    datasets = {}
    for f in sorted(glob.glob(str(HERE.parents[1] / "datasets" / "*.yaml"))):
        cfg = get_dataset_config(Path(f).stem)
        if cfg and cfg.fetch and cfg.fetch.bbox:
            datasets[Path(f).stem] = shapely.box(*cfg.fetch.bbox)
    ok = True
    for r in areas.itertuples():
        b = box(r)
        hold = min((km(b, *xy), k) for k, xy in HOLDOUT_CITIES.items())
        case = min((km(b, c["lon"], c["lat"]), c["id"]) for c in cases)
        lab = min(
            (
                G.inv(
                    *shapely.ops.nearest_points(b, g)[0].coords[0],
                    *shapely.ops.nearest_points(b, g)[1].coords[0],
                )[2]
                / 1000
                if not b.intersects(g)
                else 0.0,
                d,
            )
            for d, g in datasets.items()
        )
        bad = hold[0] < 50 or case[0] < 10
        ok &= not bad
        print(
            f"{r.area:18s} holdout {hold[0]:7.0f} km ({hold[1]})  case {case[0]:7.0f} km ({case[1]})"
            f"  labelled {lab[0]:6.0f} km ({lab[1]}) {'EXCLUDED' if bad else ''}"
        )
    print("all areas pass the hard rules" if ok else "SOME AREAS FAIL")


if __name__ == "__main__":
    main()
