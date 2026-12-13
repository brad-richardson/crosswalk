"""Christchurch snapshot: one network fetch, then conform through the repo's ArcGIS path.

raw <raw_dir>        page the FeatureServer once (crosswalk.fetch.arcgis paginator,
                     same bbox and outSR as `crosswalk data fetch target`), write
                     features.geojson sorted by StreetCentreLineID, print sha256
conform <raw_dir> <out_dir>
                     run crosswalk.fetch.target.fetch_dataset with the paginator
                     replaced by the saved features, so the parquet comes from the
                     same code as a live fetch
"""

import hashlib
import json
import sys
from pathlib import Path

DATASET = "nz_christchurch_streets"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw(raw_dir: Path) -> None:
    from crosswalk.datasets.schema import get_dataset_config
    from crosswalk.fetch import arcgis

    cfg = get_dataset_config(DATASET)
    feats = arcgis._fetch_all_features(cfg.source.url, 2000, "1=1", tuple(cfg.fetch.bbox))
    feats.sort(key=lambda f: f["properties"]["StreetCentreLineID"])
    ids = [f["properties"]["StreetCentreLineID"] for f in feats]
    assert len(ids) == len(set(ids)), "duplicate StreetCentreLineID"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / "features.geojson"
    out.write_text(
        json.dumps({"type": "FeatureCollection", "features": feats}, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({"rows": len(feats), "sha256": sha256(out), "path": str(out)}))


def conform(raw_dir: Path, out_dir: Path) -> None:
    from crosswalk.fetch import arcgis
    from crosswalk.fetch.target import fetch_dataset

    feats = json.loads((raw_dir / "features.geojson").read_text(encoding="utf-8"))["features"]
    arcgis._fetch_all_features = lambda *a, **k: feats
    path = fetch_dataset(DATASET, output_dir=out_dir, force=True, skip_quality_check=True)
    print(json.dumps({"rows_in": len(feats), "path": str(path), "sha256": sha256(path)}))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "raw":
        raw(Path(args[0]))
    elif cmd == "conform":
        conform(Path(args[0]), Path(args[1]))
    else:
        sys.exit(__doc__)
