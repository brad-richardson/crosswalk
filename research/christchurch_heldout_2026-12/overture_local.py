"""Overture reference for nz_christchurch_streets from the local 2026-11-18.0 mirror.

Runs crosswalk.fetch.overture.fetch_overture_segments / _connectors (the code behind
`crosswalk data fetch reference`) with overturemaps' S3 reader replaced by the same
bbox filter over the read-only local mirror, release pinned to 2026-11-18.0 (snapshot S1's
release). Two threads.

    overture_local.py <mirror_release_dir> <out_dir>
"""

import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

pa.set_cpu_count(2)
pa.set_io_thread_count(2)

DATASET = "nz_christchurch_streets"
RELEASE = "2026-11-18.0"


def main(mirror: Path, out_dir: Path) -> None:
    from geopandas import GeoDataFrame
    from overturemaps.core import _record_batch_reader_from_dataset

    from crosswalk.datasets.schema import get_dataset_config
    from crosswalk.fetch import overture as ov
    from crosswalk.filenames import overture_connectors_filename, overture_segments_filename

    def local_geodataframe(overture_type, bbox=None, release=None, **_):
        assert release == RELEASE, release
        xmin, ymin, xmax, ymax = bbox
        expr = (
            (pc.field("bbox", "xmin") < xmax)
            & (pc.field("bbox", "xmax") > xmin)
            & (pc.field("bbox", "ymin") < ymax)
            & (pc.field("bbox", "ymax") > ymin)
        )
        dataset = ds.dataset(str(mirror / "theme=transportation" / f"type={overture_type}"))
        return GeoDataFrame.from_arrow(_record_batch_reader_from_dataset(dataset, expr))

    ov.geodataframe = local_geodataframe
    cfg = get_dataset_config(DATASET)
    xmin, ymin, xmax, ymax = cfg.fetch.bbox
    original = ov.BoundingBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax)
    bbox, buffer_m = ov.get_buffered_bbox(original, None, ov.DEFAULT_OVERTURE_BUFFER_M)
    out_dir.mkdir(parents=True, exist_ok=True)
    ov.fetch_overture_segments(
        bbox,
        out_dir / overture_segments_filename(DATASET),
        release=RELEASE,
        original_bbox=original,
        buffer_m=buffer_m,
    )
    ov.fetch_overture_connectors(
        bbox,
        out_dir / overture_connectors_filename(DATASET),
        release=RELEASE,
        original_bbox=original,
        buffer_m=buffer_m,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
