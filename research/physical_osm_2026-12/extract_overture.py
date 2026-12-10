"""Clip Overture 2026-07-22.0 transportation segments to each area (one scan of the release).

Usage: extract_overture.py <segment parquet glob> <out dir>
Writes <out dir>/<area>_segment.parquet with every column of the release.
"""

import sys
from pathlib import Path

import duckdb
import pandas as pd

HERE = Path(__file__).parent
MARGIN = 0.01  # degrees beyond the area box, so lines near the edge are whole


def main():
    src, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    areas = pd.read_csv(HERE / "areas.csv")
    con = duckdb.connect()
    con.execute(f"SET threads=3; SET memory_limit='8GB'; SET temp_directory='{out}/duck_tmp'")
    for r in areas.itertuples():
        h = r.half_deg + MARGIN
        x0, y0, x1, y1 = r.lon - h, r.lat - h, r.lon + h, r.lat + h
        con.execute(
            f"""copy (select * from read_parquet('{src}')
                where bbox.xmax >= {x0} and bbox.xmin <= {x1}
                  and bbox.ymax >= {y0} and bbox.ymin <= {y1})
                to '{out}/{r.area}_segment.parquet' (format parquet, compression zstd)"""
        )
        n = con.execute(f"select count(*) from '{out}/{r.area}_segment.parquet'").fetchone()[0]
        print(r.area, n, flush=True)


if __name__ == "__main__":
    main()
