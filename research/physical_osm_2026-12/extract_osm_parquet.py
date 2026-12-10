"""Cut highway ways (whole, with every node) for each area from a planet-wide OSM parquet
(type=node / type=way tables with id, tags, lat, lon, nds, version) into one .osm.pbf per area.

An alternative to `osmium extract` with the same boxes (area box + 0.01 degree): a way is kept
when any of its nodes lies in the box, with all its nodes, tags and version.
Usage: extract_osm_parquet.py <parquet root> <out dir>
"""

import sys
from pathlib import Path

import duckdb
import osmium
import pandas as pd

HERE = Path(__file__).parent
MARGIN = 0.01


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(HERE / "areas.csv")
    boxes = " or ".join(
        f"(lat between {r.lat - r.half_deg - MARGIN} and {r.lat + r.half_deg + MARGIN} and "
        f"lon between {r.lon - r.half_deg - MARGIN} and {r.lon + r.half_deg + MARGIN})"
        for r in A.itertuples()
    )
    cache = out / "cache.duckdb"
    con = duckdb.connect(str(cache))
    con.execute(f"SET threads=4; SET memory_limit='12GB'; SET temp_directory='{out}/duck_tmp'")
    if con.execute(
        "select count(*) from information_schema.tables where table_name='n'"
    ).fetchone()[0]:
        return write_areas(con, A, out)
    con.execute(
        f"create table n_in as select id from read_parquet('{root}/type=node/*.parquet') where {boxes}"
    )
    print("nodes in boxes", con.execute("select count(*) from n_in").fetchone(), flush=True)
    con.execute(
        f"""create table wid as select distinct id from
            (select id, unnest(nds).ref r from read_parquet('{root}/type=way/*.parquet')) x
            semi join n_in on x.r = n_in.id"""
    )
    con.execute(
        f"""create table w as select id, version, tags, list_transform(nds, lambda x: x.ref) refs
            from read_parquet('{root}/type=way/*.parquet') semi join wid using(id)"""
    )
    print("ways", con.execute("select count(*) from w").fetchone(), flush=True)
    con.execute("create table need as select distinct unnest(refs) id from w")
    con.execute(
        f"""create table n as select n.id, n.lat, n.lon
            from read_parquet('{root}/type=node/*.parquet') n semi join need using(id)"""
    )
    print("nodes", con.execute("select count(*) from n").fetchone(), flush=True)
    write_areas(con, A, out)


def write_areas(con, A, out):
    for r in A.itertuples():
        h = r.half_deg + MARGIN
        x0, y0, x1, y1 = r.lon - h, r.lat - h, r.lon + h, r.lat + h
        ways = con.execute(
            f"""select distinct w.id, w.version, w.tags, w.refs from w,
                (select w.id wid from w, unnest(w.refs) u(r) join n on n.id = u.r
                 where n.lat between {y0} and {y1} and n.lon between {x0} and {x1}) k
                where k.wid = w.id order by w.id"""
        ).df()
        nodes = con.execute(
            "select n.* from n semi join (select distinct unnest(refs) id from ways) using(id) order by id"
        ).df()
        f = out / f"{r.area}.osm.pbf"
        f.unlink(missing_ok=True)
        wr = osmium.SimpleWriter(str(f))
        for nd in nodes.itertuples():
            wr.add_node(
                osmium.osm.mutable.Node(id=int(nd.id), location=(nd.lon, nd.lat), version=1)
            )
        for wy in ways.itertuples():
            t = wy.tags
            kv = (
                isinstance(t, dict) and set(t) == {"key", "value"} and not isinstance(t["key"], str)
            )
            tags = dict(zip(t["key"], t["value"], strict=True)) if kv else dict(t)
            wr.add_way(
                osmium.osm.mutable.Way(
                    id=int(wy.id),
                    version=int(wy.version),
                    nodes=[int(x) for x in wy.refs],
                    tags=tags,
                )
            )
        wr.close()
        print(r.area, len(ways), "ways", len(nodes), "nodes", flush=True)


if __name__ == "__main__":
    main()
