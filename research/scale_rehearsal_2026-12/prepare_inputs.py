"""Build the rehearsal's two input tables: OSM ways (roads) and Overture segments.

roads:    OSM highway ways from a .osm.pbf, as the platform would hand them to the engine:
          id (way id as text), geometry (WKB, lon/lat), names, class, subclass, oneway
          ("forward"/"backward"/None), bridge, tunnel, layer (raw tags) and
          physical_domains ("bridge,tunnel,layer": OSM ways declare all three).
segments: Overture transportation segments of every subtype (rail and water included, so
          the engine's subtype filter is exercised) whose bbox meets the area: id, geometry
          (WKB), names, subtype, class, subclass, road_flags, level_rules and oneway (derived
          from an unconditional access_restrictions rule that denies one heading).

Usage:
  prepare_inputs.py roads <in.osm.pbf> <out.parquet> [--polygon area.wkb]
  prepare_inputs.py segments <segment parquet glob> <out.parquet> --bbox x0 y0 x1 y1
      [--polygon area.wkb]

With --polygon (a WKB file in lon/lat) only lines that meet the polygon are kept.
"""

import argparse
import time
from pathlib import Path

import duckdb
import numpy as np
import osmium
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely

HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
    "residential", "living_street", "service", "pedestrian", "footway", "path",
    "cycleway", "steps", "track", "bridleway", "road",
}  # fmt: skip


def subclass(tags: dict) -> str | None:
    """As the drift study's build_pairs.py maps OSM tags to Overture subclasses."""
    h = tags["highway"]
    if h.endswith("_link"):
        return "link"
    if "crossing" in (tags.get("footway"), tags.get("path")):
        return "crosswalk"
    if tags.get("cycleway") == "crossing":
        return "cycle_crossing"
    if tags.get("footway") == "sidewalk":
        return "sidewalk"
    if h == "service" and tags.get("service") in ("driveway", "alley", "parking_aisle"):
        return tags["service"]
    return None


def oneway(tags: dict) -> str | None:
    """OSM oneway as the engine reads it: relative to the way's own direction."""
    value = (tags.get("oneway") or "").lower()
    if value in ("yes", "true", "1"):
        return "forward"
    if value in ("-1", "reverse"):
        return "backward"
    if value == "no":
        return None
    if tags.get("junction") in ("roundabout", "circular") or tags["highway"] == "motorway":
        return "forward"
    return None


class Ways(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.broken = 0

    def way(self, w):
        tags = {t.k: t.v for t in w.tags}
        if tags.get("highway") not in HIGHWAYS or tags.get("area") == "yes":
            return
        try:
            coords = [(n.lon, n.lat) for n in w.nodes]
        except osmium.InvalidLocationError:
            self.broken += 1
            return
        if len(coords) < 2:
            self.broken += 1
            return
        h = tags["highway"]
        self.rows.append(
            (
                str(w.id),
                shapely.to_wkb(shapely.LineString(coords)),
                tags.get("name"),
                "unknown" if h == "road" else h.removesuffix("_link"),
                subclass(tags),
                oneway(tags),
                tags.get("bridge"),
                tags.get("tunnel"),
                tags.get("layer"),
            )
        )


def keep_in(wkb: pd.Series, polygon_path: str | None) -> np.ndarray:
    if not polygon_path:
        return np.ones(len(wkb), bool)
    polygon = shapely.from_wkb(Path(polygon_path).read_bytes())
    shapely.prepare(polygon)
    return shapely.intersects(polygon, shapely.from_wkb(wkb.to_numpy()))


def roads(args):
    t = time.time()
    handler = Ways()
    handler.apply_file(args.src, locations=True, idx="flex_mem")
    cols = ["id", "geometry", "names", "class", "subclass", "oneway", "bridge", "tunnel", "layer"]
    frame = pd.DataFrame(handler.rows, columns=cols)
    frame = frame[keep_in(frame["geometry"], args.polygon)]
    frame["physical_domains"] = "bridge,tunnel,layer"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), args.out)
    print(
        f"roads {len(frame)} (skipped {handler.broken} without a usable line) {time.time() - t:.0f}s"
    )


def segments(args):
    t = time.time()
    x0, y0, x1, y1 = args.bbox
    con = duckdb.connect()
    con.execute("SET threads=2; SET memory_limit='8GB'")
    frame = con.execute(
        f"""
        select id, geometry, names, subtype, class, subclass, road_flags, level_rules,
          case
            when len(list_filter(access_restrictions, lambda r: {_one_way("backward")})) > 0
              then 'forward'
            when len(list_filter(access_restrictions, lambda r: {_one_way("forward")})) > 0
              then 'backward'
          end as oneway
        from read_parquet('{args.src}')
        where bbox.xmin <= {x1} and bbox.xmax >= {x0} and bbox.ymin <= {y1} and bbox.ymax >= {y0}
        """
    ).to_arrow_table()
    keep = keep_in(frame.column("geometry").to_pandas(), args.polygon)
    frame = frame.filter(pa.array(keep))
    # Plain binary WKB, not the GEOMETRY logical type, so Spark 3.5 reads it as binary.
    i = frame.schema.get_field_index("geometry")
    frame = frame.set_column(i, "geometry", frame.column("geometry").cast(pa.binary()))
    pq.write_table(frame, args.out)
    print(f"segments {frame.num_rows} {time.time() - t:.0f}s")


def _one_way(denied_heading: str) -> str:
    """An access rule that denies one heading to everyone, always, on the whole segment."""
    return (
        f"r.access_type = 'denied' and r.\"when\".heading = '{denied_heading}' "
        'and r."between" is null and r."when".during is null and r."when"."mode" is null '
        'and r."when"."using" is null and r."when".recognized is null '
        'and r."when".vehicle is null'
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["roads", "segments"])
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--bbox", type=float, nargs=4)
    p.add_argument("--polygon")
    args = p.parse_args()
    (roads if args.kind == "roads" else segments)(args)


if __name__ == "__main__":
    main()
