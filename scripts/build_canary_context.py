"""Write each canary pair case's surrounding network to tests/critical/context/*.json.gz.

A pair case stores one OSM way and one Overture segment. Its ``context`` adds every Overture
road segment and every OSM highway way within ``--radius`` metres of the case's OSM way, from
the releases the cases were built from (Overture 2026-11-18.0, the OSM planet of 2026-11-30),
so link picking and other network signals can be checked around the pair. Lines are stored
whole (not clipped), with the same fields as the case's own lines. There is one gzipped file
per file of cases (the context is about 5 MB as plain JSON), keyed by case id; the tests
attach each entry to its case as ``case["context"]``. The cases themselves are only read:
the script checks that each case's own way and segment are reproduced from the same data,
and refuses to write otherwise.

Usage (needs the ``osmium`` command-line tool; keep its threads low on a shared machine):

    OSMIUM_POOL_THREADS=3 uv run python scripts/build_canary_context.py \\
        --overture-segments '<release>/theme=transportation/type=segment/*.parquet' \\
        --osm-pbf <planet-or-highway-extract>.osm.pbf --work-dir <scratch dir>

The OSM pass reads the whole planet file once (``osmium extract`` with every case's box).
Both inputs are cut down into ``--work-dir`` and reused on a rerun with the same inputs and
boxes (the file names carry a hash of them). Rerunning rewrites the context files (the same
bytes from the same data). It prints what it found per case and, for a ``no_match`` between
roads, whether the context holds the way's own segment and the segment's own way (from
Overture's ``sources``), which shows a case whose meaning changed; and any OSM way a context
segment was cut from that the OSM file didn't give.
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import duckdb
import osmium
import pandas as pd
import shapely
from crosswalk_engine.contract import ROAD_SUBTYPE
from crosswalk_engine.projection import project_area_to_metres

CRITICAL = Path(__file__).parents[1] / "tests" / "critical"
CASES, CONTEXT = CRITICAL / "cases", CRITICAL / "context"
OSM_EXTRACT = "2026-11-30"
OVERTURE_RELEASE = "2026-11-18.0"
# The OSM tags a case keeps (the tests read highway, name, oneway, footway, service and
# junction; the rest describe level and mode).
WAY_TAGS = (
    "highway", "name", "bridge", "tunnel", "layer", "oneway", "footway", "railway",
    "junction", "service", "cycleway", "ford",
)  # fmt: skip
SEGMENT_FIELDS = (
    "id", "version", "subtype", "class", "subclass", "names", "oneway", "flags",
    "level_rules", "wkb_hex",
)  # fmt: skip
METRES_PER_DEGREE = 111_320.0
# osmium keeps a way only if one of its nodes is in the area, so the OSM area reaches this
# far beyond the radius: a way passing near the case between nodes far apart is still read.
OSM_MARGIN_M = 2000.0


def _cache_name(stem: str, suffix: str, *keys) -> str:
    """A work-dir file name tied to its inputs, so a changed radius or case set isn't reused."""
    digest = hashlib.sha256(json.dumps(keys, default=str).encode()).hexdigest()[:12]
    return f"{stem}-{digest}{suffix}"


def boxes(line: shapely.LineString, radius_m: float) -> list[tuple[float, float, float, float]]:
    """Longitude/latitude boxes (x0, y0, x1, y1) holding everything within radius of line.

    The margin is generous (1.5x); lines are filtered by distance in metres afterwards. A box
    that crosses the antimeridian is split in two.
    """
    x0, y0, x1, y1 = line.bounds
    dy = 1.5 * radius_m / METRES_PER_DEGREE
    widest = max(abs(y0), abs(y1)) + dy
    dx = 1.5 * radius_m / (METRES_PER_DEGREE * max(math.cos(math.radians(min(widest, 89.0))), 0.01))
    y0, y1, x0, x1 = max(y0 - dy, -90.0), min(y1 + dy, 90.0), x0 - dx, x1 + dx
    if x0 < -180:
        return [(x0 + 360, y0, 180.0, y1), (-180.0, y0, x1, y1)]
    if x1 > 180:
        return [(x0, y0, 180.0, y1), (-180.0, y0, x1 - 360, y1)]
    return [(x0, y0, x1, y1)]


# ------------------------------------------------------------------ Overture


def _ranges(rules, flag=None):
    out = []
    for rule in list(rules) if rules is not None else []:
        between = rule["between"]
        span = (
            None if between is None else [round(float(between[0]), 4), round(float(between[1]), 4)]
        )
        if flag is None:
            out.append({"value": int(rule["value"]), "between": span})
        elif rule["values"] is not None and flag in list(rule["values"]):
            out.append({"between": span})
    return out


def _names(names):
    if not isinstance(names, dict):
        return None
    out = {"primary": names.get("primary")}
    common = names.get("common")
    if common is not None and len(common):
        out["common"] = dict(common.items() if isinstance(common, dict) else list(common))
    return out


def _oneway(restrictions):
    """Overture's one-way direction: travel denied against it, for every mode."""
    forward = backward = False
    for rule in list(restrictions) if restrictions is not None else []:
        when = rule.get("when") or {}
        mode = when.get("mode")
        if rule.get("access_type") == "denied" and (mode is None or len(mode) == 0):
            forward |= when.get("heading") == "forward"
            backward |= when.get("heading") == "backward"
    return (
        "forward" if backward and not forward else "backward" if forward and not backward else None
    )


def segment_record(row) -> dict:
    record = {
        "id": row["id"],
        "version": int(row["version"]),
        "subtype": row["subtype"],
        "class": row["class"] if isinstance(row["class"], str) else None,
        "subclass": row["subclass"] if isinstance(row["subclass"], str) else None,
        "names": _names(row["names"]),
        "oneway": _oneway(row["access_restrictions"]),
        "flags": {
            "is_bridge": _ranges(row["road_flags"], flag="is_bridge"),
            "is_tunnel": _ranges(row["road_flags"], flag="is_tunnel"),
        },
        "level_rules": _ranges(row["level_rules"]),
        "wkb_hex": bytes(row["wkb"]).hex(),
    }
    return {key: record[key] for key in SEGMENT_FIELDS}


def osm_sources(row) -> set[str]:
    """The OSM ways a segment was cut from (only for the meaning check; not stored)."""
    return {
        source["record_id"].split("@")[0]
        for source in (list(row["sources"]) if row["sources"] is not None else [])
        if source["dataset"] == "OpenStreetMap"
        and (source["record_id"] or "").startswith("w")
        and not source.get("property")
    }


def load_segments(
    pattern: str, ids: set[str], all_boxes: list, threads: int, work_dir: Path
) -> pd.DataFrame:
    """Road segments in any box, and the case segments by id (any subtype)."""
    out = work_dir / _cache_name("context_segments", ".parquet", pattern, sorted(ids), all_boxes)
    if not out.exists():
        where = " or ".join(
            f"(bbox.xmax >= {x0} and bbox.xmin <= {x1} and bbox.ymax >= {y0} and bbox.ymin <= {y1})"
            for x0, y0, x1, y1 in all_boxes
        )
        id_list = ", ".join(f"'{i}'" for i in sorted(ids))
        con = duckdb.connect()
        con.execute(f"set threads={threads}; set enable_progress_bar=false")
        con.execute("install spatial; load spatial")
        con.execute(
            f"""copy (select id, version, subtype, class, subclass, names, sources, road_flags,
            level_rules, access_restrictions, ST_AsWKB(geometry) as wkb
            from read_parquet('{pattern}')
            where (subtype = '{ROAD_SUBTYPE}' and ({where})) or id in ({id_list}))
            to '{out}.part' (format parquet)"""
        )
        Path(f"{out}.part").rename(out)  # a run cut short leaves no cache behind
    return pd.read_parquet(out)


# ------------------------------------------------------------------ OSM


class _Ways(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows = []

    def way(self, way):
        if "highway" not in way.tags:
            return
        try:
            coords = [(node.lon, node.lat) for node in way.nodes]
        except osmium.InvalidLocationError:
            return
        if len(coords) < 2:
            return
        self.rows.append(
            {
                "id": f"w{way.id}",
                "version": way.version,
                "tags": {key: way.tags.get(key) for key in WAY_TAGS if key in way.tags},
                "wkb_hex": shapely.to_wkb(shapely.LineString(coords)).hex(),
            }
        )


def load_ways(pbf: Path, all_boxes: list, work_dir: Path) -> pd.DataFrame:
    """Every highway way with a node in any box, from one pass over the planet file.

    Make the boxes ``OSM_MARGIN_M`` wider than the radius (see there).
    """
    polygon = shapely.union_all([shapely.box(*b) for b in all_boxes])
    parts = list(polygon.geoms) if hasattr(polygon, "geoms") else [polygon]
    geojson = {
        "type": "Feature",
        "properties": {},
        "geometry": {
            "type": "MultiPolygon",
            "coordinates": [shapely.geometry.mapping(p)["coordinates"] for p in parts],
        },
    }
    area = work_dir / _cache_name("context_boxes", ".geojson", str(pbf), all_boxes)
    area.write_text(json.dumps(geojson))
    out = work_dir / _cache_name("context", ".osm.pbf", str(pbf), all_boxes)
    if not out.exists():
        env = {**os.environ, "OSMIUM_POOL_THREADS": os.environ.get("OSMIUM_POOL_THREADS", "3")}
        subprocess.run(
            ["osmium", "extract", "--overwrite", "-s", "complete_ways", "-p", str(area),
             "-o", f"{out}.part.osm.pbf", str(pbf)],
            check=True, env=env,
        )  # fmt: skip
        Path(f"{out}.part.osm.pbf").rename(out)
    handler = _Ways()
    handler.apply_file(str(out), locations=True)
    return pd.DataFrame(handler.rows).drop_duplicates("id").reset_index(drop=True)


# ------------------------------------------------------------------ build


def _within(focus_hex: str, records: list[dict], radius_m: float) -> list[bool]:
    focus = shapely.from_wkb([bytes.fromhex(focus_hex)])
    lines = shapely.from_wkb([bytes.fromhex(r["wkb_hex"]) for r in records])
    if not len(lines):
        return []
    focus_m, lines_m = project_area_to_metres(focus, lines)
    return list(shapely.distance(lines_m, focus_m[0]) <= radius_m)


def _same_line(found: dict | None, stored: dict) -> bool:
    """The same record; coordinates may differ by float noise (two ways were read from the
    planet's parquet, not its pbf, when the cases were built)."""
    if found is None:
        return False
    rest = {k: v for k, v in found.items() if k != "wkb_hex"}
    if rest != {k: v for k, v in stored.items() if k != "wkb_hex"}:
        return False
    a, b = (shapely.from_wkb(bytes.fromhex(r["wkb_hex"])) for r in (found, stored))
    return shapely.equals_exact(a, b, tolerance=1e-9)


class _Index:
    """Finds the lines (lon/lat) that cross any of a case's boxes."""

    def __init__(self, records: list[dict]):
        self.records = records
        self.tree = shapely.STRtree(
            shapely.from_wkb([bytes.fromhex(r["wkb_hex"]) for r in records])
        )

    def near(self, case_boxes: list) -> list[dict]:
        hits = self.tree.query([shapely.box(*b) for b in case_boxes], predicate="intersects")[1]
        return [self.records[i] for i in sorted(set(hits.tolist()))]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--overture-segments", required=True, help="parquet glob of segments")
    parser.add_argument("--osm-pbf", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--radius", type=float, default=100.0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(CASES.glob("*.json"))
    docs = {path: json.loads(path.read_text(encoding="utf-8")) for path in files}
    pairs = [c for doc in docs.values() for c in doc["cases"] if c["kind"] == "pair"]
    case_boxes = {
        c["id"]: boxes(shapely.from_wkb(bytes.fromhex(c["osm"][0]["wkb_hex"])), args.radius)
        for c in pairs
    }
    all_boxes = [b for bs in case_boxes.values() for b in bs]

    segments = load_segments(
        args.overture_segments,
        {c["overture"][0]["id"] for c in pairs},
        all_boxes,
        args.threads,
        args.work_dir,
    )
    segment_records = [segment_record(row) for _, row in segments.iterrows()]
    sources = {row["id"]: osm_sources(row) for _, row in segments.iterrows()}
    by_segment = {r["id"]: r for r in segment_records}
    osm_boxes = [
        b
        for c in pairs
        for b in boxes(
            shapely.from_wkb(bytes.fromhex(c["osm"][0]["wkb_hex"])), args.radius + OSM_MARGIN_M
        )
    ]
    ways = load_ways(args.osm_pbf, osm_boxes, args.work_dir)
    way_records = ways.to_dict("records")
    by_way = {r["id"]: r for r in way_records}

    way_index, segment_index = _Index(way_records), _Index(segment_records)
    notes, contexts = [], {}
    for case in pairs:
        (way,), (segment,) = case["osm"], case["overture"]
        if not _same_line(by_way.get(way["id"]), way):
            raise SystemExit(f"{case['id']}: the extract doesn't reproduce way {way['id']}")
        # Two water segments have no class, stored as NaN when the cases were written.
        stored = {
            k: None if isinstance(v, float) and math.isnan(v) else v for k, v in segment.items()
        }
        if by_segment.get(segment["id"]) != stored:
            raise SystemExit(f"{case['id']}: the release doesn't reproduce {segment['id']}")
        bs = case_boxes[case["id"]]
        near_ways = [r for r in way_index.near(bs) if r["id"] != way["id"]]
        near_segments = [
            r
            for r in segment_index.near(bs)
            if r["id"] != segment["id"] and r["subtype"] == ROAD_SUBTYPE
        ]
        near_ways = [
            r for r, ok in zip(near_ways, _within(way["wkb_hex"], near_ways, args.radius)) if ok
        ]
        near_segments = [
            r
            for r, ok in zip(near_segments, _within(way["wkb_hex"], near_segments, args.radius))
            if ok
        ]
        contexts[case["id"]] = {
            "radius_m": args.radius,
            "osm_extract": OSM_EXTRACT,
            "overture_release": OVERTURE_RELEASE,
            "osm": sorted(near_ways, key=lambda r: r["id"]),
            "overture": sorted(near_segments, key=lambda r: r["id"]),
        }
        # Every OSM way a context segment was cut from, if it comes near, should be there.
        near_ids = {r["id"] for r in near_ways} | {way["id"]}
        cut_from = set().union(*(sources[r["id"]] for r in near_segments))
        unread = sorted(i for i in cut_from - near_ids if i not in by_way)
        if unread:
            notes.append(
                f"{case['id']}: context segments were cut from ways the OSM area lacks "
                f"(check: deleted since Overture's build, or over {OSM_MARGIN_M:.0f} m away): "
                f"{unread}"
            )
        own_segments = [r["id"] for r in near_segments if way["id"] in sources[r["id"]]]
        own_ways = sorted(sources[segment["id"]] & {r["id"] for r in near_ways})
        line = (
            f"{case['id']}: {len(near_ways)} ways, {len(near_segments)} segments; "
            f"way's own segments {len(own_segments)}; "
            f"segment cut from {sorted(sources[segment['id']])} (in context: {own_ways})"
        )
        print(line)
        is_road = segment["subtype"] == ROAD_SUBTYPE
        if case["expected"]["verdict"] == "no_match" and is_road:
            if way["id"] in sources[segment["id"]]:
                notes.append(f"{case['id']}: the segment was cut from the way itself")
            if not own_segments:
                notes.append(f"{case['id']}: no segment in context was cut from the way")
            if not own_ways:
                notes.append(f"{case['id']}: the segment's own way isn't in context")

    CONTEXT.mkdir(exist_ok=True)
    for path, doc in docs.items():
        ids = [c["id"] for c in doc["cases"] if c["kind"] == "pair"]
        if not ids:
            continue
        text = json.dumps(
            {"cases": {i: contexts[i] for i in ids}}, ensure_ascii=False, separators=(",", ":")
        )
        out = CONTEXT / f"{path.stem}.json.gz"
        out.write_bytes(gzip.compress(text.encode("utf-8"), compresslevel=9, mtime=0))
        print(out.name, out.stat().st_size)
    print("\n".join(["", "To check:", *notes] if notes else ["", "No case looks different."]))


if __name__ == "__main__":
    main()
