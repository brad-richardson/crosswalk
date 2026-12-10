"""Write engine/examples/picked_links.json: made-up scored pairs and the links picked.

Copies of the engine can check ``crosswalk_engine.links.pick_links`` against it. Each area
is a small street grid drawn twice, the second time shifted a few metres, split at other
points, with sidewalks, short pieces and an avenue drawn as two one-way carriageways. The
probabilities are random. Rerun this after changing a rule:

    uv run python scripts/build_engine_link_examples.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from crosswalk_engine.links import pick_links
from pyproj import Transformer
from shapely import LineString
from shapely.affinity import translate
from shapely.ops import substring

OUTPUT = Path(__file__).parents[1] / "engine" / "examples" / "picked_links.json"
PLACES = {
    "mid_latitude": (-71.06, 42.36),
    "far_north": (25.78, 71.17),
    "antimeridian": (179.9995, -16.8),
}
BLOCK = 100.0


def make_area(rng: np.random.Generator) -> tuple[dict, dict]:
    """Return two drawings of one street grid, in metres: ``{id: (class, line, one-way)}``."""
    shift = rng.uniform(-9, 9, size=2)
    roads, segments = {}, {}
    for row in range(4):
        for col in range(3):
            for vertical in (False, True):
                a, b = (col * BLOCK, row * BLOCK), ((col + 1) * BLOCK, row * BLOCK)
                line = LineString([a[::-1], b[::-1]] if vertical else [a, b])
                name = f"{'v' if vertical else 'h'}{row}{col}"
                kind = rng.choice(["residential", "primary", "unknown", "service"])
                roads[f"road-{name}"] = (kind, line, None)
                moved = translate(line, *shift)
                if not vertical and row == 2:  # an avenue: two one-way carriageways
                    for part, side in (("n", 6.0), ("s", -6.0)):
                        carriageway = shapely.offset_curve(moved, side)
                        carriageway = carriageway if side > 0 else carriageway.reverse()
                        segments[f"seg-{name}{part}"] = ("primary", carriageway, "forward")
                    continue
                cuts = sorted(rng.uniform(0.05, 0.95, size=rng.integers(0, 3)))
                if rng.random() < 0.3:  # a short piece
                    start = rng.uniform(0.1, 0.8)
                    cuts = sorted({*cuts, start, start + rng.uniform(0.03, 0.12)})
                bounds = [0.0, *cuts, 1.0]
                for k, (low, high) in enumerate(zip(bounds, bounds[1:], strict=False)):
                    if high - low >= 0.01:
                        piece = substring(moved, low, high, normalized=True)
                        segments[f"seg-{name}-{k}"] = (kind, piece, None)
                if rng.random() < 0.4:  # a sidewalk beside it
                    walk = translate(shapely.offset_curve(line, -8.0), *shift)
                    segments[f"seg-{name}-walk"] = ("footway", walk, None)
    return roads, segments


def span(line: LineString, other: LineString) -> tuple[float, float]:
    """Where ``other`` lies along ``line``, as fractions: a stand-in for the alignment."""
    near = shapely.line_locate_point(line, shapely.get_point(other, [0, -1]), normalized=True)
    return round(float(near.min()), 6), round(float(near.max()), 6)


def make_pairs(place: tuple[float, float], rng: np.random.Generator) -> pd.DataFrame:
    roads, segments = make_area(rng)
    longitude, latitude = place
    zone = int((longitude + 180) // 6) % 60 + 1
    epsg = (32600 if latitude >= 0 else 32700) + zone
    to_metres = Transformer.from_crs(4326, epsg, always_xy=True)
    to_degrees = Transformer.from_crs(epsg, 4326, always_xy=True)
    origin = np.array(to_metres.transform(longitude, latitude))

    def wkt(line: LineString) -> str:
        coords = np.array(line.coords) + origin
        degrees = np.column_stack(to_degrees.transform(*coords.T))
        degrees[:, 0] = (degrees[:, 0] + 180) % 360 - 180
        return shapely.to_wkt(LineString(degrees), rounding_precision=7)

    rows = []
    road_ids, segment_ids = list(roads), list(segments)
    tree = shapely.STRtree([segments[s][1] for s in segment_ids])
    at, near = tree.query([roads[r][1] for r in road_ids], predicate="dwithin", distance=15.0)
    for r, s in zip(at, near, strict=True):
        road, segment = roads[road_ids[r]], segments[segment_ids[s]]
        start, end = span(road[1], segment[1])
        base_start, base_end = span(segment[1], road[1])
        rows.append(
            {
                "id": road_ids[r],
                "base_id": segment_ids[s],
                "geometry": wkt(road[1]),
                "base_geometry": wkt(segment[1]),
                "class": road[0],
                "base_class": segment[0],
                "probability": round(float(rng.uniform(0.3, 1.0)), 3),
                "start": start,
                "end": end,
                "base_start": base_start,
                "base_end": base_end,
                "oneway": road[2],
                "base_oneway": segment[2],
            }
        )
    return pd.DataFrame(rows)


def to_input(pairs: pd.DataFrame) -> pd.DataFrame:
    """The examples' table as ``pick_links`` takes it: WKT to WKB."""
    table = pairs.copy()
    for column in ("geometry", "base_geometry"):
        table[column] = pd.Series(
            list(shapely.to_wkb(shapely.from_wkt(table[column]))), dtype=object
        )
    return table


def main() -> None:
    rng = np.random.default_rng(2026_12_10)
    areas = []
    for name, place in PLACES.items():
        pairs = make_pairs(place, rng)
        links = pick_links(to_input(pairs))
        records = pairs.astype(object).where(pairs.notna(), None).to_dict(orient="records")
        chosen = [
            {"row": int(row), "group": group, "component": int(component)}
            for row, group, component in zip(
                links.index, links["group"], links["component"], strict=True
            )
        ]
        head = {"place": name, "min_probability": 0.5}
        areas.append(
            json.dumps(head)[:-1]
            + ',\n "links": [\n  '
            + ",\n  ".join(json.dumps(link) for link in chosen)
            + '\n ],\n "pairs": [\n  '
            + ",\n  ".join(json.dumps(record, ensure_ascii=False) for record in records)
            + "\n ]}"
        )
        print(f"{name}: {len(pairs)} pairs, {len(links)} links")
    OUTPUT.write_text("[\n" + ",\n".join(areas) + "\n]\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
