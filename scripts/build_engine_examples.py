"""Write engine/examples/scored_pairs.json: made-up road pairs and what the engine returns.

Other implementations, and copies of the engine, can check themselves against it. The roads
are synthetic, so the file carries no data licence. Rerun this after changing a feature or
shipping a new Spark model:

    uv run python scripts/build_engine_examples.py
"""

import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from crosswalk_engine.contract import MODEL_FEATURE_NAMES, PHYSICAL_DOMAINS
from crosswalk_engine.features import PairFeatures, Roads, compute_features
from crosswalk_engine.model import MatchModel
from crosswalk_engine.projection import project_pairs_to_metres
from crosswalk_engine.scoring import score_pairs
from shapely import LineString
from shapely.affinity import rotate, translate
from shapely.ops import substring

from crosswalk.spark import spark_manifest, spark_model_json

DRAWS = 600
OUTPUT = Path(__file__).parents[1] / "engine" / "examples" / "scored_pairs.json"

PLACES = {
    "mid_latitude": (-71.06, 42.36),
    "equator": (36.8, 0.0),
    "southern": (151.2, -33.87),
    "far_north": (25.78, 71.17),
    "antimeridian": (179.9999, -16.8),
    "utm_zone_edge": (5.9999, 50.0),
}
SHAPES = {
    "straight": [(0, 0), (140, 0)],
    "bend": [(0, 0), (70, 6), (120, 45), (135, 110)],
    "curve": [(90 * math.sin(a / 8), 90 - 90 * math.cos(a / 8)) for a in range(13)],
    "hairpin": [(0, 0), (90, 4), (104, 14), (92, 25), (3, 30)],
    "long": [(0, 0), (300, 25), (640, -10), (1100, 60)],
    "short": [(0, 0), (7, 1)],
}
NAMES = [
    ("Main Street", "Main St"),
    ("North 5th Avenue", "N 5th Ave"),
    ("Interstate 90", "I-90"),
    ("Highway 12", "Highway 21"),
    ("Kirkegata", "Storgata"),
    ("Oak Road", "Elm Road"),
    ("Service Road", "Service Rd"),
    (None, "Harbour View"),
    (None, None),
    ("Невский проспект", "Nevsky Prospect"),
    ({"primary": "中央大街", "common": {"en": "Central Street"}}, "Central St"),
    ("Rue de l'Église", "Rue de l'Eglise"),
]
# Class and subclass of the segment, then of the road.
CLASSES = [
    ("residential", None, "residential", None),
    ("primary", None, "secondary", None),
    ("motorway", None, "motorway", None),
    ("residential", None, "footway", "sidewalk"),
    ("footway", "sidewalk", "footway", "crosswalk"),
    ("service", "driveway", "service", "alley"),
    ("secondary", None, "cycleway", None),
    ("service", None, None, None),
    ("tertiary", None, "unclassified", None),
]


def make_relations(line: LineString, rng: random.Random) -> dict[str, LineString]:
    """Return roads that relate to ``line`` in the ways that matter for matching."""
    near, far = rng.uniform(0.5, 3), rng.uniform(9, 18)
    cut = rng.uniform(0.35, 0.65)
    (x0, y0), (x1, y1) = line.coords[-2], line.coords[-1]
    gap = 2 / math.hypot(x1 - x0, y1 - y0)  # 2 m
    onward = [(x1 + t * (x1 - x0), y1 + t * (y1 - y0)) for t in (gap, 1.1)]
    wobbly = [
        (x + rng.gauss(0, 1.2), y + rng.gauss(0, 1.2))
        for x, y in line.segmentize(line.length / 9).coords
    ]
    return {
        "same": translate(line, near, near / 2),
        "redrawn": LineString(wobbly),
        "reversed": translate(line, -near, near).reverse(),
        "first_part": translate(substring(line, 0, cut, normalized=True), 0, near),
        "last_part_reversed": translate(substring(line, cut, 1, normalized=True), near).reverse(),
        "carries_on": LineString([*line.coords, onward[-1]]),
        "next_block": LineString(onward),
        "beside": translate(line, far / 2, far),
        "crossing": rotate(line, rng.uniform(50, 90)),
    }


def to_degrees(line: LineString, place: tuple[float, float]) -> LineString:
    """Place a line in metres on the globe, rounded like Overture's coordinates."""
    longitude, latitude = place
    scale = 111_320 * math.cos(math.radians(latitude))
    return LineString(
        (
            round((longitude + x / scale + 180) % 360 - 180, 7),
            round(latitude + y / 110_574, 7),
        )
        for x, y in line.coords
    )


def build_pairs() -> pd.DataFrame:
    """Return the input table, with a ``case`` column that says what each pair shows."""
    rng = random.Random(20261208)
    rows = []
    for place_name, place in PLACES.items():
        for shape_name, coords in SHAPES.items():
            base = rotate(LineString(coords), rng.uniform(0, 360), origin=(0, 0))
            for relation, road in make_relations(base, rng).items():
                base_names, names = NAMES[rng.randrange(len(NAMES))]
                base_class, base_subclass, road_class, subclass = rng.choice(CLASSES)
                rows.append(
                    {
                        "case": f"{place_name}/{shape_name}/{relation}",
                        "geometry": to_degrees(road, place).wkt,
                        "base_geometry": to_degrees(base, place).wkt,
                        "names": names,
                        "base_names": base_names,
                        "class": road_class,
                        "base_class": base_class,
                        "subclass": subclass,
                        "base_subclass": base_subclass,
                    }
                )
    rows += physical_rows(rng)
    for case, wkt in {
        "missing": None,
        "empty": "LINESTRING EMPTY",
        "zero_length": "LINESTRING (1 1, 1 1)",
        "point": "POINT (1 1)",
        "multiple_lines": "MULTILINESTRING ((0 0, 0.001 0), (0.002 0, 0.003 0))",
    }.items():
        rows.append({**rows[0], "case": f"unusable/{case}", "geometry": wkt})
    pairs = pd.DataFrame(rows).astype(object)
    pairs.insert(0, "id", [f"road-{i}" for i in range(len(pairs))])
    pairs.insert(1, "base_id", [f"segment-{i}" for i in range(len(pairs))])
    return pairs.where(pairs.notna(), None)


# Physical evidence (crosswalk_engine.physical): a 250 m segment with a bridge at level 1 over
# 116-134 m, against roads over its ground part or its bridge, with and without tags, and with
# only some domains declared. Rows without these columns score as before.
SEGMENT_FLAGS = [{"values": ["is_bridge"], "between": [116 / 250, 134 / 250]}]
SEGMENT_LEVELS = [{"value": 1, "between": [116 / 250, 134 / 250]}]
PHYSICAL_ROADS = {
    "ground_way_on_ground_part": ([(-20, 1.5), (40, 2.5), (100, 1.5)], None, None, None),
    "bridge_way_on_bridge": ([(105, 1.5), (125, 2.5), (145, 1.5)], "yes", None, "1"),
    "ground_way_under_bridge": ([(105, 1.5), (125, 2.5), (145, 1.5)], None, None, None),
    "tunnel_way_under_bridge": ([(105, 1.5), (125, 2.5), (145, 1.5)], None, "yes", "-1"),
    "whole_street": ([(0, 1.5), (250, 1.5)], None, None, None),
}
DECLARED = {
    "osm": list(PHYSICAL_DOMAINS),
    "bridge_only": "bridge",
    "layer_only": ["layer"],
    "nothing": None,
}


def physical_rows(rng: random.Random) -> list[dict]:
    rows = []
    segment = LineString([(0, 0), (250, 0)])
    for place_name in ("mid_latitude", "far_north"):
        angle = rng.uniform(0, 360)
        base = rotate(segment, angle, origin=(0, 0))
        for road_name, (coords, bridge, tunnel, layer) in PHYSICAL_ROADS.items():
            road = rotate(LineString(coords), angle, origin=(0, 0))
            for declared_name, domains in DECLARED.items():
                rows.append(
                    {
                        "case": f"physical/{place_name}/{road_name}/{declared_name}",
                        "geometry": to_degrees(road, PLACES[place_name]).wkt,
                        "base_geometry": to_degrees(base, PLACES[place_name]).wkt,
                        "names": None,
                        "base_names": None,
                        "class": "primary",
                        "base_class": "primary",
                        "subclass": None,
                        "base_subclass": None,
                        "bridge": bridge,
                        "tunnel": tunnel,
                        "layer": layer,
                        "physical_domains": domains,
                        "base_road_flags": SEGMENT_FLAGS,
                        "base_level_rules": SEGMENT_LEVELS,
                    }
                )
    return rows


def to_json_value(value):
    """Return plain JSON types, with null for anything missing."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (list, dict)):
        return value
    return None if value is None or value is pd.NA or value != value else value


def compute_pairs(ref: np.ndarray, target: np.ndarray, pairs: pd.DataFrame) -> PairFeatures:
    """Compute the features of lines already projected to metres, with the other columns."""

    def column(name):
        return pairs[name].to_list() if name in pairs else None

    return compute_features(
        Roads(
            ref,
            *(column(f"base_{c}") for c in ("names", "class", "subclass")),
            road_flags=column("base_road_flags"),
            level_rules=column("base_level_rules"),
        ),
        Roads(
            target,
            *(column(c) for c in ("names", "class", "subclass")),
            **{c: column(c) for c in ("bridge", "tunnel", "layer", "physical_domains")},
        ),
    )


def find_stable(ref: np.ndarray, target: np.ndarray, pairs: pd.DataFrame, model: MatchModel):
    """Return which pairs keep their answer when coordinates move by about 1e-8 metres.

    Machines round differently, so a close call could fail the check on a correct copy.
    """
    rng = np.random.default_rng(20261208)

    def measure(lines_ref, lines_target):
        result = compute_pairs(lines_ref, lines_target, pairs)
        overlaps = [
            (a.dataset_start_frac, a.dataset_end_frac, a.overture_start_frac, a.overture_end_frac)
            if a
            else (np.nan,) * 4
            for a in result.alignments
        ]
        return np.column_stack(
            [
                model.predict_raw_scores(result.model_matrix),
                np.array(overlaps),
                result.model_matrix,
            ]
        )

    def shake(lines, size):
        return shapely.transform(lines, lambda xy: xy + rng.uniform(-size, size, xy.shape))

    expected = measure(ref, target)
    # A third of what tests/engine/test_examples.py allows, for scores and overlaps, then features.
    tolerance = np.repeat([3e-7, 3e-5], [5, len(MODEL_FEATURE_NAMES)])
    stable = np.ones(len(pairs), dtype=bool)
    for i in range(DRAWS):
        size = (2e-9, 2e-8)[i % 2]
        moved = measure(shake(ref, size), shake(target, size))
        close = np.isclose(moved, expected, rtol=3e-7, atol=tolerance, equal_nan=True)
        stable &= close.all(axis=1)
    return stable | np.isnan(expected).all(axis=1)  # unusable pairs stay


def main() -> None:
    """Score the pairs and write them with every intermediate value."""
    model = MatchModel.load(spark_model_json().encode(), spark_manifest())
    inputs = build_pairs()
    lines = (shapely.from_wkt(inputs[c].to_numpy(object)) for c in ("base_geometry", "geometry"))
    ref, target = project_pairs_to_metres(*lines)
    stable = find_stable(ref, target, inputs, model)
    print(f"{(~stable).sum()} of {len(stable)} pairs depend on rounding and are left out")
    inputs, ref, target = inputs[stable].reset_index(drop=True), ref[stable], target[stable]

    pairs = inputs.drop(columns="case")
    for column in ("geometry", "base_geometry"):
        pairs[column] = shapely.to_wkb(shapely.from_wkt(pairs[column])).astype(object)
    scored = score_pairs(pairs, model)
    matrix = compute_pairs(ref, target, pairs).model_matrix
    raw_scores = model.predict_raw_scores(matrix)

    records = []
    for i, row in enumerate(inputs.to_dict("records")):
        case = row.pop("case")
        expected = scored.iloc[i].drop(["id", "base_id"]).to_dict()
        features = dict(zip(MODEL_FEATURE_NAMES, matrix[i], strict=True))
        record = {
            "case": case,
            "input": {k: to_json_value(v) for k, v in row.items()},
            "output": {k: to_json_value(v) for k, v in expected.items()},
            "raw_score": to_json_value(raw_scores[i]),
            "features": {k: to_json_value(v) for k, v in features.items()},
        }
        records.append(json.dumps(record, ensure_ascii=False))
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text("[\n" + ",\n".join(records) + "\n]\n", encoding="utf-8")
    print(f"wrote {len(records)} pairs to {OUTPUT}")


if __name__ == "__main__":
    main()
