"""The canary cases: hand-picked situations that show when the engine's behaviour changes.

Every case is real OSM and Overture geometry, with an answer the repo owner confirmed. Each
case's state today (right, or a recorded known failure) is pinned, so any change in either
direction fails until it is accepted. The set is never used for training or tuning. See
README.md in this folder.
"""

import inspect
import json
import tomllib
from pathlib import Path

import pandas as pd
import pytest
import shapely
from crosswalk_engine.contract import PHYSICAL_DOMAINS, ROAD_SUBTYPE
from crosswalk_engine.links import pick_links
from crosswalk_engine.model import MatchModel
from crosswalk_engine.projection import project_area_to_metres
from crosswalk_engine.scoring import score_pairs

from crosswalk.spark import spark_manifest, spark_model_json

HERE = Path(__file__).parent
CASES = [
    case
    for path in sorted((HERE / "cases").glob("*.json"))
    for case in json.loads(path.read_text(encoding="utf-8"))["cases"]
]
KNOWN_FAILURES = tomllib.loads((HERE / "known_failures.toml").read_text(encoding="utf-8"))

# How to accept a change of state, shown with every failure.
ACCEPT = (
    "Canary changed state. If the change is intended, record the case's new state in "
    "tests/critical/known_failures.toml (add, update or remove its line, with a one-line "
    "reason) in a reviewed PR. Changing its expected answer needs the repo owner."
)

# A pair is a match at pick_links' default floor.
FLOOR = inspect.signature(pick_links).parameters["min_probability"].default
# In a scene, every way is paired with every segment this close to it, as a spatial join
# would.
CANDIDATE_RADIUS_M = 30.0
# A match must overlap at least this much of the stretch of the segment cut from the way.
MIN_STRETCH_COVERED = 0.8


@pytest.fixture(scope="module")
def model():
    return MatchModel.load(spark_model_json().encode(), spark_manifest())


def _cases(kind):
    return [
        pytest.param(
            case,
            id=case["id"],
            marks=[
                pytest.mark.xfail(
                    strict=True,
                    raises=AssertionError,
                    reason=f"recorded as failing: {KNOWN_FAILURES[case['id']]}. {ACCEPT}",
                )
            ]
            if case["id"] in KNOWN_FAILURES
            else [],
        )
        for case in CASES
        if case["kind"] == kind
    ]


def _osm_class(tags):
    """An OSM way's Overture class and subclass, as Overture maps them."""
    highway = tags.get("highway")
    road_class, subclass = highway, None
    if highway and highway.endswith("_link"):
        road_class, subclass = highway.removesuffix("_link"), "link"
    if highway == "road":
        road_class = "unknown"
    if highway == "footway" and tags.get("footway") in ("sidewalk", "crossing"):
        subclass = {"sidewalk": "sidewalk", "crossing": "crosswalk"}[tags["footway"]]
    if highway == "service" and tags.get("service") in ("parking_aisle", "driveway", "alley"):
        subclass = tags["service"]
    return road_class, subclass


def _osm_oneway(tags):
    value = tags.get("oneway")
    if value in ("yes", "true", "1"):
        return "forward"
    if value == "-1":
        return "backward"
    implied = (
        tags.get("junction") in ("roundabout", "circular") or tags.get("highway") == "motorway"
    )
    return "forward" if value is None and implied else None


def _road_flags(flags):
    """The case's per-flag ranges as Overture ``road_flags``: disjoint ranges, all their flags."""
    ranges = [
        (flag, *((0.0, 1.0) if r.get("between") is None else r["between"]))
        for flag, rs in (flags or {}).items()
        for r in rs
    ]
    cuts = sorted({0.0, 1.0, *(r[1] for r in ranges), *(r[2] for r in ranges)})
    rules = []
    for start, end in zip(cuts, cuts[1:], strict=False):
        values = sorted({f for f, s, e in ranges if s <= start and end <= e})
        if values:
            rules.append({"values": values, "between": [start, end]})
    return rules


def _pair_row(way, segment):
    """One pair, as an OSM-to-Overture caller passes it: OSM ways declare every domain."""
    road_class, subclass = _osm_class(way["tags"])
    tags = way["tags"]
    return {
        "id": way["id"],
        "base_id": segment["id"],
        "geometry": bytes.fromhex(way["wkb_hex"]),
        "base_geometry": bytes.fromhex(segment["wkb_hex"]),
        "names": way["tags"].get("name"),
        "base_names": segment["names"],
        "class": road_class,
        "base_class": segment["class"],
        "subclass": subclass,
        "base_subclass": segment["subclass"],
        "base_subtype": segment["subtype"],
        "oneway": _osm_oneway(way["tags"]),
        "base_oneway": segment["oneway"],
        "bridge": tags.get("bridge"),
        "tunnel": tags.get("tunnel"),
        "layer": tags.get("layer"),
        "physical_domains": list(PHYSICAL_DOMAINS),
        "base_road_flags": _road_flags(segment.get("flags")),
        "base_level_rules": segment.get("level_rules") or [],
    }


def _score(rows, model):
    pairs = pd.DataFrame(rows)
    scored = score_pairs(pairs, model)
    columns = ["probability", "start", "end", "base_start", "base_end"]
    pairs[columns] = scored[columns].to_numpy()
    return pairs


def _lines(records):
    return shapely.from_wkb([bytes.fromhex(record["wkb_hex"]) for record in records])


def _networks(case):
    """Every way and segment of a case, as ``pick_links`` takes them."""
    roads = pd.DataFrame(
        {
            "id": [way["id"] for way in case["osm"]],
            "geometry": [bytes.fromhex(way["wkb_hex"]) for way in case["osm"]],
            "class": [_osm_class(way["tags"])[0] for way in case["osm"]],
        }
    )
    segments = pd.DataFrame(
        {
            "id": [segment["id"] for segment in case["overture"]],
            "geometry": [bytes.fromhex(segment["wkb_hex"]) for segment in case["overture"]],
            "class": [segment["class"] for segment in case["overture"]],
            "subtype": [segment["subtype"] for segment in case["overture"]],
        }
    )
    return roads, segments


def _link(pairs, case):
    roads, segments = _networks(case)
    return pick_links(pairs, FLOOR, roads=roads, segments=segments)


@pytest.mark.parametrize("case", _cases("pair"))
def test_pair(case, model):
    """A pair matches when its probability reaches the floor."""
    (way,), (segment,) = case["osm"], case["overture"]
    pair = _score([_pair_row(way, segment)], model).iloc[0]
    probability = pair["probability"]
    expected = case["expected"]
    if segment["subtype"] == ROAD_SUBTYPE and pd.isna(probability):
        raise RuntimeError("a road pair must be scored")  # broken, not a change of state
    if expected["verdict"] == "no_match":
        assert not probability >= FLOOR, f"scored {probability:.3f}: {case['why']} {ACCEPT}"
        return
    assert probability >= FLOOR, f"scored {probability:.3f}: {case['why']} {ACCEPT}"
    low, high = expected["stretch"]["segment_fraction"]
    start, end = sorted((pair["base_start"], pair["base_end"]))
    covered = max(0.0, min(end, high) - max(start, low)) / max(high - low, 1e-9)
    assert covered >= MIN_STRETCH_COVERED, f"overlap {start:.3f}-{end:.3f} of the segment. {ACCEPT}"


@pytest.mark.parametrize("case", _cases("scene"))
def test_scene(case, model):
    """Pick links among every nearby pair; each focus way gets its must links, no must-not."""
    ways, segments = case["osm"], case["overture"]
    way_lines, segment_lines = project_area_to_metres(_lines(ways), _lines(segments))
    near = shapely.STRtree(segment_lines).query(
        way_lines, predicate="dwithin", distance=CANDIDATE_RADIUS_M
    )
    pairs = _score([_pair_row(ways[i], segments[j]) for i, j in near.T], model)
    links = _link(pairs, case)
    wrong = {}
    for way, expected in case["expected"].items():
        picked = set(links.loc[links["id"] == way, "base_id"])
        missing = sorted(set(expected["must"]) - picked)
        extra = sorted(set(expected["must_not"]) & picked)
        if missing or extra:
            wrong[way] = {"missing": missing, "must_not_picked": extra}
    assert not wrong, f"{wrong}: {case['why']} {ACCEPT}"


OTHER_SUBTYPES = [
    pytest.param(case, id=case["id"])
    for case in CASES
    if case["kind"] == "pair" and case["overture"][0]["subtype"] != ROAD_SUBTYPE
]


@pytest.mark.parametrize("case", OTHER_SUBTYPES)
def test_never_links_a_road_to_rail_or_water(case, model):
    """Rail and water segments are dropped wherever segments enter the engine.

    The model alone can't tell a tram line from the street it runs in, so the engine relies
    on the segment's subtype.
    """
    (way,), (segment,) = case["osm"], case["overture"]
    pairs = _score([_pair_row(way, segment)], model)
    assert pairs[["probability", "start", "end"]].isna().all(axis=None)
    # Even with a probability from elsewhere, picking drops the segment, whether its subtype
    # comes with the pair or with the table of segments.
    pairs["probability"] = 1.0
    pairs[["start", "end", "base_start", "base_end"]] = [0.0, 1.0, 0.0, 1.0]
    assert pick_links(pairs, FLOOR).empty
    roads, segments = _networks(case)
    without = pairs.drop(columns="base_subtype")
    assert pick_links(without, FLOOR, roads=roads, segments=segments).empty
    assert not pick_links(without, FLOOR).empty, "the pair itself is linkable"


def test_the_set_is_whole():
    ids = [case["id"] for case in CASES]
    assert len(ids) == len(set(ids)) == 71
    assert set(KNOWN_FAILURES) <= set(ids), "known_failures.toml names a case that's gone"
    assert len(OTHER_SUBTYPES) == 11
    for case in CASES:
        lines = [*_lines(case["osm"]), *_lines(case["overture"])]
        assert all(line.geom_type == "LineString" for line in lines), case["id"]
        if case["kind"] == "pair":
            assert case["expected"]["verdict"] in ("match", "no_match"), case["id"]
            if case["expected"]["verdict"] == "match":
                assert len(case["expected"]["stretch"]["segment_fraction"]) == 2, case["id"]
        if case["kind"] == "scene":
            known = {segment["id"] for segment in case["overture"]}
            for way, expected in case["expected"].items():
                assert way in {w["id"] for w in case["osm"]}, (case["id"], way)
                assert set(expected["must"]) | set(expected["must_not"]) <= known, case["id"]
                assert not set(expected["must"]) & set(expected["must_not"]), case["id"]
    assert FLOOR == 0.5
