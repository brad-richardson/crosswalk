"""The canary cases: hand-picked situations that show when the engine's behaviour changes.

Every case is real OSM and Overture geometry, with an answer the repo owner confirmed. Each
case's state today (right, or a recorded known failure) is pinned, so any change in either
direction fails until it is accepted. The set is never used for training or tuning. See
README.md in this folder.
"""

import gzip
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
# Each pair case's surrounding network (README.md), stored apart from the cases because of its
# size, becomes the case's "context".
CONTEXTS = {
    case_id: context
    for path in sorted((HERE / "context").glob("*.json.gz"))
    for case_id, context in json.loads(gzip.decompress(path.read_bytes()))["cases"].items()
}
for _case in CASES:
    if _case["id"] in CONTEXTS:
        _case["context"] = CONTEXTS[_case["id"]]
_RECORDED = tomllib.loads((HERE / "known_failures.toml").read_text(encoding="utf-8"))
# A pair in its context is its own canary, recorded in the file's [in_context] table.
KNOWN_IN_CONTEXT = _RECORDED.get("in_context", {})
# A stacked pair's score alone is a canary too, in the [stacked_score] table.
KNOWN_STACKED_SCORE = _RECORDED.get("stacked_score", {})
KNOWN_FAILURES = {
    case: reason
    for case, reason in _RECORDED.items()
    if case not in ("in_context", "stacked_score")
}

# How to accept a change of state, shown with every failure.
ACCEPT = (
    "Canary changed state. If the change is intended, record the case's new state in "
    "tests/critical/known_failures.toml (add, update or remove its line, with a one-line "
    "reason; test_pair_in_context's go in its [in_context] table, test_stacked_pair_score's in "
    "[stacked_score]) in a reviewed PR. Changing its expected answer needs the repo owner."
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


def _cases(kind, known=KNOWN_FAILURES):
    return [
        pytest.param(
            case,
            id=case["id"],
            marks=[
                pytest.mark.xfail(
                    strict=True,
                    raises=AssertionError,
                    reason=f"recorded as failing: {known[case['id']]}. {ACCEPT}",
                )
            ]
            if case["id"] in known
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
    pairs["physical_conflict"] = scored["physical_conflict"].to_numpy()  # pick_links' rule 0
    return pairs


def _lines(records):
    return shapely.from_wkb([bytes.fromhex(record["wkb_hex"]) for record in records])


def _networks(ways, segments):
    """Ways and segments as ``pick_links`` takes them."""
    roads = pd.DataFrame(
        {
            "id": [way["id"] for way in ways],
            "geometry": [bytes.fromhex(way["wkb_hex"]) for way in ways],
            "class": [_osm_class(way["tags"])[0] for way in ways],
        }
    )
    segments = pd.DataFrame(
        {
            "id": [segment["id"] for segment in segments],
            "geometry": [bytes.fromhex(segment["wkb_hex"]) for segment in segments],
            "class": [segment["class"] for segment in segments],
            "subtype": [segment["subtype"] for segment in segments],
        }
    )
    return roads, segments


def _pick_in_area(ways, segments, model, always=()):
    """Pair every way with every segment within the candidate radius, score, pick links.

    ``always`` adds (way, segment) positions that are paired whatever their distance.
    """
    way_lines, segment_lines = project_area_to_metres(_lines(ways), _lines(segments))
    near = shapely.STRtree(segment_lines).query(
        way_lines, predicate="dwithin", distance=CANDIDATE_RADIUS_M
    )
    candidates = dict.fromkeys([*map(tuple, near.T.tolist()), *always])
    pairs = _score([_pair_row(ways[i], segments[j]) for i, j in candidates], model)
    road_table, segment_table = _networks(ways, segments)
    return pick_links(pairs, FLOOR, roads=road_table, segments=segment_table)


@pytest.mark.parametrize("case", _cases("pair"))
def test_pair(case, model):
    """A pair matches when its probability reaches the floor and it isn't stacked.

    That is what ``pick_links`` would link by default: a ``physical_conflict`` pair (rule 0) is
    never linked, whatever its probability.
    """
    (way,), (segment,) = case["osm"], case["overture"]
    pair = _score([_pair_row(way, segment)], model).iloc[0]
    probability = pair["probability"]
    expected = case["expected"]
    if segment["subtype"] == ROAD_SUBTYPE and pd.isna(probability):
        raise RuntimeError("a road pair must be scored")  # broken, not a change of state
    stacked = bool(pd.notna(pair["physical_conflict"]) and pair["physical_conflict"])
    scored = f"scored {probability:.3f}{', stacked' if stacked else ''}"
    if expected["verdict"] == "no_match":
        assert stacked or not probability >= FLOOR, f"{scored}: {case['why']} {ACCEPT}"
        return
    assert not stacked and probability >= FLOOR, f"{scored}: {case['why']} {ACCEPT}"
    covered = _stretch_covered(case, [(pair["base_start"], pair["base_end"])])
    assert covered >= MIN_STRETCH_COVERED, f"overlap {covered:.2f} of the stretch. {ACCEPT}"


@pytest.mark.parametrize("case", _cases("pair", KNOWN_STACKED_SCORE))
def test_stacked_pair_score(case, model):
    """A stacked pair's probability alone: the model's own verdict, before ``pick_links``' rule 0.

    ``test_pair`` counts a ``physical_conflict`` pair as no match whatever it scores, so this
    keeps the model measured on stacked roads: a refit that moves one across the floor changes
    state here. Whether a pair is flagged depends on its lines and tags, not on the model; for
    a pair that isn't, ``test_pair`` already checks the score, so this skips it.
    """
    (way,), (segment,) = case["osm"], case["overture"]
    pair = _score([_pair_row(way, segment)], model).iloc[0]
    if not (pd.notna(pair["physical_conflict"]) and pair["physical_conflict"]):
        pytest.skip("not stacked: test_pair checks its score")
    probability = pair["probability"]
    scored = f"scored {probability:.3f}, stacked"
    if case["expected"]["verdict"] == "no_match":
        assert not probability >= FLOOR, f"{scored}: {case['why']} {ACCEPT}"
    else:
        assert probability >= FLOOR, f"{scored}: {case['why']} {ACCEPT}"


def _stretch_covered(case, spans):
    """How much of a match's ``expected.stretch`` the segment spans cover, from 0 to 1."""
    low, high = case["expected"]["stretch"]["segment_fraction"]
    edges = sorted((max(min(a, b), low), min(max(a, b), high)) for a, b in spans)
    covered, reached = 0.0, low
    for start, end in edges:
        covered += max(0.0, end - max(start, reached))
        reached = max(reached, end)
    return covered / max(high - low, 1e-9)


@pytest.mark.parametrize("case", _cases("pair", KNOWN_IN_CONTEXT))
def test_pair_in_context(case, model):
    """The pair's verdict holds when links are picked with its surrounding network.

    The way, the segment and every way and segment of the case's ``context`` (within its
    ``radius_m`` of the way) are paired as in a scene, and the case's own pair always.
    ``match``: the segment is linked to the way over at least 80% of ``expected.stretch``, as
    in ``test_pair``. ``no_match``: it isn't linked. Lines near the
    context's edge have only some of their candidates, so their own competition is partial.
    """
    (way,), (segment,) = case["osm"], case["overture"]
    ways = [way, *case["context"]["osm"]]
    segments = [segment, *case["context"]["overture"]]
    links = _pick_in_area(ways, segments, model, always=[(0, 0)])
    own = links[(links["id"] == way["id"]) & (links["base_id"] == segment["id"])]
    others = sorted(set(links.loc[links["id"] == way["id"], "base_id"]) - {segment["id"]})
    if case["expected"]["verdict"] == "no_match":
        assert own.empty, f"linked in context: {case['why']} {ACCEPT}"
        return
    assert not own.empty, f"not linked in context; the way got {others}: {case['why']} {ACCEPT}"
    covered = _stretch_covered(case, own[["base_start", "base_end"]].to_numpy().tolist())
    assert covered >= MIN_STRETCH_COVERED, (
        f"linked in context over {covered:.2f} of the stretch: {case['why']} {ACCEPT}"
    )


@pytest.mark.parametrize("case", _cases("scene"))
def test_scene(case, model):
    """Pick links among every nearby pair; each focus way gets its must links, no must-not."""
    links = _pick_in_area(case["osm"], case["overture"], model)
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
    roads, segments = _networks(case["osm"], case["overture"])
    without = pairs.drop(columns="base_subtype")
    assert pick_links(without, FLOOR, roads=roads, segments=segments).empty
    assert not pick_links(without, FLOOR).empty, "the pair itself is linkable"


def test_the_set_is_whole():
    ids = [case["id"] for case in CASES]
    assert len(ids) == len(set(ids)) == 71
    assert set(KNOWN_FAILURES) <= set(ids), "known_failures.toml names a case that's gone"
    pair_ids = {case["id"] for case in CASES if case["kind"] == "pair"}
    assert set(CONTEXTS) == pair_ids, "every pair case, and only pair cases, has a context"
    assert set(KNOWN_IN_CONTEXT) <= pair_ids, "[in_context] names a pair case that's gone"
    assert len(OTHER_SUBTYPES) == 11
    for case in CASES:
        lines = [*_lines(case["osm"]), *_lines(case["overture"])]
        assert all(line.geom_type == "LineString" for line in lines), case["id"]
        if case["kind"] == "pair":
            assert case["expected"]["verdict"] in ("match", "no_match"), case["id"]
            context = case["context"]
            assert context["radius_m"] > 0, case["id"]
            assert context["osm_extract"] and context["overture_release"], case["id"]
            context_lines = [*_lines(context["osm"]), *_lines(context["overture"])]
            assert all(line.geom_type == "LineString" for line in context_lines), case["id"]
            assert case["osm"][0]["id"] not in {way["id"] for way in context["osm"]}, case["id"]
            context_segments = {segment["id"] for segment in context["overture"]}
            assert case["overture"][0]["id"] not in context_segments, case["id"]
            if case["expected"]["verdict"] == "match":
                assert len(case["expected"]["stretch"]["segment_fraction"]) == 2, case["id"]
        if case["kind"] == "scene":
            known = {segment["id"] for segment in case["overture"]}
            for way, expected in case["expected"].items():
                assert way in {w["id"] for w in case["osm"]}, (case["id"], way)
                assert set(expected["must"]) | set(expected["must_not"]) <= known, case["id"]
                assert not set(expected["must"]) & set(expected["must_not"]), case["id"]
    assert FLOOR == 0.5
