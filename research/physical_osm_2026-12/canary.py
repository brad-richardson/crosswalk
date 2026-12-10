"""The critical cases as an evaluation readout only (never training, tuning or selection).

Rebuilds the critical-case test's pairs (tests/critical on branch tests/critical-cases):
pair cases are one way and one segment; scene cases pair every way with every segment
within 30 m, score, and pick links with both networks. Rail and water segments are left out
before scoring (the engine drops them by subtype; the 11 rail/water pair cases don't depend
on the model and are reported apart).
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from common import (
    OSM_DOMAINS,
    PHYS_ALL,
    osm_flags_lr,
    osm_level_lr,
    overture_flags_lr,
    overture_level_lr,
    physical_features,
)
from crosswalk_engine.contract import FEATURE_NAMES
from crosswalk_engine.features import Roads, compute_features
from crosswalk_engine.links import pick_links
from crosswalk_engine.projection import project_area_to_metres, project_pairs_to_metres

FLOOR, RADIUS_M, MIN_STRETCH = 0.5, 30.0, 0.8


def load_cases(cases_dir):
    return [
        c
        for f in sorted(glob.glob(f"{cases_dir}/*.json"))
        for c in json.loads(Path(f).read_text())["cases"]
    ]


def osm_class(tags):
    h = tags.get("highway")
    c, s = h, None
    if h and h.endswith("_link"):
        c, s = h.removesuffix("_link"), "link"
    if h == "road":
        c = "unknown"
    if h == "footway" and tags.get("footway") in ("sidewalk", "crossing"):
        s = {"sidewalk": "sidewalk", "crossing": "crosswalk"}[tags["footway"]]
    if h == "service" and tags.get("service") in ("parking_aisle", "driveway", "alley"):
        s = tags["service"]
    return c, s


def osm_oneway(tags):
    v = tags.get("oneway")
    if v in ("yes", "true", "1"):
        return "forward"
    if v == "-1":
        return "backward"
    implied = (
        tags.get("junction") in ("roundabout", "circular") or tags.get("highway") == "motorway"
    )
    return "forward" if v is None and implied else None


def _seg_flags(seg):
    return [
        {"values": [flag], "between": r.get("between")}
        for flag, ranges in (seg.get("flags") or {}).items()
        for r in ranges
    ]


def pair_row(case, way, seg):
    c, s = osm_class(way["tags"])
    t = way["tags"]
    return {
        "case": case["id"],
        "id": way["id"],
        "base_id": seg["id"],
        "geometry": bytes.fromhex(way["wkb_hex"]),
        "base_geometry": bytes.fromhex(seg["wkb_hex"]),
        "names": t.get("name"),
        "base_names": seg["names"],
        "class": c,
        "base_class": seg["class"],
        "subclass": s,
        "base_subclass": seg["subclass"],
        "base_subtype": seg["subtype"],
        "oneway": osm_oneway(t),
        "base_oneway": seg["oneway"],
        "tgt_flags_lr": osm_flags_lr(t.get("bridge"), t.get("tunnel")),
        "tgt_level_lr": osm_level_lr(t.get("layer")),
        "ref_flags_lr": overture_flags_lr(_seg_flags(seg)),
        "ref_level_lr": overture_level_lr(seg.get("level_rules") or None),
    }


def build_pairs(cases):
    """All road pairs the test would score, with engine features and physical primitives."""
    rows = []
    for case in cases:
        if case["kind"] == "pair":
            (way,), (seg,) = case["osm"], case["overture"]
            if seg["subtype"] == "road":
                rows.append(pair_row(case, way, seg))
            continue
        segs = [s for s in case["overture"] if s["subtype"] == "road"]
        wl = shapely.from_wkb([bytes.fromhex(w["wkb_hex"]) for w in case["osm"]])
        sl = shapely.from_wkb([bytes.fromhex(s["wkb_hex"]) for s in segs])
        wm, sm = project_area_to_metres(wl, sl)
        near = shapely.STRtree(sm).query(wm, predicate="dwithin", distance=RADIUS_M)
        rows += [pair_row(case, case["osm"][i], segs[j]) for i, j in near.T]
    P = pd.DataFrame(rows)
    tl = shapely.from_wkb(P.geometry.to_numpy())
    rl = shapely.from_wkb(P.base_geometry.to_numpy())
    rl, tl = project_pairs_to_metres(rl, tl)
    res = compute_features(
        Roads(rl, list(P.base_names), list(P.base_class), list(P.base_subclass)),
        Roads(tl, list(P.names), list(P["class"]), list(P.subclass)),
    )
    P[list(FEATURE_NAMES)] = res.matrix
    ov = np.full((len(P), 4), np.nan)
    for i, a in enumerate(res.alignments):
        if a is not None:
            ov[i] = (
                a.dataset_start_frac,
                a.dataset_end_frac,
                a.overture_start_frac,
                a.overture_end_frac,
            )
    P[["start", "end", "base_start", "base_end"]] = ov
    phys = [
        physical_features(
            r.ref_flags_lr,
            r.ref_level_lr,
            r.tgt_flags_lr,
            r.tgt_level_lr,
            r.base_start,
            r.base_end,
            r.start,
            r.end,
            OSM_DOMAINS,
        )
        for r in P.itertuples()
    ]
    P[list(PHYS_ALL)] = pd.DataFrame(phys)[list(PHYS_ALL)].to_numpy()
    return P


def evaluate(cases, P, probability):
    """Pass/fail per road case for one set of calibrated probabilities (aligned with P)."""
    P = P.assign(probability=np.asarray(probability, float))
    out = {}
    for case in cases:
        sub = P[P.case == case["id"]]
        if case["kind"] == "pair":
            if case["overture"][0]["subtype"] != "road":
                continue
            r = sub.iloc[0]
            p = r.probability
            if case["expected"]["verdict"] == "no_match":
                out[case["id"]] = (bool(not p >= FLOOR), float(p))
            else:
                lo, hi = case["expected"]["stretch"]["segment_fraction"]
                s, e = sorted((r.base_start, r.base_end))
                cov = max(0.0, min(e, hi) - max(s, lo)) / max(hi - lo, 1e-9)
                out[case["id"]] = (bool(p >= FLOOR and cov >= MIN_STRETCH), float(p))
            continue
        roads = pd.DataFrame(
            {
                "id": [w["id"] for w in case["osm"]],
                "geometry": [bytes.fromhex(w["wkb_hex"]) for w in case["osm"]],
                "class": [osm_class(w["tags"])[0] for w in case["osm"]],
            }
        )
        segs = [s for s in case["overture"] if s["subtype"] == "road"]
        segments = pd.DataFrame(
            {
                "id": [s["id"] for s in segs],
                "geometry": [bytes.fromhex(s["wkb_hex"]) for s in segs],
                "class": [s["class"] for s in segs],
            }
        )
        cols = [
            "id",
            "base_id",
            "geometry",
            "base_geometry",
            "class",
            "base_class",
            "oneway",
            "base_oneway",
            "probability",
            "start",
            "end",
            "base_start",
            "base_end",
        ]
        links = pick_links(sub[cols].reset_index(drop=True), FLOOR, roads=roads, segments=segments)
        ok = True
        for way, exp in case["expected"].items():
            picked = set(links.loc[links["id"] == way, "base_id"])
            if set(exp["must"]) - picked or set(exp["must_not"]) & picked:
                ok = False
        out[case["id"]] = (ok, float("nan"))
    return out
