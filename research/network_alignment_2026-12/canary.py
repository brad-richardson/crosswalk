"""The canary cases (tests/critical) as a readout only: never trained, tuned or selected on.

``build`` rebuilds the test's pairs (pair cases: one way and one segment; scenes: every way
with every road segment within 30 m) in one projection per case, aligns each way to its
candidates' network, and computes the engine features with today's alignment (e0), the
path's stretch (n1) and the sliced target (ns). ``evaluate`` applies the test's rules to
any probabilities: a pair case passes on the floor (and the 80% stretch rule for matches);
a scene runs ``pick_links`` with both networks and checks every must / must-not link.
Rail and water pair cases are decided by subtype, not the model, and are left out.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from crosswalk_engine.alignment import AlignmentResult, create_subline
from crosswalk_engine.contract import FEATURE_NAMES, ROAD_SUBTYPE
from crosswalk_engine.features import Roads, compute_features
from crosswalk_engine.links import pick_links
from crosswalk_engine.projection import project_area_to_metres
from netalign import Params, align_to_network, compute_features_with, to_alignment

FLOOR, RADIUS_M, MIN_STRETCH = 0.5, 30.0, 0.8
FEATS = list(FEATURE_NAMES)


def load_cases(cases_dir: Path):
    return [c for f in sorted(cases_dir.glob("*.json")) for c in json.loads(f.read_text())["cases"]]


def _osm_class(tags):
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


def _osm_oneway(tags):
    v = tags.get("oneway")
    if v in ("yes", "true", "1"):
        return "forward"
    if v == "-1":
        return "backward"
    implied = (
        tags.get("junction") in ("roundabout", "circular") or tags.get("highway") == "motorway"
    )
    return "forward" if v is None and implied else None


def _lines(records):
    return shapely.from_wkb([bytes.fromhex(r["wkb_hex"]) for r in records])


def build(cases, params=Params()) -> pd.DataFrame:
    rows = []
    for case in cases:
        if case["kind"] == "pair" and case["overture"][0]["subtype"] != ROAD_SUBTYPE:
            continue
        ways = case["osm"]
        segs = [s for s in case["overture"] if s["subtype"] == ROAD_SUBTYPE]
        wm, sm = project_area_to_metres(_lines(ways), _lines(segs))
        if case["kind"] == "pair":
            near = np.array([[0], [0]])
        else:
            near = shapely.STRtree(sm).query(wm, predicate="dwithin", distance=RADIUS_M)
        for i in np.unique(near[0]):
            cand = near[1][near[0] == i]
            res = align_to_network(wm[i], list(sm[cand]), params)
            tags = ways[i]["tags"]
            c, s = _osm_class(tags)
            for k, j in enumerate(cand):
                st = res.stretches.get(k)
                seg = segs[j]
                rows.append(
                    {
                        "case": case["id"], "kind": case["kind"], "id": ways[i]["id"],
                        "base_id": seg["id"], "geometry": bytes.fromhex(ways[i]["wkb_hex"]),
                        "base_geometry": bytes.fromhex(seg["wkb_hex"]),
                        "t_m": wm[i], "s_m": sm[j], "names": tags.get("name"),
                        "base_names": seg["names"], "class": c, "base_class": seg["class"],
                        "subclass": s, "base_subclass": seg["subclass"],
                        "base_subtype": seg["subtype"], "oneway": _osm_oneway(tags),
                        "base_oneway": seg["oneway"], "on_path": st is not None,
                        "_align": None if st is None else to_alignment(st, wm[i].length, sm[j].length),
                    }
                )  # fmt: skip
    P = pd.DataFrame(rows)
    ref = Roads(list(P.s_m), list(P.base_names), list(P.base_class), list(P.base_subclass))
    tgt = Roads(list(P.t_m), list(P.names), list(P["class"]), list(P.subclass))
    out = {"e0": compute_features(ref, tgt), "n1": compute_features_with(ref, tgt, list(P._align))}
    pieces, over = list(P.t_m), []
    for k, a in enumerate(P._align):
        if a is None or (a.dataset_end_frac - a.dataset_start_frac) * pieces[k].length < 0.5:
            over.append(a)
            continue
        pieces[k] = create_subline(pieces[k], a.dataset_start_frac, a.dataset_end_frac)
        over.append(
            AlignmentResult(a.overture_start_frac, a.overture_end_frac, 0.0, 1.0, a.is_reversed)
        )
    out["ns"] = compute_features_with(
        ref, Roads(pieces, tgt.names, tgt.classes, tgt.subclasses), over
    )
    cols = {}
    for name, res in out.items():
        cols |= {f"{name}_{f}": res.matrix[:, k] for k, f in enumerate(FEATS)}
        # Overlaps on the whole lines (the sliced variant reports the path's stretch).
        al = out["n1"].alignments if name == "ns" else res.alignments
        ov = np.array(
            [
                (a.dataset_start_frac, a.dataset_end_frac, a.overture_start_frac,
                 a.overture_end_frac) if a is not None else (np.nan,) * 4
                for a in al
            ]
        )  # fmt: skip
        for k, c in enumerate(("start", "end", "base_start", "base_end")):
            cols[f"{name}_{c}"] = ov[:, k]
        cols[f"{name}_is_reversed"] = [a.is_reversed if a is not None else None for a in al]
    P = pd.concat([P, pd.DataFrame(cols, index=P.index)], axis=1)
    return P.drop(columns=["t_m", "s_m", "_align"])


def _networks(case):
    roads = pd.DataFrame(
        {
            "id": [w["id"] for w in case["osm"]],
            "geometry": [bytes.fromhex(w["wkb_hex"]) for w in case["osm"]],
            "class": [_osm_class(w["tags"])[0] for w in case["osm"]],
        }
    )
    segments = pd.DataFrame(
        {
            "id": [s["id"] for s in case["overture"]],
            "geometry": [bytes.fromhex(s["wkb_hex"]) for s in case["overture"]],
            "class": [s["class"] for s in case["overture"]],
            "subtype": [s["subtype"] for s in case["overture"]],
        }
    )
    return roads, segments


def evaluate(cases, P: pd.DataFrame, prob: np.ndarray, arm: str) -> dict[str, bool]:
    """Pass (True) or fail per road case, for probabilities ``prob`` (rows of P)."""
    P = P.assign(
        probability=prob,
        **{c: P[f"{arm}_{c}"] for c in ("start", "end", "base_start", "base_end", "is_reversed")},
    )
    out = {}
    for case in cases:
        rows = P[P.case == case["id"]]
        if rows.empty:
            continue
        if case["kind"] == "pair":
            r = rows.iloc[0]
            if case["expected"]["verdict"] == "no_match":
                out[case["id"]] = not r.probability >= FLOOR
                continue
            low, high = case["expected"]["stretch"]["segment_fraction"]
            s, e = sorted((r.base_start, r.base_end))
            cov = max(0.0, min(e, high) - max(s, low)) / max(high - low, 1e-9)
            out[case["id"]] = bool(r.probability >= FLOOR and cov >= MIN_STRETCH)
            continue
        roads, segments = _networks(case)
        scored = rows[["id", "base_id", "geometry", "base_geometry", "base_subtype", "oneway",
                       "base_oneway", "probability", "start", "end", "base_start", "base_end",
                       "is_reversed"]].reset_index(drop=True)  # fmt: skip
        scored["is_reversed"] = scored.is_reversed.astype("boolean")
        links = pick_links(scored, FLOOR, roads=roads, segments=segments)
        ok = True
        for way, exp in case["expected"].items():
            picked = set(links.loc[links["id"] == way, "base_id"])
            if set(exp["must"]) - picked or set(exp["must_not"]) & picked:
                ok = False
        out[case["id"]] = ok
    return out


if __name__ == "__main__":
    import sys

    # Usage: canary.py <cases dir (tests/critical/cases)> <out parquet>
    build(load_cases(Path(sys.argv[1]))).to_parquet(sys.argv[2])
