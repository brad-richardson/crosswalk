"""Shared pieces of the physical-feature study: OSM tag parsing, physical deltas, exclusions.

Physical features reuse ``crosswalk.features.physical.compute_physical_pair_features`` (the
alignment-aware code of the July experiment) and keep only its primitives: no composite and
no ``physical_comparable_count``.
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np
import shapely
from pyproj import Geod

from crosswalk.features.physical import compute_physical_pair_features
from crosswalk.fetch.overture import parse_level_rules_lr, parse_road_flags_lr

HERE = Path(__file__).parent

#: Arm C: the four alignment-aware deltas.
PHYS_DELTAS = (
    "bridge_fraction_delta",
    "tunnel_fraction_delta",
    "vertical_nonzero_fraction_delta",
    "vertical_sign_delta",
)
#: Arm C+: the deltas and the two positive-agreement fractions.
PHYS_ALL = (*PHYS_DELTAS, "physical_flag_positive_match", "vertical_positive_match")

OSM_DOMAINS = ("is_bridge", "is_tunnel")

#: The seven feature-study holdout regions (crosswalk.evaluation.holdout), city centres.
HOLDOUT_CITIES = {
    "berlin": (13.40, 52.52),
    "tokyo": (139.69, 35.69),
    "bogota": (-74.07, 4.71),
    "seattle": (-122.33, 47.61),
    "geneva": (6.14, 46.20),
    "frisco": (-96.82, 33.15),
    "nairobi": (36.82, -1.29),
}
HOLDOUT_KM, CASE_KM = 50.0, 10.0

#: Country -> the regions.toml vocabulary, for the drift examples' countries. Central Asia
#: has no labelled city, so its own group only ever holds OSM pairs.
COUNTRY_REGION = {
    **dict.fromkeys(["ae", "il", "jo", "sa", "ir"], "middle_east"),
    **dict.fromkeys(["ar", "bo", "br"], "south_america"),
    **dict.fromkeys(["at", "bg", "ch", "de", "fi", "it", "no", "pl", "pt", "tr", "fr"], "europe"),
    **dict.fromkeys(["au", "nz"], "oceania"),
    **dict.fromkeys(["bd", "in"], "south_asia"),
    **dict.fromkeys(["ca", "us", "mx", "gt", "sv"], "north_america"),
    **dict.fromkeys(["cd", "dz", "gh", "gn", "mg", "mz", "sn", "za", "ng"], "africa"),
    **dict.fromkeys(["cn", "kr", "jp", "tw"], "east_asia"),
    **dict.fromkeys(["ph", "th", "vn", "my"], "southeast_asia"),
    "kz": "central_asia",
}

_GEOD = Geod(ellps="WGS84")


def load_case_points(cases_dir: str | Path) -> np.ndarray:
    """(lon, lat) of every critical case: used only to keep pairs away from them."""
    cases = [
        c
        for f in sorted(glob.glob(f"{cases_dir}/*.json"))
        for c in json.loads(Path(f).read_text())["cases"]
    ]
    return np.array([(c["lon"], c["lat"]) for c in cases])


def excluded(lon: np.ndarray, lat: np.ndarray, case_points: np.ndarray) -> np.ndarray:
    """True where a point is within 50 km of a holdout city or 10 km of a critical case."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    out = np.zeros(len(lon), bool)
    for pts, km in ((np.array(list(HOLDOUT_CITIES.values())), HOLDOUT_KM), (case_points, CASE_KM)):
        for x, y in pts:
            d = _GEOD.inv(lon, lat, np.full_like(lon, x), np.full_like(lat, y))[2] / 1000
            out |= d < km
    return out


def _truthy(value) -> bool:
    return (
        value is not None
        and not (isinstance(value, float) and math.isnan(value))
        and str(value).strip().lower() not in ("", "no", "false", "0")
    )


def osm_flags_lr(bridge, tunnel) -> list[dict]:
    """An OSM way's bridge/tunnel state as whole-way flag rules.

    An absent tag is a known "not a bridge/tunnel" (OSM convention), so the rule always covers
    the whole way. ``tunnel=building_passage`` counts as a tunnel, as any non-"no" value does.
    """
    flags = []
    if _truthy(bridge):
        flags.append("is_bridge")
    if _truthy(tunnel):
        flags.append("is_tunnel")
    return [{"between": [0.0, 1.0], "value": flags}]


def osm_layer(layer) -> int:
    """OSM ``layer`` as an integer; absent or unparseable means 0 (OSM convention)."""
    if layer is None or (isinstance(layer, float) and math.isnan(layer)):
        return 0
    try:
        return int(round(float(str(layer).split(";")[0].strip())))
    except ValueError:
        return 0


def osm_level_lr(layer) -> list[dict]:
    return [{"between": [0.0, 1.0], "value": osm_layer(layer)}]


def overture_flags_lr(road_flags) -> list[dict]:
    """Overture road_flags as gap-filled rules (no flag = known not set)."""
    rules = parse_road_flags_lr(_aslist(road_flags)).to_dict_list()
    return [{**r, "value": sorted(r["value"])} for r in rules]


def overture_level_lr(level_rules) -> list[dict]:
    """Overture level_rules as gap-filled rules (no rule = level 0)."""
    return parse_level_rules_lr(_aslist(level_rules)).to_dict_list()


def _aslist(value):
    if value is None:
        return None
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return [
            {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()}
            if isinstance(r, dict)
            else r
            for r in value
        ]
    return value


def physical_features(
    ref_flags, ref_level, tgt_flags, tgt_level, ref_s, ref_e, tgt_s, tgt_e, target_domains
) -> dict[str, float]:
    """The six primitives of ``compute_physical_pair_features``, clipped to the alignment."""
    if any(v is None or not np.isfinite(v) for v in (ref_s, ref_e, tgt_s, tgt_e)):
        return dict.fromkeys(PHYS_ALL, np.nan)
    f = compute_physical_pair_features(
        ref_level_lr=ref_level,
        target_level_lr=tgt_level,
        ref_road_flags_lr=ref_flags,
        target_road_flags_lr=tgt_flags,
        ref_start_frac=ref_s,
        ref_end_frac=ref_e,
        target_start_frac=tgt_s,
        target_end_frac=tgt_e,
        target_flag_domains=target_domains,
    )
    return {k: f[k] for k in PHYS_ALL}


def stacked(row) -> bool:
    """A pair whose bridge, tunnel or vertical state differs over most of the overlap."""
    vals = [row.get(k, np.nan) for k in PHYS_DELTAS]
    return any(np.isfinite(v) and v >= 0.5 for v in vals)


def lonlat_of(wkb_metres: np.ndarray, epsg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint of each UTM line, in longitude and latitude."""
    from pyproj import Transformer

    g = shapely.from_wkb(wkb_metres)
    pt = shapely.line_interpolate_point(g, 0.5, normalized=True)
    x, y = shapely.get_x(pt), shapely.get_y(pt)
    lon, lat = np.full(len(g), np.nan), np.full(len(g), np.nan)
    for e in np.unique(epsg):
        m = epsg == e
        lon[m], lat[m] = Transformer.from_crs(int(e), 4326, always_xy=True).transform(x[m], y[m])
    return lon, lat
