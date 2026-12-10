"""Source-specific derived columns, applied at fetch time before conforming.

Some sources have no single stable id column or no class column, but carry enough
structured attributes to build them. A dataset names its derivation in
``fetch.derive``; the function adds columns that ``fetch.id_column`` and
``fetch.class_column`` can then point at like any source column, so the class
decision itself stays in the dataset YAML's ``class_mapping``. A derivation may also
drop rows it can't give an id (e.g. rows without geometry), and must raise rather
than build ids from codes it doesn't recognise.

A derivation runs on the whole source file after it has been reprojected to
EPSG:4326 and before the bbox filter and ``fetch.exclude``, so the ids it builds
don't depend on the bbox or on which rows a config later drops.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import geopandas as gpd
import pandas as pd
import shapely

# --- jp_sapporo_roads: Sapporo City 認定路線網図 (certified road network) -----------------

#: Column names in the City of Sapporo shapefile.
SAPPORO_ROUTE_TYPE = "路線区分"  # 2 = prefectural road (道道), 3 = city road (市道)
SAPPORO_WARD = "区コード"  # "00" for prefectural roads and routes spanning wards
SAPPORO_ROUTE_NUMBER = "路線番号"
SAPPORO_ROUTE_NAME = "路線名"
SAPPORO_WIDTH_MIN = "幅員最小"  # legal road width (right of way), metres

#: Code formats; anything else raises, because the ids are built from them.
SAPPORO_CODE_PATTERNS = {
    SAPPORO_ROUTE_TYPE: re.compile(r"^\d$"),
    SAPPORO_WARD: re.compile(r"^\d{2}$"),
    SAPPORO_ROUTE_NUMBER: re.compile(r"^\d{5}$"),
}

#: The certified kind is stated by the end of the route name. Matching the suffix,
#: not a substring, keeps e.g. 上野幌自転車道横１号線 ("the road beside the cycle
#: road", an ordinary street) out of the cycle roads.
_SHARED_PATH_NAME = re.compile(r"自歩道[0-9０-９]*(号)?線$")
_CYCLE_ROAD_NAME = re.compile(r"自転車(道|通)[0-9０-９]*(号)?線$")
_PEDESTRIAN_ROAD_NAME = re.compile(r"歩道(橋)?[0-9０-９]*(号)?線$")

#: Columns the derivation adds.
SAPPORO_ID_COLUMN = "_route_part_id"
SAPPORO_KIND_COLUMN = "_road_kind"

#: A city road whose narrowest legal width is at least this is an arterial
#: (``city_wide``). Right-of-way width includes sidewalks and medians, so it only
#: separates wide arterials from local streets, not finer classes.
SAPPORO_WIDE_CITY_ROAD_MIN_WIDTH_M = 20.0


def _sapporo_kind(route_type: str, name: str, width_min: float) -> str:
    """The road kind of one certified route, from its type, name suffix and width.

    The route name is an administrative name whose prefix or suffix states the
    certified kind: 主要道道 / 一般道道 (major / general prefectural road),
    主要市道 (major city road), …自転車道線 / …自転車通線 (cycle road), …歩道線,
    …歩道N号線, …歩道橋線 (pedestrian road), …自歩道線 (shared cycle and pedestrian
    road).
    """
    if _SHARED_PATH_NAME.search(name):
        return "shared_path"
    if _CYCLE_ROAD_NAME.search(name):
        return "cycle_road"
    if route_type == "2":
        return "prefectural_major" if name.startswith("主要道道") else "prefectural_general"
    if route_type != "3":
        return "other"
    if _PEDESTRIAN_ROAD_NAME.search(name):
        return "pedestrian_road"
    if name.startswith("主要市道"):
        return "city_major"
    if pd.notna(width_min) and width_min >= SAPPORO_WIDE_CITY_ROAD_MIN_WIDTH_M:
        return "city_wide"
    return "city"


def _part_order_key(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Direction-independent sort key: bbox west edge, south edge, then normalized WKB."""
    bounds = gdf.geometry.bounds.round(7)
    return pd.DataFrame(
        {
            "minx": bounds["minx"],
            "miny": bounds["miny"],
            "maxx": bounds["maxx"],
            "maxy": bounds["maxy"],
            "wkb": shapely.to_wkb(shapely.normalize(gdf.geometry.to_numpy()), hex=True),
        },
        index=gdf.index,
    )


def derive_jp_sapporo_roads(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add a stable route-part id and a road kind to the Sapporo certified road network.

    The id is ``<路線区分>-<区コード>-<路線番号>-<part>``, e.g. ``3-20-03775-2``. Route
    type, ward and number identify a certified route; 33 routes (71 lines) in the
    2025-09 release are drawn as several lines, so each line gets a 1-based part
    number. Parts are numbered by their bounding box: west edge, then south edge (then
    the rest of the box and the geometry, to break exact ties), which doesn't depend
    on row order or on the direction a line is drawn in. Rows without geometry are dropped first so they
    never take a part number. Codes that aren't the expected zero-padded digit strings
    raise ``ValueError`` (an int-typed read would drop the leading zeros and change
    every id). A route that is redrawn into a different number of
    parts can renumber its parts; nothing else does.
    """
    geoms = gdf.geometry.to_numpy()
    gdf = gdf[~(shapely.is_missing(geoms) | shapely.is_empty(geoms))].copy()
    if gdf.empty:
        gdf[SAPPORO_ID_COLUMN] = pd.Series(dtype=str)
        gdf[SAPPORO_KIND_COLUMN] = pd.Series(dtype=str)
        return gdf

    def _code(column: str) -> pd.Series:
        values = gdf[column]
        codes = values.where(values.notna(), "").astype(str).str.strip()
        bad = ~codes.str.match(SAPPORO_CODE_PATTERNS[column])
        if bad.any():
            examples = sorted(set(values[bad].astype(str)))[:5]
            raise ValueError(
                f"{column}: {int(bad.sum())} rows have codes that don't match "
                f"{SAPPORO_CODE_PATTERNS[column].pattern} (e.g. {examples}); the ids are "
                "built from these codes, so the source format must be checked first"
            )
        return codes

    route_type = _code(SAPPORO_ROUTE_TYPE)
    route_key = route_type + "-" + _code(SAPPORO_WARD) + "-" + _code(SAPPORO_ROUTE_NUMBER)

    order = _part_order_key(gdf)
    order["route_key"] = route_key
    order = order.sort_values(["route_key", "minx", "miny", "maxx", "maxy", "wkb"], kind="stable")
    part = order.groupby("route_key", sort=False).cumcount() + 1
    gdf[SAPPORO_ID_COLUMN] = route_key + "-" + part.reindex(gdf.index).astype(str)

    names = gdf[SAPPORO_ROUTE_NAME].fillna("").astype(str)
    widths = pd.to_numeric(gdf[SAPPORO_WIDTH_MIN], errors="coerce")
    gdf[SAPPORO_KIND_COLUMN] = [
        _sapporo_kind(t, n, w) for t, n, w in zip(route_type, names, widths, strict=True)
    ]
    return gdf


DERIVATIONS: dict[str, Callable[[gpd.GeoDataFrame], gpd.GeoDataFrame]] = {
    "jp_sapporo_roads": derive_jp_sapporo_roads,
}


def apply_derivation(gdf: gpd.GeoDataFrame, name: str) -> gpd.GeoDataFrame:
    """Run the derivation ``name`` (``fetch.derive``) on a source frame."""
    try:
        derive = DERIVATIONS[name]
    except KeyError:
        raise ValueError(
            f"Unknown fetch.derive {name!r}; known derivations: {sorted(DERIVATIONS)}"
        ) from None
    return derive(gdf)
