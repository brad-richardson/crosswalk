"""Reading and checking the input files of ``crosswalk stitch``.

``stitch -r/-t`` and ``fetch-overture --clip-target`` read the user's own road
file. These helpers read it whatever the vector format, and check the columns
that matching reads before any scoring starts, so a wrong file fails in one
line instead of a traceback halfway through the run.
"""

from pathlib import Path

import geopandas as gpd
from loguru import logger

from ..config import CLASS_COLUMN, NAMES_COLUMN

# Every Parquet file starts (and ends) with these four bytes.
PARQUET_MAGIC = b"PAR1"


class InputFileError(ValueError):
    """An input file can't be read, or lacks a column that matching needs."""


PARQUET_SUFFIXES = {".parquet", ".geoparquet", ".parq"}


def is_parquet(path: Path) -> bool:
    """Return True for a Parquet file (by extension or first bytes) or dataset directory.

    A directory counts only if it holds ``*.parquet`` files (a partitioned
    dataset); others, such as a FileGDB (``roads.gdb``), are GDAL's to read.
    """
    if path.is_dir():
        return path.suffix.lower() != ".gdb" and any(path.rglob("*.parquet"))
    if path.suffix.lower() in PARQUET_SUFFIXES:
        return True
    with path.open("rb") as handle:
        return handle.read(len(PARQUET_MAGIC)) == PARQUET_MAGIC


def read_vector_file(path: Path) -> gpd.GeoDataFrame:
    """Read GeoParquet, or any vector file GDAL reads (shapefile, GeoPackage, GeoJSON).

    A ``.parquet`` file, or any file that starts with Parquet's magic bytes,
    is read as GeoParquet. Everything else goes to ``gpd.read_file`` (pyogrio,
    which geopandas installs).

    Raises:
        InputFileError: If the file can't be read.
    """
    path = Path(path)
    if not path.exists():
        raise InputFileError(f"File not found: {path}")
    try:
        parquet = is_parquet(path)
    except OSError as exc:
        raise InputFileError(f"Could not open {path}: {exc}") from exc
    try:
        return gpd.read_parquet(path) if parquet else gpd.read_file(path)
    except Exception as exc:
        how = "as GeoParquet" if parquet else "with GDAL (shapefile, GeoPackage, GeoJSON, ...)"
        detail = " ".join(str(exc).split())
        raise InputFileError(f"Could not read {path} {how}: {detail}") from exc


def check_id_column(gdf: gpd.GeoDataFrame, path: Path, role: str, id_column: str = "id") -> None:
    """Fail with a one-line message if ``gdf`` has no ``id_column``.

    Raises:
        InputFileError: Naming the columns that were found.
    """
    if id_column in gdf.columns:
        return
    geometry_name = gdf.geometry.name if isinstance(gdf, gpd.GeoDataFrame) else None
    found = [str(c) for c in gdf.columns if c != geometry_name]
    raise InputFileError(
        f"The {role} file {path} has no '{id_column}' column "
        f"(found: {', '.join(found) or 'no columns'}). "
        f"Rename your ID column to '{id_column}'; see 'Your input file' in the README."
    )


def check_crs(gdf: gpd.GeoDataFrame, path: Path, role: str) -> None:
    """Fail with a one-line message if ``gdf`` has no CRS.

    Raises:
        InputFileError: If the CRS is missing.
    """
    if gdf.crs is not None:
        return
    raise InputFileError(
        f"The {role} file {path} has no CRS, so distances can't be measured. "
        "Set one (in geopandas: gdf.set_crs('EPSG:4326') for longitude/latitude "
        "data, or your data's EPSG code) and save the file again."
    )


def warn_missing_optional_columns(
    gdf: gpd.GeoDataFrame,
    path: Path,
    names_column: str = NAMES_COLUMN,
    class_column: str = CLASS_COLUMN,
) -> list[str]:
    """Warn when the target lacks ``names`` or ``class``; matching still runs.

    Returns:
        The missing column names, for callers and tests.
    """
    missing = [column for column in (names_column, class_column) if column not in gdf.columns]
    if names_column in missing:
        logger.warning(
            f"{path} has no '{names_column}' column, so street names can't help "
            "matching and fewer roads may match. Add it if your data has street "
            "names (a string, or a struct with a 'primary' field)."
        )
    if class_column in missing:
        logger.warning(
            f"{path} has no '{class_column}' column, so road classes can't help "
            "matching and fewer roads may match. That's fine if your data has no "
            "road class."
        )
    else:
        _warn_unknown_classes(gdf[class_column], path)
    return missing


def _warn_unknown_classes(classes, path: Path) -> None:
    """Warn when class values aren't Overture road classes (class similarity reads NaN)."""
    from crosswalk_engine.road_classes import ROAD_CLASS_HIERARCHY

    values = classes.dropna()
    values = values[values.astype(str).str.strip() != ""]
    if values.empty:
        return
    known = values.astype(str).str.lower().str.strip().isin(ROAD_CLASS_HIERARCHY)
    if known.all():
        return
    examples = sorted(values[~known].astype(str).unique())[:5]
    logger.warning(
        f"{int((~known).sum())} of {len(values)} '{classes.name}' values in {path} "
        f"aren't Overture road classes (e.g. {', '.join(examples)}), so they can't "
        "be compared with Overture's. Map them to Overture classes (residential, "
        f"primary, ...) or drop the '{classes.name}' column."
    )


def names_as_structs(gdf: gpd.GeoDataFrame, names_column: str = NAMES_COLUMN) -> gpd.GeoDataFrame:
    """Wrap plain-string ``names`` values as Overture ``{"primary": name}`` structs.

    The scoring code reads names as Overture structs and ignores bare strings,
    so a file with a string ``names`` column would match as if it had no names.
    Struct values and missing values are left as they are. Returns ``gdf``
    unchanged when nothing needs wrapping.
    """
    if names_column not in gdf.columns:
        return gdf
    names = gdf[names_column]
    is_string = names.map(lambda value: isinstance(value, str))
    if not is_string.any():
        return gdf
    gdf = gdf.copy()
    gdf[names_column] = [
        ({"primary": value} if value.strip() else None) if string else value
        for value, string in zip(names, is_string, strict=True)
    ]
    return gdf


def check_target_columns(
    gdf: gpd.GeoDataFrame,
    path: Path,
    id_column: str = "id",
    names_column: str = NAMES_COLUMN,
    class_column: str = CLASS_COLUMN,
) -> None:
    """Check a target file before scoring: the id is required, names and class optional."""
    check_id_column(gdf, path, role="target", id_column=id_column)
    warn_missing_optional_columns(gdf, path, names_column=names_column, class_column=class_column)
