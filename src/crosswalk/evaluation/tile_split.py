"""The release test set: a fixed share of map tiles within every dataset (2026-12-12).

Brad decided on 2026-12-12 that the test set is not a held-out region but about a fifth of
the map tiles of every labelled dataset. This module defines which pairs those are. It is a
pure function of each pair's dataset and the stored geometry of its target line, so it never
depends on a verdict, and a label added, removed or corrected elsewhere doesn't move a pair.

How a pair gets its tile:

- **The point.** The point half-way along the pair's target line (the dataset's own line), as
  first stored in ``labels/data``, in lon/lat. Every pair of one target line gets the same
  point, so a line's pairs are never split between train and test. A pair of one Overture
  segment with two target lines can still straddle when the lines' midpoints fall in
  different tiles; ``python -m crosswalk.evaluation.tile_split`` reports how often.
- **The point stays put.** Relabelling a pair rewrites its stored row with the line's
  current geometry, which a source refresh may have moved. So ``DataStore.add`` stores the
  line's first point in :data:`ANCHOR_COLUMNS` and carries it to every later row of that line,
  and a line's point is that of its first stored row (rows without the columns, all of them
  before 2026-12-12, use their own line's midpoint). A verdict edit never moves a pair.
- **The tile.** The Web Mercator (slippy map) tile at zoom 14 that holds the point: about
  2.4 km across at the equator and 1.2 km at 60° latitude, so a few blocks of a city.
- **The draw.** A tile is a test tile when the first 8 bytes of
  ``sha256("<salt>|<city>|<z>/<x>/<y>")``, read as a fraction of 2**64, fall below
  :data:`TEST_FRACTION` (0.18). ``city`` is the dataset's city in ``regions.toml``, so the
  datasets of one city (Boston's streets, sidewalks and bike network) share their test
  tiles: they share Overture segments, and a test tile of one beside a training tile of
  another, in the same streets, would leak. A dataset missing from ``regions.toml`` uses its
  own name.

Pairs whose target line has no stored geometry get no tile; the label loaders keep them in
development and warn. ``tests/unit/test_tile_split.py`` checks that every committed pair label
has one.

Changing anything above (zoom, point, salt, fraction or key) is a new split: bump
:data:`TEST_SPLIT_VERSION`. So is a change to a labelled dataset's city in ``regions.toml``,
which redraws its tiles: ``tests/unit/tile_split_pin.json`` pins the dataset-to-city map and
the test tiles of every tile labelled on 2026-12-12, by digest, and a test checks them. Training records :func:`split_definition` in
``training_options["test_split"]``, and ``model_holdout`` refuses to rebuild a split recorded
under another version.

The holdout mechanism that applies the split (left out of development, ``--include-holdout``
to read it, ``purpose="ship"`` to refit on it) lives in :mod:`crosswalk.evaluation.holdout`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

#: Bump with any change to how a pair gets its tile or a tile its side, or to the labelled
#: datasets the pin covers. ``tiles-z14-v2`` (2026-12-12) is ``tiles-z14-v1`` without Tokyo
#: and Mumbai, removed from the repo for licence reasons: every other tile keeps its side.
TEST_SPLIT_VERSION = "tiles-z14-v2"
#: Slippy-map zoom of a tile.
TILE_ZOOM = 14
#: Share of tiles (by hash) in the test set: a tile is a test tile when its hash fraction is
#: below this.
TEST_FRACTION = 0.18
#: Salt of the tile hash. Fixed with the version; never tuned.
TILE_SALT = "crosswalk-test-split-2026-12-12"

#: What the split drew on 2026-12-12, by digest (``tests/unit/tile_split_pin.json`` has the
#: inputs): the city of every labelled dataset, and the test tiles among every tile then
#: holding a stored target line, less the two datasets removed that day. A change to
#: ``regions.toml`` or to the draw that changes either is a new split: bump
#: :data:`TEST_SPLIT_VERSION` and pin it afresh.
PINNED_CITY_MAP_SHA256 = "003691a13327b9da7d10cf21430868e4b5d6621df8b6226fd2493f84204b9e09"
PINNED_TEST_TILES_SHA256 = "10288968bf3b6c369683459d82732b256e33c4505bf1e1289cedb255b969eaec"

_MAX_LAT = 85.05112878


@dataclass(frozen=True)
class TileSplit:
    """One version of the tile split's definition."""

    version: str = TEST_SPLIT_VERSION
    zoom: int = TILE_ZOOM
    test_fraction: float = TEST_FRACTION
    salt: str = TILE_SALT

    def definition(self) -> dict[str, Any]:
        """The definition a model artifact records (``training_options["test_split"]``)."""
        return {
            "version": self.version,
            "zoom": self.zoom,
            "test_fraction": self.test_fraction,
            "salt": self.salt,
            "key": "city|z/x/y",
            "point": "target line midpoint (labels/data, lon/lat)",
        }


#: The split in force since 2026-12-12.
TILE_SPLIT = TileSplit()


def tile_ids(lon: np.ndarray, lat: np.ndarray, zoom: int = TILE_ZOOM) -> np.ndarray:
    """``"z/x/y"`` slippy-map tile ids of lon/lat points; ``""`` for a missing point."""
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    ok = np.isfinite(lon) & np.isfinite(lat)
    n = 2**zoom
    lat_c = np.clip(np.where(ok, lat, 0.0), -_MAX_LAT, _MAX_LAT)
    s = np.sin(np.radians(lat_c))
    x = np.floor((np.where(ok, lon, 0.0) + 180.0) / 360.0 * n).astype(np.int64)
    y = np.floor((0.5 - np.log((1 + s) / (1 - s)) / (4 * np.pi)) * n).astype(np.int64)
    x = np.clip(x, 0, n - 1)
    y = np.clip(y, 0, n - 1)
    return np.array(
        [f"{zoom}/{a}/{b}" if good else "" for a, b, good in zip(x, y, ok, strict=True)],
        dtype=object,
    )


def tile_fraction(city: str, tile: str, salt: str = TILE_SALT) -> float:
    """The tile's hash as a fraction in [0, 1)."""
    digest = hashlib.sha256(f"{salt}|{city}|{tile}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def city_map_digest(city_of: dict[str, str]) -> str:
    """sha256 of a dataset-to-city map (sorted ``dataset|city`` lines)."""
    lines = sorted(f"{d}|{c}" for d, c in city_of.items())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def drawn_test_tiles_digest(tiles: Iterable[tuple[str, str]], split: TileSplit = TILE_SPLIT) -> str:
    """sha256 of the test tiles among ``(city, tile)`` (sorted ``city|tile`` lines)."""
    test = sorted(
        f"{c}|{t}" for c, t in set(tiles) if tile_fraction(c, t, split.salt) < split.test_fraction
    )
    return hashlib.sha256("\n".join(test).encode()).hexdigest()


@cache
def _city_of(dataset: str) -> str:
    from .regions import load_regions

    entry = load_regions().get(dataset)
    return str(entry["city"]) if entry else dataset


def is_test_tile(dataset: str, tile: str, split: TileSplit = TILE_SPLIT) -> bool:
    """Whether ``tile`` is a test tile of ``dataset`` (``False`` for no tile)."""
    if not tile:
        return False
    return tile_fraction(_city_of(dataset), tile, split.salt) < split.test_fraction


#: ``labels/data`` columns that hold a target line's split point (lon, lat), carried from the
#: line's first stored row to every later one by ``DataStore.add``.
ANCHOR_COLUMNS = ("split_anchor_lon", "split_anchor_lat")


def line_tiles(geometries: Iterable[Any], split: TileSplit = TILE_SPLIT) -> np.ndarray:
    """The tile of each lon/lat line (shapely geometries or WKB); ``""`` where missing."""
    lon, lat = line_midpoints(geometries)
    return tile_ids(lon, lat, split.zoom)


def line_midpoints(geometries: Iterable[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Lon and lat of the point half-way along each line (shapely or WKB); NaN where missing."""
    import shapely

    geoms = list(geometries)
    if not geoms:
        return np.array([], dtype=float), np.array([], dtype=float)
    arr = np.empty(len(geoms), dtype=object)
    for i, g in enumerate(geoms):
        if isinstance(g, bytes | bytearray | memoryview):
            g = shapely.from_wkb(bytes(g))
        arr[i] = g
    ok = np.array(
        [g is not None and not (isinstance(g, float) and np.isnan(g)) for g in arr], dtype=bool
    )
    ok[ok] = ~shapely.is_empty(np.array(list(arr[ok]), dtype=object))
    lon = np.full(len(arr), np.nan)
    lat = np.full(len(arr), np.nan)
    if ok.any():
        pt = shapely.line_interpolate_point(
            np.array(list(arr[ok]), dtype=object), 0.5, normalized=True
        )
        lon[ok], lat[ok] = shapely.get_x(pt), shapely.get_y(pt)
    return lon, lat


def stored_split_points(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each stored row's split point: its :data:`ANCHOR_COLUMNS`, else its line's midpoint."""
    lon, lat = line_midpoints(rows["target_geometry"].to_numpy())
    if all(c in rows.columns for c in ANCHOR_COLUMNS):
        a_lon = pd.to_numeric(rows[ANCHOR_COLUMNS[0]], errors="coerce").to_numpy(float)
        a_lat = pd.to_numeric(rows[ANCHOR_COLUMNS[1]], errors="coerce").to_numpy(float)
        have = np.isfinite(a_lon) & np.isfinite(a_lat)
        lon[have], lat[have] = a_lon[have], a_lat[have]
    return lon, lat


def line_split_point(rows: pd.DataFrame) -> tuple[float, float] | None:
    """The split point of the target line whose stored rows are ``rows`` (in file order).

    That of the first row with one; ``None`` when no row has a point. ``DataStore.add`` gives
    it to a new or rewritten row of the line, so the line's tile never moves.
    """
    if rows.empty:
        return None
    lon, lat = stored_split_points(rows)
    ok = np.flatnonzero(np.isfinite(lon) & np.isfinite(lat))
    return (float(lon[ok[0]]), float(lat[ok[0]])) if len(ok) else None


def lines_in_test_tiles(
    dataset: str, geometries: Iterable[Any], split: TileSplit = TILE_SPLIT
) -> np.ndarray:
    """Whether each target line of ``dataset`` (lon/lat) lies in a test tile.

    For candidate pickers, whose candidates have no stored label yet: the same rule as for a
    labelled pair, on the candidate's target line.
    """
    return np.array([is_test_tile(dataset, t, split) for t in line_tiles(geometries, split)], bool)


@lru_cache(maxsize=256)
def _dataset_target_tiles(path: str, _mtime_ns: int, _size: int, version: str) -> pd.DataFrame:
    """target_id -> tile for one ``labels/data`` partition (cached per file state)."""
    split = TILE_SPLIT if version == TILE_SPLIT.version else None
    if split is None:
        raise ValueError(f"Unknown test split version {version!r}")
    import pyarrow.parquet as pq

    names = set(pq.read_schema(path).names)
    columns = ["target_id", "target_geometry", *(c for c in ANCHOR_COLUMNS if c in names)]
    d = pd.read_parquet(path, columns=columns).dropna(subset=["target_id"])
    lon, lat = stored_split_points(d)
    tiles = pd.DataFrame(
        {"target_id": d["target_id"].astype(str).to_numpy(), "tile": tile_ids(lon, lat, split.zoom)}
    )
    # A line's point is that of its first stored row with one. Every row DataStore.add writes
    # for the line carries that point, so rewriting or reordering rows doesn't change it.
    tiles["_none"] = tiles["tile"] == ""
    tiles = tiles.sort_values("_none", kind="stable").drop_duplicates("target_id", keep="first")
    return tiles.sort_index()[["target_id", "tile"]].reset_index(drop=True)


def pair_tiles(
    labels_dir: Path | str, datasets: Iterable[str], split: TileSplit = TILE_SPLIT
) -> pd.DataFrame:
    """``dataset, target_id, tile, test`` for every stored target line of ``datasets``.

    Reads only ``labels/data`` (geometry, no verdicts).
    """
    frames = []
    data_dir = Path(labels_dir) / "data"
    for ds in sorted({str(d) for d in datasets}):
        path = data_dir / f"dataset={ds}" / "data.parquet"
        if not path.is_file():
            continue
        st = path.stat()
        tiles = _dataset_target_tiles(str(path), st.st_mtime_ns, st.st_size, split.version)
        frames.append(
            tiles.assign(
                dataset=ds,
                test=[is_test_tile(ds, t, split) for t in tiles["tile"]],
            )
        )
    if not frames:
        return pd.DataFrame(
            {"dataset": [], "target_id": [], "tile": [], "test": pd.Series([], dtype=bool)}
        )
    return pd.concat(frames, ignore_index=True)[["dataset", "target_id", "tile", "test"]]


def pair_sides(
    df: pd.DataFrame, labels_dir: Path | str, split: TileSplit = TILE_SPLIT
) -> pd.DataFrame:
    """``tile`` and ``side`` (``"test"``, ``"development"`` or ``"unknown"``) of each row.

    ``df`` needs ``dataset`` and ``target_id``. The result keeps ``df``'s index.
    """
    if df.empty:
        return pd.DataFrame({"tile": [], "side": []}, index=df.index)
    keys = pd.DataFrame(
        {
            "dataset": df["dataset"].astype(str).to_numpy(),
            "target_id": df["target_id"].astype(str).to_numpy(),
        }
    )
    tiles = pair_tiles(labels_dir, keys["dataset"].unique(), split)
    merged = keys.merge(tiles, on=["dataset", "target_id"], how="left", validate="many_to_one")
    side = np.where(
        merged["tile"].isna() | (merged["tile"] == ""),
        "unknown",
        np.where(merged["test"].fillna(False).astype(bool), "test", "development"),
    )
    return pd.DataFrame(
        {"tile": merged["tile"].fillna("").to_numpy(), "side": side}, index=df.index
    )


def pairs_in_test_tiles(
    df: pd.DataFrame, labels_dir: Path | str, split: TileSplit = TILE_SPLIT
) -> np.ndarray:
    """Whether each row of ``df`` (``dataset``, ``target_id``) is a test-tile pair."""
    if df.empty:
        return np.zeros(0, dtype=bool)
    return (pair_sides(df, labels_dir, split)["side"] == "test").to_numpy()


def split_report(labels_dir: Path | str = "labels") -> dict[str, Any]:
    """Test-set counts per dataset and region, and how often pairs straddle the split.

    For the one-time report in the PR that introduced the split and for docs; it counts
    verdicts, so it isn't part of any selection tool.
    """
    from ..labeling.label_store import LabelStore
    from .regions import load_regions

    labels_dir = Path(labels_dir)
    # The labels training can use: parked labels (no features) are left out.
    human = LabelStore.load_all(labels_dir, skip_errors=False, include_holdout=True)
    human = human[human["label"].isin({"match", "no_match"})].copy()
    sides = pair_sides(human, labels_dir)
    human["side"] = sides["side"].to_numpy()
    human["tile"] = sides["tile"].to_numpy()
    regions = load_regions()
    human["region"] = human["dataset"].map(lambda d: regions.get(d, {}).get("region", "?"))

    def counts(frame: pd.DataFrame, by: str) -> list[dict[str, Any]]:
        out = []
        for key, g in frame.groupby(by):
            t = g[g["side"] == "test"]
            out.append(
                {
                    by: key,
                    "pairs": len(g),
                    "tiles": int(g["tile"].nunique()),
                    "test_tiles": int(t["tile"].nunique()),
                    "test_pairs": len(t),
                    "test_match": int((t["label"] == "match").sum()),
                    "test_no_match": int((t["label"] == "no_match").sum()),
                }
            )
        return out

    # Overture segments labelled with two or more target lines, and how many straddle.
    seg = human.groupby(["dataset", "gers_id"])["side"].agg(lambda s: frozenset(s))
    shared = seg[human.groupby(["dataset", "gers_id"]).size() > 1]
    straddle = int(sum({"test", "development"} <= s for s in shared))
    seg_all = human.groupby("gers_id")["side"].agg(lambda s: frozenset(s))
    shared_all = seg_all[human.groupby("gers_id").size() > 1]
    straddle_all = int(sum({"test", "development"} <= s for s in shared_all))
    test = human[human["side"] == "test"]
    dev_segments = set(human.loc[human["side"] == "development", "gers_id"])
    return {
        "split": TILE_SPLIT.definition(),
        "pairs": len(human),
        "test_pairs": len(test),
        "unknown_tile_pairs": int((human["side"] == "unknown").sum()),
        "by_dataset": counts(human, "dataset"),
        "by_region": counts(human, "region"),
        "segments_with_several_pairs_in_a_dataset": len(shared),
        "of_which_straddle": straddle,
        "segments_with_several_pairs_any_dataset": len(shared_all),
        "of_which_straddle_any_dataset": straddle_all,
        "test_pairs_whose_segment_has_a_development_pair": int(
            test["gers_id"].isin(dev_segments).sum()
        ),
    }


if __name__ == "__main__":  # pragma: no cover - report helper
    import json
    import sys

    print(json.dumps(split_report(sys.argv[1] if len(sys.argv) > 1 else "labels"), indent=2))
