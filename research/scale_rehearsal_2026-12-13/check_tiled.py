"""Tiled link picking against one pick_links call, on areas cut from a large run.

One pick_links call over a whole country doesn't fit in memory, so the check is made on
areas cut from it, two ways:

1. **Same input.** An area's scored pairs go through Spark's pick_links_by_tile (run by
   rehearse.py --stages links on the area's folder) and through one links.pick_links
   call. Every row's drop_reason and group must match.
2. **The country's own output.** Rows of the large run's links, compared with the area's
   one call where the area holds everything those rows depend on. The area is cut with a
   margin around its core: every pair whose road or segment comes within `margin_m` of the
   core. A row is compared when both its lines lie inside the core, so every line within
   rule 2's reach of them, and every row of their ids, is in the cut. Rules 0 to 3 then
   see what they saw in the large run. Whether it is a candidate (kept by rules 0 to 3)
   is compared for every such row; the final drop_reason and group for every row that
   isn't a candidate, and for the candidates of a connected component whose rows (every
   row naming one of its roads or segments) all lie inside the core. Such a component
   holds every candidate it holds in the large run, so rules 4 to 6 decide it alike.
   Rows of components that reach the core's edge are counted, not compared.

Usage (engine importable, PYTHONPATH=<engine zip>):
  check_tiled.py cut --roads R --segments S --scored DIR --areas areas.csv --out DIR
  check_tiled.py one --out DIR [--area NAME]
  check_tiled.py compare --out DIR --links DIR [--area NAME]

areas.csv: name, west, south, east, north (the core, in degrees), margin_m.
Each area gets OUT/<name>/scored (the cut), one.parquet (one call), and, after
rehearse.py, OUT/<name>/links (Spark). `compare` writes OUT/<name>/compare.json and, for
any difference, differences_tiles.parquet or differences_large_run.parquet with the rows on
both sides. It fails on an area without Spark's links and on an empty one call, Spark
output or large-run match. Rows Spark has that one call doesn't are counted
(rows_extra_in_tiled) apart from those it lacks (rows_missing_in_tiled).
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

KEY = ["id", "base_id"]
CANDIDATE_REASONS = {None, "conflict", "short_piece"}  # kept by rules 0 to 3
M_PER_DEG_LAT = 111_000.0


def read_areas(path):
    areas = pd.read_csv(path, comment="#", skipinitialspace=True)
    return {r.name: r for r in areas.itertuples(index=False)}


def grown(area, metres):
    """The core box grown by `metres` on every side, in degrees (generously in longitude)."""
    lat = max(abs(area.south), abs(area.north))
    dlat = metres / M_PER_DEG_LAT
    dlon = metres / (M_PER_DEG_LAT * np.cos(np.radians(lat)))
    return (area.west - dlon, area.south - dlat, area.east + dlon, area.north + dlat)


def bounds_of(path):
    table = pq.read_table(path, columns=["id", "geometry"])
    ids = table.column("id").to_numpy(zero_copy_only=False).astype(object)
    geoms = shapely.from_wkb(table.column("geometry").to_numpy(zero_copy_only=False))
    return pd.DataFrame(shapely.bounds(geoms), columns=["w", "s", "e", "n"], index=ids)


def touching(bounds, box):
    w, s, e, n = box
    hit = (bounds.e >= w) & (bounds.w <= e) & (bounds.n >= s) & (bounds.s <= n)
    return bounds.index[hit.to_numpy()]


def within(bounds, box):
    w, s, e, n = box
    return (bounds.w >= w) & (bounds.e <= e) & (bounds.s >= s) & (bounds.n <= n)


def cut(args):
    areas = read_areas(args.areas)
    roads, segments = bounds_of(args.roads), bounds_of(args.segments)
    scored = ds.dataset(args.scored, format="parquet")
    for name, area in areas.items():
        out = Path(args.out) / name
        (out / "scored").mkdir(parents=True, exist_ok=True)
        outer = grown(area, area.margin_m)
        road_ids = pa.array(list(touching(roads, outer)), pa.string())
        segment_ids = pa.array(list(touching(segments, outer)), pa.string())
        wanted = pc.field("id").isin(road_ids) | pc.field("base_id").isin(segment_ids)
        table = scored.to_table(filter=wanted)
        pq.write_table(table, out / "scored" / "part-0.parquet")
        core = (area.west, area.south, area.east, area.north)
        inside = {
            "roads": sorted(roads.index[within(roads, core).to_numpy()]),
            "segments": sorted(segments.index[within(segments, core).to_numpy()]),
        }
        (out / "inside.json").write_text(json.dumps(inside))
        print(
            f"{name}: {table.num_rows} rows, {len(road_ids)} roads, "
            f"{len(segment_ids)} segments in the cut",
            flush=True,
        )


def one(args):
    from crosswalk_engine.links import pick_links

    for folder in sorted(Path(args.out).iterdir()):
        if args.area and folder.name != args.area or not (folder / "scored").exists():
            continue
        scored = pd.read_parquet(folder / "scored")
        start = time.time()
        found = pick_links(scored, args.floor, keep_dropped=True)
        took = time.time() - start
        found.drop(columns=["geometry", "base_geometry"]).to_parquet(folder / "one.parquet")
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        meta = {"rows": len(found), "one_call_s": round(took, 1), "max_rss_gb": round(rss, 2)}
        (folder / "one.json").write_text(json.dumps(meta))
        print(folder.name, meta, flush=True)


def reasons(frame):
    return frame["drop_reason"].astype(object).where(frame["drop_reason"].notna(), None)


def keyed(frame, columns):
    frame = frame[KEY + columns].copy()
    frame["drop_reason"] = reasons(frame)
    if "group" in frame:
        frame["group"] = frame["group"].astype(object).where(frame["group"].notna(), None)
    dupes = int(frame.duplicated(KEY).sum())
    if dupes:
        raise SystemExit(f"{dupes} repeated (id, base_id) keys: compare by key is ambiguous")
    return frame.set_index(KEY)


def differ(a, b):
    """Rows whose drop_reason or group differ (None equals None)."""
    bad = np.zeros(len(a), dtype=bool)
    for column in ("drop_reason", "group"):
        x, y = a[column].to_numpy(object), b[column].to_numpy(object)
        bad |= np.array([not (p == q or (p is None and q is None)) for p, q in zip(x, y)])
    return bad


def candidate_components(frame):
    """Component number of each candidate row (rules 0 to 3 keep it), -1 for the others."""
    is_candidate = frame["drop_reason"].map(lambda r: r in CANDIDATE_REASONS).to_numpy()
    roads, road_index = np.unique(frame["id"].to_numpy(object).astype(str), return_inverse=True)
    segments, segment_index = np.unique(
        frame["base_id"].to_numpy(object).astype(str), return_inverse=True
    )
    n = len(roads) + len(segments)
    rows = road_index[is_candidate]
    cols = len(roads) + segment_index[is_candidate]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    component = np.where(is_candidate, label[road_index], -1)
    return component, label[road_index], label[len(roads) + segment_index]


def compare(args):
    report = {}
    for folder in sorted(Path(args.out).iterdir()):
        if args.area and folder.name != args.area or not (folder / "one.parquet").exists():
            continue
        found = {}
        one = pd.read_parquet(folder / "one.parquet")
        if one.empty:
            raise SystemExit(f"{folder.name}: one call gave 0 rows")
        one_k = keyed(one, ["drop_reason", "group"])
        if not (folder / "links").exists():
            raise SystemExit(f"{folder.name}: no Spark links (run rehearse.py --stages links)")

        # 1. Same input: Spark's tiles against one call, every row.
        tiled = keyed(
            pd.read_parquet(folder / "links", columns=KEY + ["drop_reason", "group"]),
            ["drop_reason", "group"],
        )
        if tiled.empty:
            raise SystemExit(f"{folder.name}: Spark's links have 0 rows")
        tiled_all, tiled = tiled, tiled.reindex(one_k.index)
        bad = differ(one_k, tiled)
        found["spark_tiles_vs_one_call"] = {
            "rows": len(one_k),
            "rows_missing_in_tiled": int((~one_k.index.isin(tiled_all.index)).sum()),
            "rows_extra_in_tiled": int((~tiled_all.index.isin(one_k.index)).sum()),
            "links_one_call": int(one_k["drop_reason"].isna().sum()),
            "links_tiled": int(tiled["drop_reason"].isna().sum()),
            "rows_differing": int(bad.sum()),
        }
        if bad.any():
            pd.concat({"one_call": one_k[bad], "tiled": tiled[bad]}, axis=1).to_parquet(
                folder / "differences_tiles.parquet"
            )

        # 2. The large run's own rows, where the cut holds everything they depend on.
        inside = json.loads((folder / "inside.json").read_text())
        road_in = set(inside["roads"])
        segment_in = set(inside["segments"])
        frame = one[KEY + ["drop_reason", "group"]].copy()
        frame["drop_reason"] = reasons(frame)
        row_in = frame["id"].isin(road_in).to_numpy() & frame["base_id"].isin(segment_in).to_numpy()
        component, road_label, segment_label = candidate_components(frame)
        # A component is enclosed when every row naming one of its lines is inside.
        outside_labels = np.union1d(road_label[~row_in], segment_label[~row_in])
        enclosed = (component >= 0) & ~np.isin(component, outside_labels)
        is_candidate = component >= 0
        compared = row_in & (~is_candidate | enclosed)
        screened_only = row_in & is_candidate & ~enclosed

        ids = pa.array(sorted(set(frame["id"][row_in].astype(str))), pa.string())
        big = (
            ds.dataset(args.links, format="parquet")
            .to_table(columns=KEY + ["drop_reason", "group"], filter=pc.field("id").isin(ids))
            .to_pandas()
        )
        if big.empty:
            raise SystemExit(f"{folder.name}: the large run has 0 rows for the core's roads")
        big_k = keyed(big, ["drop_reason", "group"])
        one_rows = one_k.loc[frame[row_in].set_index(KEY).index]
        big_rows = big_k.reindex(one_rows.index)
        sub_compared = compared[row_in]
        bad_full = differ(one_rows, big_rows) & sub_compared
        cand_one = one_rows["drop_reason"].map(lambda r: r in CANDIDATE_REASONS).to_numpy()
        cand_big = big_rows["drop_reason"].map(lambda r: r in CANDIDATE_REASONS).to_numpy()
        bad_screen = cand_one != cand_big
        found["large_run_vs_one_call"] = {
            "rows_inside_core": int(row_in.sum()),
            "rows_compared_in_full": int(compared.sum()),
            "rows_compared_for_screening_only": int(screened_only.sum()),
            "links_compared": int((compared & (frame["drop_reason"].isna().to_numpy())).sum()),
            "enclosed_components": int(len(np.unique(component[enclosed]))),
            "rows_differing": int(bad_full.sum()),
            "rows_screened_differently": int(bad_screen.sum()),
            "rows_not_found_in_large_run": int((~one_rows.index.isin(big_k.index)).sum()),
        }
        bad = bad_full | bad_screen
        if bad.any():
            pd.concat({"one_call": one_rows[bad], "large_run": big_rows[bad]}, axis=1).to_parquet(
                folder / "differences_large_run.parquet"
            )
        found |= json.loads((folder / "one.json").read_text())
        (folder / "compare.json").write_text(json.dumps(found, indent=1))
        report[folder.name] = found
        print(folder.name, json.dumps(found), flush=True)
    if not report:
        raise SystemExit(f"no area with one.parquet under {args.out}")
    json.dump(report, sys.stdout, indent=1)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("cut")
    c.add_argument("--roads", required=True)
    c.add_argument("--segments", required=True)
    c.add_argument("--scored", required=True)
    c.add_argument("--areas", required=True)
    c.add_argument("--out", required=True)
    o = sub.add_parser("one")
    o.add_argument("--out", required=True)
    o.add_argument("--area")
    o.add_argument("--floor", type=float, default=0.5)
    m = sub.add_parser("compare")
    m.add_argument("--out", required=True)
    m.add_argument("--links", required=True)
    m.add_argument("--area")
    args = p.parse_args()
    {"cut": cut, "one": one, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
