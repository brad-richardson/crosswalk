"""Virtual centrelines for accepted runs (E6, design section 2).

For each accepted run of ``segruns``: take the midpoint of every paired sample and its foot,
order the midpoints along the run's first side, carry the line on to a closure node at
either end, and simplify at 0.5 m. Cut the line into pieces about a segment long at the
projected ends of the member segments (cuts closer than 15 m merged, pieces under 20 m merged
into a neighbour). Each piece keeps a member map: for each member segment, the stretch of the
piece it stands beside (metres along the piece).

``city_virtual`` returns the pieces (metres and longitude/latitude, with ids, names and class)
and the member map, cached under ``out/virtual/``.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

SIMPLIFY_M = 0.5
CUT_MERGE_M = 15.0
PIECE_MIN_M = 20.0
CELL_HALF_M = 1.25  # a sample stands for half a 2.5 m cell either side


def _pieces(length: float, cuts: np.ndarray) -> list[tuple[float, float]]:
    """Piece boundaries along a line of ``length`` from candidate cuts."""
    cuts = np.sort(cuts[(cuts > 0) & (cuts < length)])
    merged: list[float] = []
    group: list[float] = []
    for c in cuts:
        if group and c - group[0] >= CUT_MERGE_M:
            merged.append(float(np.mean(group)))
            group = []
        group.append(float(c))
    if group:
        merged.append(float(np.mean(group)))
    bounds = [0.0, *merged, float(length)]
    while len(bounds) > 2:
        sizes = np.diff(bounds)
        k = int(np.argmin(sizes))
        if sizes[k] >= PIECE_MIN_M:
            break
        # merge the short piece into its shorter neighbour: drop the boundary between them
        if k == 0:
            drop = 1
        elif k == len(sizes) - 1:
            drop = k
        else:
            drop = k if sizes[k - 1] <= sizes[k + 1] else k + 1
        bounds.pop(drop)
    return list(zip(bounds[:-1], bounds[1:]))


def _axis_parts(lines: np.ndarray) -> list:
    merged = shapely.line_merge(shapely.multilinestrings(list(lines)))
    return [g for g in shapely.get_parts(merged) if g.length > 0]


def build_city(dataset: str, tag: str = "v4") -> dict:
    import segruns

    found = segruns.city_runs(dataset, tag=tag)
    net, roads, segments, _ = segruns.load_network(dataset)
    return build(found, net, roads, segments)


def build(found: dict, net, roads, segments, lonlat: bool = True) -> dict:
    """Pieces and member map from ``segruns``' runs on a network (``build_city``'s work)."""
    from chains import _names

    D = found["detect"]
    R, T, SD, TP = found["runs"], found["samples"], found["sides"], found["tapers"]
    seg_of = D["seg"]  # detect index -> network row
    lines_t = D["lines"]  # travel-oriented, detect index
    det_of = {int(s): i for i, s in enumerate(seg_of)}
    names = _names(segments)
    raw_names = (
        segments["names"].to_numpy() if "names" in segments else np.full(len(segments), None)
    )
    ranks = net.rank
    T = T[T["comp"].isin(R.index[R["accepted"]])]
    foot = shapely.get_coordinates(
        shapely.line_interpolate_point(lines_t[T["q"].to_numpy()], D["pu"][T["s"].to_numpy()])
    )
    mid = (D["xy"][T["s"].to_numpy()] + foot) / 2
    T = T.assign(mx=mid[:, 0], my=mid[:, 1])
    pieces, mmap = [], []
    for comp, ts in T.groupby("comp", sort=True):
        sd = SD[SD["comp"] == comp]
        side0 = sd.loc[sd["side"] == 0, "seg"].to_numpy()
        parts = _axis_parts(lines_t[[det_of[s] for s in side0]])
        if not parts:
            continue
        pts = shapely.points(ts[["mx", "my"]].to_numpy())
        dist = np.stack([shapely.distance(p, pts) for p in parts], axis=1)
        which = dist.argmin(axis=1)
        tp = TP[TP["comp"] == comp]
        node_xy = [
            shapely.get_coordinates(shapely.get_point(lines_t[det_of[a]], -1))[0] for a in tp["a"]
        ]
        for k, axis in enumerate(parts):
            sel = ts[which == k]
            if len(sel) < 2:
                continue
            pos = shapely.line_locate_point(axis, shapely.points(sel[["mx", "my"]].to_numpy()))
            order = np.argsort(pos, kind="stable")
            xy = sel[["mx", "my"]].to_numpy()[order]
            pos = pos[order]
            # carry on to a closure node beyond either end
            for nx in node_xy:
                p = shapely.Point(nx)
                if shapely.distance(p, axis) > 40:
                    continue
                at = shapely.line_locate_point(axis, p)
                if at < pos[0]:
                    xy, pos = np.vstack([nx, xy]), np.r_[at, pos]
                elif at > pos[-1]:
                    xy, pos = np.vstack([xy, nx]), np.r_[pos, at]
            keep = np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 0.05]
            xy = xy[keep]
            if len(xy) < 2:
                continue
            V = shapely.simplify(shapely.LineString(xy), SIMPLIFY_M)
            Lv = V.length
            if Lv < 1.0:
                continue
            # members: every segment on either side of this part of the run
            sel_s = set(sel["p"]) | set(sel["q"])
            sel_s = {int(seg_of[x]) for x in sel_s}
            tap = set(tp["a"]) | set(tp["b"])
            members = sorted(
                sel_s | {int(x) for x in tap if shapely.distance(net.lines[x], V) < 30}
            )
            side_of = dict(zip(sd["seg"], sd["side"]))
            # mapped span of each member: positions of the midpoints of its samples and of
            # the samples facing it, a half cell either side; a taper member: its ends
            spans = {}
            vpos = shapely.line_locate_point(V, shapely.points(sel[["mx", "my"]].to_numpy()))
            for m in members:
                d = det_of.get(m)
                on = (sel["p"].to_numpy() == d) | (sel["q"].to_numpy() == d)
                if on.any():
                    lo, hi = vpos[on].min() - CELL_HALF_M, vpos[on].max() + CELL_HALF_M
                else:
                    ends = shapely.line_locate_point(
                        V, shapely.points(shapely.get_coordinates(net.lines[m])[[0, -1]])
                    )
                    lo, hi = ends.min(), ends.max()
                spans[m] = (max(lo, 0.0), min(hi, Lv))
            cuts = []
            for m in members:
                ends = shapely.get_coordinates(net.lines[m])[[0, -1]]
                cuts += list(shapely.line_locate_point(V, shapely.points(ends)))
            for j, (b0, b1) in enumerate(_pieces(Lv, np.array(cuts))):
                piece = _substring(V, b0, b1)
                ids = sorted(str(segments["id"].iloc[m]) for m in members)
                key = "|".join(ids) + f"#{comp}.{k}.{j}"
                vid = "virtual:" + hashlib.sha256(key.encode()).hexdigest()[:16]
                in_piece = []
                for m in members:
                    lo, hi = max(spans[m][0], b0), min(spans[m][1], b1)
                    if hi - lo > 0:
                        in_piece.append(m)
                        mmap.append(
                            {
                                "vid": vid,
                                "seg": m,
                                "side": side_of.get(m, -1),
                                "v0": lo - b0,
                                "v1": hi - b0,
                                "seg_len": net.length[m],
                                "taper": m not in sel_s,
                            }
                        )
                if not in_piece:
                    continue
                gaps = sel["gap"].to_numpy()[(vpos >= b0) & (vpos <= b1)]
                side_len = {
                    s: sum(net.length[m] for m in in_piece if side_of.get(m) == s) for s in (0, 1)
                }
                named = [m for m in in_piece if names[m]]
                longer = max((0, 1), key=lambda s: side_len[s])
                pick = [m for m in named if side_of.get(m) == longer] or named
                name_src = max(pick, key=lambda m: net.length[m]) if pick else None
                cls_src = min(in_piece, key=lambda m: ranks[m] if ranks[m] > 0 else 99)
                pieces.append(
                    {
                        "vid": vid,
                        "comp": comp,
                        "part": k,
                        "piece": j,
                        "geometry_m": piece,
                        "length": piece.length,
                        "half_gap": float(np.median(gaps)) / 2 if len(gaps) else np.nan,
                        "names": raw_names[name_src] if name_src is not None else None,
                        "name": names[name_src] if name_src is not None else "",
                        "class": segments["class"].iloc[cls_src],
                        "n_members": len(in_piece),
                        "v_start": b0,
                        "v_end": b1,
                    }
                )
    P = pd.DataFrame(pieces)
    MM = pd.DataFrame(mmap)
    if len(P):
        if lonlat:
            P["geometry"] = to_lonlat(P["geometry_m"].to_numpy(), roads, segments)
        P["test_tile"] = R.loc[P["comp"], "test_tile"].to_numpy()
    return {"pieces": P, "members": MM}


def _substring(line, a: float, b: float):
    from shapely.ops import substring

    return substring(line, a, b)


def to_lonlat(lines_m: np.ndarray, roads, segments) -> np.ndarray:
    """Metres (the area's UTM zone, as ``project_area_to_metres``) back to lon/lat."""
    from crosswalk_engine.projection import area_utm_zone
    from pyproj import Transformer

    zone = area_utm_zone(roads.geometry.to_numpy(), segments.geometry.to_numpy())
    epsg = 32600 + zone if zone > 0 else 32700 - zone
    tr = Transformer.from_crs(epsg, 4326, always_xy=True)
    return shapely.transform(lines_m, lambda xy: np.column_stack(tr.transform(*xy.T)))


def city_virtual(dataset: str, tag: str = "v4") -> dict:
    path = OUT / "virtual" / f"{dataset}_{tag}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = build_city(dataset, tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out
