"""Engine features for labelled pairs, with today's alignment (E0) and the network path's (N1).

For each area (a city dataset, Thrissur, or one OSM area of the physical experiment) every
labelled target is aligned to a path through its blocking candidates (road segments within
50 m, the pipeline's blocking radius), and every labelled pair gets the engine's 34 features
three times: with the engine's own pair alignment (``e0_*``), with the path's stretch where
the segment is on the path (``n1_*``; equal to ``e0_*`` for pairs off the path), and with the
target cut to that stretch (``ns_*``, "sliced"; also ``e0_*`` off the path).

Usage: build.py <set: city|thrissur|drift|chain> <out parquet> [workers]
Inputs are read in place (read-only): snapshot S1 and the Thrissur raw files from
``$CROSSWALK_DATA`` (a crosswalk checkout's data/ dir; Thrissur from ``$THRISSUR_DATA``), the
physical experiment's pair sets and Overture extracts from ``$PHYS_DATA``, and the Thrissur
verdicts and case list from ``$THR_LABELS`` (thr-* cases only).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from crosswalk_engine.alignment import AlignmentResult, create_subline
from crosswalk_engine.contract import FEATURE_NAMES, ROAD_SUBTYPE
from crosswalk_engine.features import Roads, compute_features
from crosswalk_engine.projection import project_area_to_metres
from joblib import Parallel, delayed
from netalign import Params, align_to_network, compute_features_with, to_alignment
from pyproj import Transformer

from crosswalk.evaluation.holdout import RESERVED_HOLDOUT_DATASETS, V1_READ_DATASETS

BLOCK_M = 50.0
FEATS = list(FEATURE_NAMES)
SEG_COLS = ["id", "names", "class", "subclass", "subtype", "geometry"]


def _subclass(v):
    return v if isinstance(v, str) else None


def run_area(area, targets, segments, pairs, params=Params()):
    """targets: tkey, geom, names, class, subclass (metres); segments: sid, geom, ...;
    pairs: tkey, sid, plus anything to carry. Returns pairs with features and path info."""
    tree = shapely.STRtree(segments.geom.to_numpy())
    seg_idx = {s: i for i, s in enumerate(segments.sid)}
    tgt = targets.set_index("tkey")
    rows = []
    for tkey, P in pairs.groupby("tkey", sort=False):
        t_line = tgt.at[tkey, "geom"]
        cand = tree.query(t_line, predicate="dwithin", distance=BLOCK_M)
        cand = np.unique(np.concatenate([cand, [seg_idx[s] for s in P.sid if s in seg_idx]]))
        cand = cand.astype(int)
        lines = list(segments.geom.to_numpy()[cand])
        t0 = time.perf_counter()
        res = align_to_network(t_line, lines, params)
        dt = time.perf_counter() - t0
        on_path = {int(cand[i]): st for i, st in res.stretches.items()}
        n_path = len(on_path)
        for r in P.itertuples(index=False):
            j = seg_idx.get(r.sid)
            st = on_path.get(j) if j is not None else None
            rows.append(
                {
                    **r._asdict(),
                    "area": area,
                    "n_candidates": len(cand),
                    "n_on_path": n_path,
                    "off_fraction": res.off_fraction,
                    "hmm_s": dt,
                    "on_path": st is not None,
                    "path_points": st.n_points if st else 0,
                    "_align": None
                    if st is None
                    else to_alignment(st, t_line.length, segments.geom.iat[j].length),
                    "_j": j,
                }
            )
    D = pd.DataFrame(rows)
    D = D[D._j.notna()].reset_index(drop=True)
    j = D._j.astype(int).to_numpy()
    T = tgt.loc[D.tkey]
    ref = Roads(
        list(segments.geom.to_numpy()[j]),
        list(segments.names.to_numpy()[j]),
        list(segments["class"].to_numpy()[j]),
        [_subclass(v) for v in segments.subclass.to_numpy()[j]],
    )
    target = Roads(
        list(T.geom), list(T.names), list(T["class"]), [_subclass(v) for v in T.subclass]
    )
    e0 = compute_features(ref, target)
    n1 = compute_features_with(ref, target, list(D._align))
    # Sliced: the target cut to its stretch, so the pair compares the stretch with the
    # segment's part (target coverage is then 1 by construction).
    pieces, over = list(T.geom), []
    for k, a in enumerate(D._align):
        if a is None or (a.dataset_end_frac - a.dataset_start_frac) * pieces[k].length < 0.5:
            over.append(a)
            continue
        pieces[k] = create_subline(pieces[k], a.dataset_start_frac, a.dataset_end_frac)
        over.append(AlignmentResult(a.overture_start_frac, a.overture_end_frac, 0.0, 1.0,
                                    a.is_reversed))  # fmt: skip
    sliced = Roads(pieces, target.names, target.classes, target.subclasses)
    ns = compute_features_with(ref, sliced, over)
    D[[f"e0_{f}" for f in FEATS]] = e0.matrix
    D[[f"n1_{f}" for f in FEATS]] = n1.matrix
    D[[f"ns_{f}" for f in FEATS]] = ns.matrix
    for name, res in (("e0", e0), ("n1", n1)):
        a = np.array(
            [
                (x.dataset_start_frac, x.dataset_end_frac, x.overture_start_frac,
                 x.overture_end_frac, x.is_reversed) if x is not None else (np.nan,) * 5
                for x in res.alignments
            ],
            dtype=float,
        )  # fmt: skip
        D[[f"{name}_t0", f"{name}_t1", f"{name}_b0", f"{name}_b1", f"{name}_rev"]] = a
    D["target_length_m"] = shapely.length(np.array(list(T.geom)))
    D["base_length_m"] = shapely.length(segments.geom.to_numpy()[j])
    return D.drop(columns=["_align", "_j"])


# --------------------------------------------------------------------------------------
# Loaders: (area, targets, segments, pairs) per area, geometry in metres.


def _read_segments(path, bbox=None):
    t = pq.read_table(path, columns=[c for c in SEG_COLS if c in pq.read_schema(path).names])
    S = t.to_pandas()
    S = S[S.subtype.isna() | (S.subtype == ROAD_SUBTYPE)]
    S = S.rename(columns={"id": "sid"})
    S["geom"] = shapely.from_wkb(S.geometry.to_numpy())
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        b = shapely.bounds(S.geom.to_numpy())
        S = S[(b[:, 2] >= x0) & (b[:, 0] <= x1) & (b[:, 3] >= y0) & (b[:, 1] <= y1)]
    return S.drop(columns=["geometry"]).reset_index(drop=True)


def _project_lonlat(targets, segments):
    tg, sg = project_area_to_metres(targets.geom.to_numpy(), segments.geom.to_numpy())
    targets, segments = targets.assign(geom=tg), segments.assign(geom=sg)
    return targets[targets.geom.notna()], segments[segments.geom.notna()].reset_index(drop=True)


def _lonlat_area(target_file, seg_file, labels, area):
    """A city-style area: targets and segments in lon/lat files, labels (tkey, sid, ...)."""
    T = pd.read_parquet(target_file, columns=["id", "names", "class", "subclass", "geometry"])
    T = T[T.id.isin(set(labels.tkey))].rename(columns={"id": "tkey"})
    T["geom"] = shapely.from_wkb(T.geometry.to_numpy())
    T = T.drop(columns=["geometry"])
    # Segments near the labelled targets only (0.01 degree margin is over 50 m everywhere
    # these datasets are).
    b = shapely.bounds(T.geom.to_numpy())
    bbox = (b[:, 0].min() - 0.01, b[:, 1].min() - 0.01, b[:, 2].max() + 0.01, b[:, 3].max() + 0.01)
    S = _read_segments(seg_file, bbox)
    T, S = _project_lonlat(T, S)
    return area, T.reset_index(drop=True), S, labels[labels.tkey.isin(set(T.tkey))]


def city_areas():
    data = Path(os.environ["CROSSWALK_DATA"]) / "snapshots" / "S1"
    C = pd.read_parquet(Path(os.environ["PHYS_DATA"]) / "city.parquet")
    excluded = V1_READ_DATASETS | RESERVED_HOLDOUT_DATASETS  # the city frame of city_frame.py
    assert not set(C.dataset) & excluded
    C = C.rename(columns={"target_id": "tkey", "gers_id": "sid"})
    keep = ["tkey", "sid", "y", "label", "dataset", "region", "seg_group", "type_group"]
    for ds, L in C.groupby("dataset"):
        yield (
            ds,
            data / f"{ds}_v1.0.parquet",
            data / f"{ds}_overture_segments_v1.0.parquet",
            L[keep].reset_index(drop=True),
        )


def thrissur_labels():
    lab = Path(os.environ["THR_LABELS"])
    verdicts = json.loads((lab / "thr_verdicts.json").read_text())
    rows = []
    for line in (lab / "thr_selection.md").read_text().splitlines():
        m = re.match(r"\| (thr-\d+) \| (.*?) \| `(.*?)` \| `(.*?)` \|", line)
        if m:
            case, stratum, tkey, sid = m.groups()
            v = verdicts[case]
            rows.append(
                {"case": case, "stratum": stratum, "tkey": tkey, "sid": sid, "verdict": v,
                 "y": {"m": 1, "n": 0}.get(v, -1)}
            )  # fmt: skip
    return pd.DataFrame(rows)


def thrissur_areas():
    d = Path(os.environ["THRISSUR_DATA"])
    L = thrissur_labels()
    yield (
        "in_thrissur_pmgsy_roads",
        d / "in_thrissur_pmgsy_roads_v1.0.parquet",
        d / "in_thrissur_pmgsy_roads_overture_segments_v1.0.parquet",
        L,
    )


def _osm_area(area, P, epsg, phys):
    """An OSM area: targets as stored in the pair set (metres), all road segments of the
    area's Overture extract projected to the same EPSG."""
    T = P.drop_duplicates("tkey")[["tkey", "target_wkb", "target_name", "target_class",
                                   "target_subclass"]]  # fmt: skip
    T = T.rename(columns={"target_name": "names", "target_class": "class",
                          "target_subclass": "subclass"})  # fmt: skip
    T["geom"] = shapely.from_wkb(T.target_wkb.to_numpy())
    T = T.drop(columns=["target_wkb"]).reset_index(drop=True)
    S = _read_segments(phys / "overture" / f"{area}_segment.parquet")
    tr = Transformer.from_crs(4326, int(epsg), always_xy=True)
    S["geom"] = shapely.transform(
        S.geom.to_numpy(), lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1]))
    )  # noqa: E501
    keep = [c for c in ("tkey", "sid", "y", "region", "kind", "label", "source", "why") if c in P]
    return area, T, S, P[keep].reset_index(drop=True)


def osm_areas(which):
    phys = Path(os.environ["PHYS_DATA"])
    if which == "drift":
        P = pd.read_parquet(phys / "pairs_drift_new.parquet")
        P["tkey"] = P.way_id.astype(str)
    else:
        P = pd.read_parquet(phys / "pairs_chain.parquet")
        P = P[P.truth >= 0]
        P["y"] = P.truth.astype(int)
        P["tkey"] = P.target_id
    P = P.rename(columns={"gers_id": "sid"})
    for area, A in P.groupby("area"):
        yield area, A, int(A.epsg.iloc[0]), phys


def _city_job(ds, tf, sf, L):
    return run_area(*_lonlat_area(tf, sf, L, ds))


def _osm_job(area, A, epsg, phys):
    return run_area(*_osm_area(area, A, epsg, phys))


def main():
    which, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    if which in ("city", "thrissur"):
        jobs = [
            delayed(_city_job)(*a) for a in (city_areas() if which == "city" else thrissur_areas())
        ]  # noqa: E501
    else:
        jobs = [delayed(_osm_job)(*a) for a in osm_areas(which)]
    t0 = time.time()
    parts = Parallel(n_jobs=workers, verbose=5)(jobs)
    D = pd.concat(parts, ignore_index=True)
    D.to_parquet(out)
    print(which, len(D), "pairs,", D.tkey.nunique(), "targets,", f"{time.time() - t0:.0f}s;",
          "on path", int(D.on_path.sum()))  # fmt: skip


if __name__ == "__main__":
    main()
