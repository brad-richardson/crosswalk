"""Arm D (design sections 4 and 6, stopping rule 5): E5's twin with the E6 tag, on arm B's linking.

A label row is tagged when its segment is a member of an accepted run (the segment-pairing
detector, tag v4; members include legs and tapers), its city line passes the centre gate
against a virtual piece that segment belongs to, and its offset is 2-10 m. No model score is
used. The twin is E5's recipe (``e5.cmd_e5_pairs``, ``e5.cmd_e5_links``) with these tags and its
own output folder; arm D is then arm B's linking (``entity.run_city``) with the twin's calibrated
probabilities on the real pairs and on the virtual rows.

    nice -n 10 uv run python $V armd_tag --data-dir DATA   # DATA: a checkout's data/
    nice -n 10 uv run python $V armd_pairs                 # LORO out-of-fold, 5 seeds
    nice -n 10 uv run python $V armd_links                 # twin models; #574's linking
    nice -n 10 uv run python $V armd_arms                  # arm B's linking on the twin

Nothing is written to ``labels/``: the tags are a research table in ``out/armd/``. The label
frame leaves test-tile rows out (``load_eval_frame``), so no test-tile row is tagged or scored.
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ARMD = OUT / "armd"
CROP_M = 600.0  # the network kept around each labelled segment for run detection
RADIUS_M = 50.0  # vscore's candidate radius


# --- tagging ---------------------------------------------------------------------------------


def tag_dataset(dataset: str, rows: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Member, centre gate and one-way for each label row of one dataset."""
    import geopandas as gpd
    import segruns
    import virtual
    from chains import _names
    from common import PROFILE_POINTS, profiles, reeval, segment_oneway
    from crosswalk_engine.projection import project_area_to_metres
    from entity import CENTRE_SHARE, _tol_centre

    from crosswalk.evaluation.engine_stitch import find_pairs

    out = rows[["row"]].copy()
    for col in ("segment_found", "road_found", "oneway", "member", "centre_ok"):
        out[col] = False
    out["n_pieces"] = 0
    out["centre_share"] = np.nan
    pr = reeval()
    try:
        roads, segments = pr.load_networks(data_dir, dataset)
    except Exception as error:  # noqa: BLE001 - a dataset without raw files is reported
        out["error"] = str(error)[:200]
        return out
    seg_pos = {s: i for i, s in enumerate(segments["id"])}
    road_pos = {r: i for i, r in enumerate(roads["id"])}
    s_full = np.array([seg_pos.get(str(g), -1) for g in rows["gers_id"]])
    r_full = np.array([road_pos.get(str(t), -1) for t in rows["target_id"]])
    out["segment_found"] = s_full >= 0
    out["road_found"] = r_full >= 0
    if not (s_full >= 0).any():
        return out
    # Crop both networks around the labelled segments, then project the crop together.
    road_m, seg_m = project_area_to_metres(roads.geometry.to_numpy(), segments.geometry.to_numpy())
    labelled = np.unique(s_full[s_full >= 0])
    area = shapely.union_all(shapely.buffer(seg_m[labelled], CROP_M))
    seg_keep = np.flatnonzero(shapely.intersects(seg_m, area))
    road_keep = np.unique(r_full[r_full >= 0])
    segs = segments.iloc[seg_keep].reset_index(drop=True)
    rds = roads.iloc[road_keep].reset_index(drop=True)
    rl, sl = project_area_to_metres(rds.geometry.to_numpy(), segs.geometry.to_numpy())
    crop_seg = {int(s): i for i, s in enumerate(seg_keep)}
    crop_road = {int(r): i for i, r in enumerate(road_keep)}
    s_idx = np.array([crop_seg.get(int(s), -1) for s in s_full])
    r_idx = np.array([crop_road.get(int(r), -1) for r in r_full])
    low = lambda c: segs[c].fillna("").astype(str).str.lower().to_numpy()  # noqa: E731
    travel = segment_oneway(segs)
    out["oneway"] = np.where(s_idx >= 0, travel[np.maximum(s_idx, 0)] != 0, False)
    net = segruns.Network(sl, travel, _names(segs), low("class"), low("subclass"))
    o = segruns.TAGS["v4"]
    D = segruns.detect(net, o)
    R, M, TP, T, SD = segruns.build_runs(net, D)
    if not len(R):
        return out
    R["accepted"] = segruns.accept(R, o)
    R["test_tile"] = False  # the label frame has no test-tile rows; pieces only tag rows
    found = {"runs": R, "members": M, "tapers": TP, "samples": T, "sides": SD, "detect": D}
    VV = virtual.build(found, net, rds, segs)
    P, MM = VV["pieces"], VV["members"]
    if not len(P):
        return out
    pieces_of = MM.groupby("seg")["vid"].apply(list).to_dict()
    member = np.array([s in pieces_of for s in s_idx])
    out["member"] = member
    out["n_pieces"] = [len(pieces_of.get(s, [])) for s in s_idx]
    # Candidates as vscore finds them (within 50 m), only for the label rows' own pieces.
    want = {
        (str(rds["id"].iat[r]), v)
        for s, r in zip(s_idx, r_idx, strict=True)
        if s in pieces_of and r >= 0
        for v in pieces_of[s]
    }
    if not want:
        return out
    Pi = P.set_index("vid")
    used = sorted({v for _, v in want})
    vseg = gpd.GeoDataFrame(
        {
            "id": used,
            "names": Pi.loc[used, "names"].to_numpy(),
            "class": Pi.loc[used, "class"].to_numpy(),
            "subclass": np.full(len(used), None, dtype=object),
        },
        geometry=gpd.GeoSeries(Pi.loc[used, "geometry"].to_numpy(), crs=4326),
    )
    need = sorted({r for r, _ in want})
    pairs = find_pairs(rds[rds["id"].isin(need)].reset_index(drop=True), vseg, RADIUS_M)
    pairs = pairs[[k in want for k in zip(pairs["id"], pairs["base_id"])]].reset_index(drop=True)
    if not len(pairs):
        return out
    spans = pr._features(pairs)[0]
    road_row = {k: i for i, k in enumerate(rds["id"])}
    line_r = rl[pairs["id"].map(road_row).to_numpy()]
    line_v = Pi.loc[pairs["base_id"], "geometry_m"].to_numpy()
    hg = Pi.loc[pairs["base_id"], "half_gap"].to_numpy(float)
    rlen = shapely.length(line_r)
    a, b = np.nan_to_num(spans[:, 0], nan=0.0), np.nan_to_num(spans[:, 1], nan=1.0)
    t0, t1 = np.minimum(a, b) * rlen, np.maximum(a, b) * rlen
    off, beyond = profiles(line_r, t0, t1, line_v, PROFILE_POINTS)
    share = ((np.abs(off) <= _tol_centre(hg)[:, None]) & ~beyond).mean(axis=1)
    best = (
        pd.DataFrame({"id": pairs["id"], "vid": pairs["base_id"], "share": share})
        .groupby(["id", "vid"])["share"]
        .max()
        .to_dict()
    )
    shares = np.full(len(rows), np.nan)
    for k, (s, r) in enumerate(zip(s_idx, r_idx, strict=True)):
        if s < 0 or r < 0 or s not in pieces_of:
            continue
        got = [best[(rds["id"].iat[r], v)] for v in pieces_of[s] if (rds["id"].iat[r], v) in best]
        if got:
            shares[k] = max(got)
    out["centre_share"] = shares
    out["centre_ok"] = np.nan_to_num(shares, nan=0.0) >= CENTRE_SHARE
    return out


def _tag_job(job: tuple) -> pd.DataFrame:
    from common import log

    dataset, group, data_dir = job
    result = tag_dataset(dataset, group, data_dir)
    log(f"{dataset}: {int(result['member'].sum())} of {len(group)} label rows on a run member")
    return result


def cmd_tag(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor

    import e5

    frame, _ = e5.eval_frame()
    meta = frame.meta.reset_index(drop=True).copy()
    meta["row"] = np.arange(len(meta))
    meta["offset_m"] = frame.X[:, list(frame.feature_names).index("lateral_offset_m")]
    jobs = [(d, g, args.data_dir) for d, g in meta.groupby("dataset")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        parts = list(pool.map(_tag_job, jobs))
    tags = meta.set_index("row").join(pd.concat(parts).set_index("row").sort_index())
    lo, hi = e5.TAG_OFFSET_M
    tags["band"] = (tags["offset_m"] >= lo) & (tags["offset_m"] <= hi)
    tags["tag"] = tags["member"] & tags["centre_ok"] & tags["band"]
    # e5.report_bands reads these two: here "paired" means "a member of a run"
    tags["in_sibling_pair"] = tags["member"]
    ARMD.mkdir(parents=True, exist_ok=True)
    tags.drop(columns=["seg_group"], errors="ignore").to_parquet(ARMD / "tags.parquet")
    report_tags(tags, args.e5_tags)


def report_tags(tags: pd.DataFrame, e5_tags: Path | None = None) -> None:
    found = tags["segment_found"] & tags["road_found"]
    steps = [
        ("label rows", np.ones(len(tags), dtype=bool)),
        ("segment and road found", found),
        ("segment a run member", found & tags["member"]),
        ("city line passes the centre gate", found & tags["member"] & tags["centre_ok"]),
        ("offset 2-10 m: tagged", tags["tag"]),
    ]
    rows = [
        {
            "step": name,
            "match": int((m & (tags["label"] == "match")).sum()),
            "no_match": int((m & (tags["label"] != "match")).sum()),
        }
        for name, m in steps
    ]
    T = pd.DataFrame(rows)
    print(T.to_string(index=False))
    T.to_csv(ARMD / "tag_steps.csv", index=False)
    by = tags[tags["tag"]].groupby(["dataset", "label"]).size().unstack(fill_value=0)
    by.to_csv(ARMD / "tags_by_dataset.csv")
    print(by.to_string())
    s = tags[found & tags["member"] & tags["centre_ok"]]
    bands = pd.cut(s["offset_m"], [-np.inf, 2, 5, 10, np.inf], labels=["<2", "2-5", "5-10", ">10"])
    print(s.groupby([bands, "label"], observed=False).size().unstack(fill_value=0).to_string())
    if e5_tags is not None and Path(e5_tags).exists():
        E = pd.read_parquet(e5_tags)
        assert (E["gers_id"].astype(str).to_numpy() == tags["gers_id"].astype(str).to_numpy()).all()
        d, e = tags["tag"].to_numpy(bool), E["tag"].to_numpy(bool)
        y = tags["label"].to_numpy() == "match"
        cmp = {
            "e5_tagged_match": int((e & y).sum()),
            "d_tagged_match": int((d & y).sum()),
            "both_match": int((d & e & y).sum()),
            "d_only_match": int((d & ~e & y).sum()),
            "e5_only_match": int((~d & e & y).sum()),
            "e5_tagged_no_match": int((e & ~y).sum()),
            "d_tagged_no_match": int((d & ~y).sum()),
            "d_only_match_two_way": int((d & ~e & y & ~tags["oneway"].to_numpy(bool)).sum()),
            "d_only_match_e5_not_paired": int(
                (d & ~e & y & ~E["in_sibling_pair"].to_numpy(bool)).sum()
            ),
            "d_only_match_e5_not_between": int(
                (
                    d & ~e & y & E["in_sibling_pair"].to_numpy(bool) & ~E["between"].to_numpy(bool)
                ).sum()
            ),
            "e5_only_match_not_member": int((~d & e & y & ~tags["member"].to_numpy(bool)).sum()),
            "e5_only_match_member_not_centred": int(
                (
                    ~d & e & y & tags["member"].to_numpy(bool) & ~tags["centre_ok"].to_numpy(bool)
                ).sum()
            ),
        }
        (ARMD / "tags_vs_e5.json").write_text(json.dumps(cmp, indent=1))
        print(json.dumps(cmp, indent=1))


# --- training: E5's commands with the arm D tags -----------------------------------------------


@contextlib.contextmanager
def _e5_folder():
    """Point E5's module at out/armd/ so its commands read these tags and write here."""
    import e5

    original = e5.E5
    e5.E5 = ARMD
    try:
        yield e5
    finally:
        e5.E5 = original


def cmd_pairs(args: argparse.Namespace) -> None:
    with _e5_folder() as e5:
        e5.cmd_e5_pairs(args)


def cmd_links(args: argparse.Namespace) -> None:
    import multiprocessing

    # E5's link step reads its folder in pool workers: fork them so they see out/armd/
    # (Python 3.14 starts them with forkserver, which would reload E5's own folder).
    multiprocessing.set_start_method("fork", force=True)
    with _e5_folder() as e5:
        e5.cmd_e5_links(args)


# --- arm D: arm B's linking on the twin ---------------------------------------------------------


def _twin_probs(dataset: str) -> dict:
    """seed -> (real pairs, virtual rows) calibrated twin probabilities."""
    import vscore
    from common import SEEDS, reeval, reeval_out
    from crosswalk_engine.contract import MODEL_FEATURE_NAMES

    cols = [f"f:{n}" for n in MODEL_FEATURE_NAMES]
    real = pd.read_parquet(reeval_out() / "cands" / dataset / "pairs.parquet", columns=cols)
    real = real.to_numpy(float)
    virt = vscore.city_scores(dataset)[cols].to_numpy(float)
    region = reeval().region_of(dataset)
    out = {}
    with _e5_folder() as e5:
        for seed in SEEDS:
            model = e5._twin_model(region, seed)
            out[seed] = tuple(
                model.calibrate(model.predict_raw_scores(m)) if len(m) else np.zeros(0)
                for m in (real, virt)
            )
    return out


def _arms_city(dataset: str) -> list[dict]:
    import entity

    return entity.run_city(dataset, arms=("D",), probs=_twin_probs(dataset))


def cmd_arms(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for city in pool.map(_arms_city, args.cities) for r in city]
    ARMD.mkdir(parents=True, exist_ok=True)
    (ARMD / "arms.json").write_text(json.dumps(rows, default=str))
    report_arms(rows)


def report_arms(rows: list[dict]) -> None:
    """Arm D against arm A (and arm B's run for reference), per dataset and seed."""
    D = pd.DataFrame(rows)
    B = pd.DataFrame(json.loads((OUT / "entity" / "arms.json").read_text()))
    B = B[B["arm"] == "B"]
    keys = ["dataset", "seed"]
    cols = ["no", "match", "competing", "links"]
    J = D[keys + cols + ["a_no", "a_match", "a_competing", "fits", "via_virtual"]].merge(
        B[keys + cols].rename(columns={c: f"b_{c}" for c in cols}), on=keys
    )
    J.to_csv(ARMD / "arms_by_city_seed.csv", index=False)
    per_seed = J.groupby("seed")[
        [
            "a_no",
            "b_no",
            "no",
            "a_match",
            "b_match",
            "match",
            "a_competing",
            "b_competing",
            "competing",
            "b_links",
            "links",
        ]
    ].sum()
    print(per_seed.to_string())
    print(per_seed.mean().round(1).to_string())
    per_city = J.groupby("dataset")[["a_no", "b_no", "no", "a_match", "b_match", "match"]].mean()
    print(per_city.round(1).to_string())
    per_seed.to_csv(ARMD / "arms_by_seed.csv")


STEPS = {
    "armd_tag": cmd_tag,
    "armd_pairs": cmd_pairs,
    "armd_links": cmd_links,
    "armd_arms": cmd_arms,
}
