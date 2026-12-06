"""Run jev on whole stitch groups: all edges in one call, one noul per edge."""

import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(
    0, "/tmp/claude-1000/-home-brad-dev-crosswalk/707fae63-a2ca-4932-a31e-a10e609bb3d0/scratchpad"
)
from jev_client import decide

HERE = os.path.dirname(__file__)
ARM = sys.argv[1] if len(sys.argv) > 1 else "blind"
OUT = os.path.join(HERE, f"stitch_jev_{ARM}.jsonl")

EDGE_FIELDS = [
    "confidence",
    "aligned_length_m",
    "ref_length_m",
    "target_length_m",
    "ref_coverage",
    "target_coverage",
    "degree_ref",
    "degree_tgt",
    "is_bridge",
    "is_sliver",
    "corridor_ref",
    "corridor_tgt",
    "ref_class",
    "target_class",
    "name_jaro_winkler",
    "has_name_ref",
    "has_name_target",
    "lateral_offset_m",
    "has_parallel_sibling_ref",
    "likely_representation_mismatch",
    "hausdorff_distance_m",
    "heading_delta",
    "crossing_angle_min_ref",
    "shared_endpoint_count",
]
GROUP_FIELDS = [
    "match_type",
    "num_refs",
    "num_targets",
    "n_edges",
    "n_corridors",
    "n_assignment_components",
    "largest_biconnected_block",
    "oversized_group",
]

RUBRIC = {
    "true": (
        "KEEP: this edge belongs in the final assignment. The reference and target are the same "
        "physical traveled way with the same network role, AND the edge does not lose a real "
        "assignment conflict to a better-supported edge in this group. Legitimate M:N structure "
        "from differing segmentation is kept — do not prefer a smaller set merely because it is "
        "simpler. A supported short same-way edge may remain as a junction anchor."
    ),
    "false": (
        "DROP: either the pair is not the same physical feature or role (parallel carriageway, "
        "frontage road, sidewalk or separated cycle track beside the road, perpendicular cross "
        "street, or a sliver that merely clips a corner at a junction), or it is a same-identity "
        "edge that loses a genuine assignment conflict to a better-supported competing edge."
    ),
}


def clean(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, str):
        return v
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    except (TypeError, ValueError):
        return str(v)


def build(group_df, arm):
    g0 = group_df.iloc[0]
    meta = {k: clean(g0.get(k)) for k in GROUP_FIELDS if clean(g0.get(k)) is not None}
    edges, qs, idmap = [], {}, {}
    for i, (_, r) in enumerate(group_df.iterrows(), 1):
        eid = f"e{i}"
        idmap[eid] = (r["ref_id"], r["target_id"])
        e = {
            "edge": eid,
            "ref": f"R{int(r['ref_idx'])}" if pd.notna(r.get("ref_idx")) else "R?",
            "target": f"T{int(r['target_idx'])}" if pd.notna(r.get("target_idx")) else "T?",
        }
        for k in EDGE_FIELDS:
            v = clean(r.get(k))
            if v is not None:
                e[k] = v
        if arm == "informed":
            e["optimizer_selected"] = bool(r.get("selected"))
        edges.append(e)
        qs[eid] = {
            "type": "noul",
            "instructions": (
                f"Should edge {eid} (ref {e['ref']} -> target {e['target']}) be KEPT "
                f"in the final assignment for this group?"
            ),
            "criteria": RUBRIC,
        }
    state = {"group": meta, "edges": edges}
    if arm == "informed":
        state["note"] = (
            "optimizer_selected is the current optimizer's proposal. It is context only, "
            "often but not always correct, and never makes an edge correct by itself."
        )
    return state, qs, idmap


def main(workers=12):
    df = pd.read_parquet(os.path.join(HERE, "stitch_edges.parquet"))
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):  # noqa: E741, SIM115
            try:  # noqa: SIM105
                done.add(json.loads(l)["group_id"])
            except Exception:
                pass
    groups = [(gid, d) for gid, d in df.groupby("group_id") if gid not in done]
    print(f"arm={ARM} groups to run: {len(groups)} (cached {len(done)})")
    lock = threading.Lock()
    fh = open(OUT, "a")  # noqa: SIM115
    cost = [0.0]
    errs = [0]
    t0 = time.time()

    def work(gid, gdf):
        state, qs, idmap = build(gdf, ARM)
        try:
            out = decide(state, qs)
        except Exception as e:
            with lock:
                errs[0] += 1
                if errs[0] <= 3:
                    print("  ERR", str(e)[:160])
            return
        ans = out.get("answers", {})
        rec = {
            "group_id": gid,
            "dataset_id": gdf.iloc[0]["dataset_id"],
            "edges": [
                {"ref_id": idmap[k][0], "target_id": idmap[k][1], "noul": v.get("noul")}
                for k, v in ans.items()
                if k in idmap
            ],
            "usage": out.get("usage", {}),
        }
        with lock:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            cost[0] += float(out.get("usage", {}).get("cost") or 0)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, g, d) for g, d in groups]
        for i, _ in enumerate(as_completed(futs), 1):
            if i % 100 == 0:
                print(
                    f"  {i}/{len(groups)} ${cost[0]:.4f} errs={errs[0]} {time.time() - t0:.0f}s",
                    flush=True,
                )
    fh.close()
    print(f"done arm={ARM}: ${cost[0]:.4f}, errors {errs[0]}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
