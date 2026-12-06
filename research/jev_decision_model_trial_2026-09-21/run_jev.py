"""Run jev over the labeled pair corpus. Resumable JSONL cache, concurrent."""

import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.path.insert(
    0, "/tmp/claude-1000/-home-brad-dev-crosswalk/707fae63-a2ca-4932-a31e-a10e609bb3d0/scratchpad"
)
from jev_client import decide

from crosswalk.config import FEATURE_COLUMNS

HERE = os.path.dirname(__file__)
CORPUS = os.path.join(HERE, "corpus.parquet")
OUTJSONL = os.path.join(HERE, "jev_results.jsonl")

ATTRS = [
    "ref_names",
    "target_names",
    "ref_class",
    "target_class",
    "ref_subclass",
    "target_subclass",
    "ref_is_intersection",
    "target_is_intersection",
    "ref_is_dead_end",
    "target_is_dead_end",
]

RUBRIC = {
    "true": (
        "The reference and target represent the SAME physical traveled way with the same "
        "network role. Differing segmentation, segment length, names and class tags are fine; "
        "one centerline may cover only part of the other (asymmetric coverage is normal). "
        "A short same-direction overlap on the same roadway still counts."
    ),
    "false": (
        "They represent DIFFERENT physical features or roles: a laterally separate parallel "
        "carriageway, a frontage/service road, a sidewalk or separated cycle track beside the "
        "road, a perpendicular cross street, or a mere endpoint touch at a junction."
    ),
}


def build_state(row):
    st = {}
    attrs = {}
    for c in ATTRS:
        v = row.get(c)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        attrs[c] = bool(v) if isinstance(v, (bool,)) else (v if isinstance(v, str) else float(v))
    if attrs:
        st["attributes"] = attrs
    feats = {}
    for c in FEATURE_COLUMNS:
        v = row.get(c)
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isnan(fv) or math.isinf(fv):
            continue
        feats[c] = round(fv, 4)
    st["geometric_and_semantic_features"] = feats
    return st


QUESTIONS = {
    "same_road": {
        "type": "noul",
        "instructions": (
            "Do the reference and target road segments represent the same physical "
            "traveled way? Judge from the supplied features and attributes only."
        ),
        "criteria": RUBRIC,
    },
    "decision": {
        "type": "choice",
        "instructions": "Choose the conflation label for this candidate pair.",
        "criteria": {
            "match": RUBRIC["true"],
            "no_match": RUBRIC["false"],
            "unsure": "The supplied evidence cannot reliably determine physical identity or role.",
        },
    },
}


def key(r):
    return f"{r['dataset']}|{r['gers_id']}|{r['target_id']}"


def main(limit=None, workers=16):
    df = pd.read_parquet(CORPUS)
    if limit:
        df = df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), limit // 2), random_state=0)
        )
    done = set()
    if os.path.exists(OUTJSONL):
        for line in open(OUTJSONL):  # noqa: SIM115
            try:  # noqa: SIM105
                done.add(json.loads(line)["key"])
            except Exception:
                pass
    rows = [r for _, r in df.iterrows() if key(r) not in done]
    print(f"corpus {len(df)}, cached {len(done)}, to run {len(rows)}")
    lock = threading.Lock()
    fh = open(OUTJSONL, "a")  # noqa: SIM115
    cost = [0.0]
    errs = [0]
    t0 = time.time()

    def work(r):
        try:
            out = decide(build_state(r), QUESTIONS)
        except Exception:
            with lock:
                errs[0] += 1
            return
        a = out.get("answers", {})
        rec = {
            "key": key(r),
            "dataset": r["dataset"],
            "gers_id": r["gers_id"],
            "target_id": r["target_id"],
            "label": r["label"],
            "noul": a.get("same_road", {}).get("noul"),
            "choice": a.get("decision", {}).get("choice"),
            "probs": a.get("decision", {}).get("probabilities"),
            "confidence": a.get("decision", {}).get("confidence"),
            "usage": out.get("usage", {}),
        }
        with lock:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            cost[0] += float(out.get("usage", {}).get("cost") or 0)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, r) for r in rows]
        for i, _ in enumerate(as_completed(futs), 1):
            if i % 250 == 0:
                print(
                    f"  {i}/{len(rows)}  ${cost[0]:.4f}  errs={errs[0]}  {time.time() - t0:.0f}s",
                    flush=True,
                )
    fh.close()
    print(f"done. cost ${cost[0]:.4f}, errors {errs[0]}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit=lim)
