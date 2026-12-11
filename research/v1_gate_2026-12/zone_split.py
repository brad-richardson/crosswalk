"""Split the v1.0 holdout read by the short-overlap zone (a diagnostic after the read, not a gate).

The read (``read_holdout.py``) ran once on 2026-12-11 and its verdict, CONDITIONAL, stands.
This script re-scores the same frozen keys with the same twin to answer one question: how much
of the recall shortfall comes from pairs that the December rules, and the engine's link picker,
treat as junction slices?

The zone is an aligned overlap under 10 m that covers under half of both lines, the shape MI-3
and ``crosswalk_engine.links`` rules 1-2 mostly drop; it has no junction test of its own. Most
development matches in the zone were relabelled ``no_match`` in December 2026; the holdout's
labels date from January and February 2026, and many in the zone are ``match``.

    uv run python research/v1_gate_2026-12/zone_split.py [--twin DIR] [--out OUT.json]

It changes no file under ``labels/`` and does not touch the read's result file. It prints and
writes aggregates only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dev_reference as dev  # noqa: E402
import read_holdout as rh  # noqa: E402

ZONE_LENGTH_M = 10.0
ZONE_COVERAGE = 0.5


def in_zone(X: np.ndarray, names: list[str]) -> np.ndarray:
    length = X[:, names.index("aligned_length_m")]
    cover = np.maximum(X[:, names.index("ref_coverage")], X[:, names.index("target_coverage")])
    return (length < ZONE_LENGTH_M) & (cover < ZONE_COVERAGE)


def statistics(df: pd.DataFrame) -> dict:
    table, mac = rh.region_statistics(df, "probability")
    boot = rh.bootstrap_precision(table)
    keep = ["region", "n", "precision", "recall", "mcc", "wrong", "missed"]
    return {
        "macro": {k: mac[k] for k in ("precision", "recall", "mcc")},
        "lower90": boot["lower90"],
        "per_region": table[keep].to_dict("records"),
        "pairs": int(len(df)),
        "matches": int(df["y"].sum()),
    }


def development_zone(names: list[str]) -> dict:
    frame, _ = dev.load_frames()  # development labels: holdout and reserved left out
    zone = in_zone(frame.X, names)
    label = frame.meta["label"].to_numpy()
    return {
        "pairs": int(len(label)),
        "zone_pairs": int(zone.sum()),
        "zone_matches": int((zone & (label == "match")).sum()),
        "zone_no_matches": int((zone & (label == "no_match")).sum()),
        "matches": int((label == "match").sum()),
    }


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--twin", type=Path, default=rh.REPO / rh.DEFAULT_TWIN)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.out is not None:
        out_path = args.out.resolve()
        labels_dir = (rh.REPO / "labels").resolve()
        if out_path == rh.RESULT.resolve() or out_path.is_relative_to(labels_dir):
            raise SystemExit(
                f"refusing to write {args.out}: it is the read's result or under labels/"
            )

    from crosswalk_engine.model import MatchModel

    rh.check_versions()
    names = dev.feature_names()
    model = MatchModel.load(*rh.twin_files(args.twin))
    X, df, counts = rh.load_holdout(rh.REPO)
    df["probability"] = model.calibrate(model.predict_raw_scores(X))
    zone = in_zone(X, names)
    predicted = df["probability"].to_numpy() >= dev.THRESHOLD
    y = df["y"].to_numpy() == 1

    out = {
        "note": "diagnostic after the one-time read; the read's verdict (CONDITIONAL) stands",
        "zone": f"aligned_length_m < {ZONE_LENGTH_M:g} and both coverages < {ZONE_COVERAGE:g}",
        "operating_point": f"calibrated probability >= {dev.THRESHOLD}",
        "counts": counts,
        "holdout_zone": {
            "pairs": int(zone.sum()),
            "matches": int((zone & y).sum()),
            "matches_predicted_match": int((zone & y & predicted).sum()),
            "no_matches_predicted_match": int((zone & ~y & predicted).sum()),
            "by_region": {
                r: {"pairs": int(g.size), "matches": int(g.sum())}
                for r, g in df.loc[zone, ["region", "y"]].groupby("region")["y"]
            },
        },
        "development_zone": development_zone(names),
        "all": statistics(df),
        "outside_zone": statistics(df.loc[~zone].reset_index(drop=True)),
    }
    if args.out:
        args.out.write_text(json.dumps(rh._clean(out), indent=2) + "\n")
    for k in ("all", "outside_zone"):
        m = out[k]["macro"]
        print(
            f"{k:13s} precision {m['precision']:.3f} (lower90 {out[k]['lower90']:.3f})"
            f"  recall {m['recall']:.3f}  mcc {m['mcc']:.3f}  pairs {out[k]['pairs']}"
        )
    print("holdout zone:", out["holdout_zone"])
    print("development zone:", out["development_zone"])
    return out


if __name__ == "__main__":
    main()
