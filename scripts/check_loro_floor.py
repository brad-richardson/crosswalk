"""Accuracy floor for the engine recipe, out of region (CI job ``accuracy-floor``).

Reads the newest ``crosswalk eval --scheme loro --feature-set spark --seed 42`` run
under ``--output`` and compares it with the pinned baseline in
``eval/baselines/loro_spark_seed42.json``. A wrong match is a no-match label with a raw
out-of-fold score >= 0.5. Wrong matches are gated; missed matches are reported, and only
F1 limits them.

Exit codes:
  0  within the margin
  1  regression: wrong matches rose, or F1 fell, past the margin (or F1 isn't finite)
  2  baseline is stale: an input that moves the numbers differs from the baseline's
     (``PINNED``: labels, stored feature values, OSM training rows, regions, the
     feature list, ``FEATURE_VERSION``, XGBoost parameters, xgboost and numpy versions,
     platform). Re-pin in the same PR with ``--write`` from the CI job's
     ``loro-floor-run`` artifact; docs/RETRAINING.md has the review rule. A stale
     result also says whether the run is within the old limits.

    uv run python scripts/check_loro_floor.py --output <unzipped loro-floor-run>
    uv run python scripts/check_loro_floor.py --output <unzipped loro-floor-run> --write
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import pandas as pd

BASELINE = Path("eval/baselines/loro_spark_seed42.json")
RUN_GLOB = "harness/*_loro_spark"
THRESHOLD = 0.5
#: The CI runner's platform (ubuntu-latest). --write refuses runs from anywhere else.
CI_PLATFORM = "Linux-x86_64"
# Approved by Brad on 2026-12-12. Seeds 42-51 on that day's labels gave wrong 182-197
# (sd 4.3) and F1 0.8783-0.8820 (sd 0.0012). --write keeps the baseline's own margin.
DEFAULT_MARGIN = {
    "wrong_max_increase": 10,
    "f1_max_drop": 0.006,
    "approved": "Brad, 2026-12-12",
}
# Fields that must match the baseline for the comparison to mean anything.
PINNED = (
    "scheme",
    "feature_set",
    "first_seed",
    "n_seeds",
    "labels_sha256",
    "features_sha256",
    "osm_rows_sha256",
    "regions_sha256",
    "feature_list_sha256",
    "feature_version",
    "osm_training_rows",
    "xgboost_version",
    "numpy_version",
    "platform",
)


def latest_run(output: Path) -> Path:
    runs = sorted(output.glob(RUN_GLOB))
    if not runs:
        sys.exit(f"No loro/spark run under {output}/harness")
    return runs[-1]


def measure(run: Path) -> dict:
    summary = json.loads((run / "summary.json").read_text())
    oof = pd.read_parquet(run / "oof.parquet")
    scored = oof[oof["p"].notna()]
    pred = scored["p"] >= THRESHOLD
    no_match, match = scored["label"] == 0, scored["label"] == 1
    by_ds = (pred & no_match).groupby(scored["dataset"]).sum().astype(int)
    return {
        **{k: summary.get(k) for k in PINNED},
        "xgb_params": summary["xgb_params"],
        "source_commit": summary.get("source_commit"),
        "tracked_dirty": summary.get("tracked_dirty"),
        "n_labels": len(scored),
        "n_unscored": int(summary["n_unscored"]),
        "n_datasets": int(summary["n_datasets"]),
        "n_regions": int(summary["n_regions"]),
        "wrong": int((pred & no_match).sum()),
        "missed": int((~pred & match).sum()),
        "f1": float(summary["pooled"]["f1"]),
        "wrong_by_dataset": {k: int(v) for k, v in by_ds.items() if v},
    }


def stale_reasons(base: dict, run: dict) -> list[str]:
    out = [
        f"{k}: baseline {base.get(k)!r}, run {run[k]!r}" for k in PINNED if base.get(k) != run[k]
    ]
    if base["xgb_params"] != run["xgb_params"]:
        out.append("xgb_params differ from the baseline's")
    if run["n_unscored"]:
        out.append(f"{run['n_unscored']} rows unscored")
    return out


def breaches(base: dict, run: dict) -> list[str]:
    """Which of the baseline's limits the run breaks (empty when within the margin)."""
    m = base["margin"]
    wrong_limit = base["wrong"] + m["wrong_max_increase"]
    f1_limit = base["f1"] - m["f1_max_drop"]
    out = []
    if run["wrong"] > wrong_limit:
        out.append(f"wrong matches {run['wrong']} > {wrong_limit}")
    if not math.isfinite(run["f1"]):
        out.append(f"F1 is {run['f1']}")
    elif run["f1"] < f1_limit:
        out.append(f"F1 {run['f1']:.5f} < {f1_limit:.5f}")
    return out


def refuse_write(run: dict) -> str | None:
    missing = [k for k in PINNED if run[k] is None]
    if missing:
        return f"the run doesn't record {missing}"
    if run["tracked_dirty"] is not False:
        return f"the run's tracked files weren't clean (tracked_dirty: {run['tracked_dirty']})"
    if run["platform"] != CI_PLATFORM:
        return f"the run is from {run['platform']!r}, not CI's {CI_PLATFORM!r}"
    if run["n_unscored"]:
        return f"{run['n_unscored']} rows unscored"
    if not math.isfinite(run["f1"]):
        return f"F1 is {run['f1']}"
    return None


def report(lines: list[str]) -> None:
    text = "\n".join(lines)
    print(text)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--output", type=Path, required=True, help="crosswalk eval --output directory")
    ap.add_argument("--baseline", type=Path, default=BASELINE)
    ap.add_argument("--write", action="store_true", help="rewrite the baseline from this run")
    args = ap.parse_args()

    run = measure(latest_run(args.output))
    base = json.loads(args.baseline.read_text()) if args.baseline.exists() else None

    if args.write:
        reason = refuse_write(run)
        if reason:
            print(
                f"Refusing to write the baseline: {reason}. Re-pin from the CI job's "
                "loro-floor-run artifact."
            )
            return 1
        # A rewrite keeps the margin: changing it needs Brad's approval.
        margin = (base or {}).get("margin", DEFAULT_MARGIN)
        new = {
            "command": "crosswalk eval --scheme loro --feature-set spark --seed 42",
            "threshold": THRESHOLD,
            "margin": margin,
            **run,
        }
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(new, indent=2, sort_keys=False) + "\n")
        if base and "wrong" in base:
            print(
                f"wrong {base['wrong']} -> {run['wrong']}, missed {base['missed']} -> "
                f"{run['missed']}, F1 {base['f1']:.4f} -> {run['f1']:.4f}"
            )
        print(f"Wrote {args.baseline}")
        return 0
    if base is None:
        sys.exit(f"No baseline at {args.baseline}; create it with --write")

    m = base["margin"]
    lines = [
        "### LORO accuracy floor (engine recipe, seed 42)",
        "",
        "| | baseline | this run | limit |",
        "|---|---:|---:|---:|",
        f"| wrong matches | {base['wrong']} | {run['wrong']} | <= "
        f"{base['wrong'] + m['wrong_max_increase']} |",
        f"| missed matches | {base['missed']} | {run['missed']} | (not gated) |",
        f"| F1 | {base['f1']:.4f} | {run['f1']:.4f} | >= {base['f1'] - m['f1_max_drop']:.4f} |",
        f"| labels | {base['n_labels']} | {run['n_labels']} | |",
        "",
    ]
    moved = sorted(
        set(base["wrong_by_dataset"]) | set(run["wrong_by_dataset"]),
        key=lambda d: -abs(run["wrong_by_dataset"].get(d, 0) - base["wrong_by_dataset"].get(d, 0)),
    )
    deltas = [
        f"{d} {base['wrong_by_dataset'].get(d, 0)} -> {run['wrong_by_dataset'].get(d, 0)}"
        for d in moved
        if run["wrong_by_dataset"].get(d, 0) != base["wrong_by_dataset"].get(d, 0)
    ]
    if deltas:
        lines += ["Wrong matches by dataset, changed: " + "; ".join(deltas[:10]), ""]

    failed = breaches(base, run)
    stale = stale_reasons(base, run)
    if stale:
        old_limits = (
            "**Against the old limits: FAIL** (" + "; ".join(failed) + ")."
            if failed
            else "Against the old limits: within the margin."
        )
        report(
            lines
            + [
                "**Baseline is stale.** " + "; ".join(stale) + ".",
                "",
                old_limits,
                "",
                "Re-pin in this PR: download this job's `loro-floor-run` artifact, run "
                "`python scripts/check_loro_floor.py --output <unzipped artifact> --write`, "
                f"commit `{args.baseline}`, and give the old and new numbers with the reason "
                "in the PR text.",
            ]
        )
        return 2
    if failed:
        report(lines + ["**Regression:** " + "; ".join(failed) + "."])
        return 1
    note = []
    if (
        run["wrong"] < base["wrong"] - m["wrong_max_increase"]
        or run["f1"] > base["f1"] + m["f1_max_drop"]
    ):
        note = [
            "Better than the baseline by more than the margin: consider re-pinning it "
            "(`--write`, with Brad's approval for a code change) so the floor doesn't go slack."
        ]
    report(lines + ["Within the margin."] + note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
