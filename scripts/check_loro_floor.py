"""Accuracy floor for the engine recipe, out of region (CI job ``accuracy-floor``).

Reads the newest ``crosswalk eval --scheme loro --feature-set spark --seed 42`` run
under ``--output`` and compares it with the pinned baseline in
``eval/baselines/loro_spark_seed42.json``. A wrong match is a no-match label with a raw
out-of-fold score >= 0.5. Wrong matches are gated; missed matches are reported, and only
F1 limits them.

Exit codes:
  0  within the margin
  1  regression: wrong matches rose, or F1 fell, past the margin
  2  baseline is stale: the run used other labels (``labels_sha256``), another
     ``FEATURE_VERSION``, another number of OSM training rows or other XGBoost
     parameters than the baseline. Re-measure and rewrite the baseline in the same
     PR (``--write``); docs/RETRAINING.md has the review rule.

    uv run crosswalk eval --scheme loro --feature-set spark --seed 42
    uv run python scripts/check_loro_floor.py --output benchmarks
    uv run python scripts/check_loro_floor.py --output benchmarks --write
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

BASELINE = Path("eval/baselines/loro_spark_seed42.json")
RUN_GLOB = "harness/*_loro_spark"
THRESHOLD = 0.5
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
    "feature_version",
    "osm_training_rows",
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
        **{k: summary[k] for k in PINNED},
        "xgb_params": summary["xgb_params"],
        "source_commit": summary.get("source_commit"),
        "n_labels": len(scored),
        "n_unscored": int(summary["n_unscored"]),
        "n_datasets": int(summary["n_datasets"]),
        "n_regions": int(summary["n_regions"]),
        "wrong": int((pred & no_match).sum()),
        "missed": int((~pred & match).sum()),
        "f1": round(float(summary["pooled"]["f1"]), 4),
        "wrong_by_dataset": {k: int(v) for k, v in by_ds.items() if v},
    }


def stale_reasons(base: dict, run: dict) -> list[str]:
    out = [f"{k}: baseline {base[k]!r}, run {run[k]!r}" for k in PINNED if base[k] != run[k]]
    if base["xgb_params"] != run["xgb_params"]:
        out.append("xgb_params differ from the baseline's")
    if run["n_unscored"]:
        out.append(f"{run['n_unscored']} rows unscored")
    return out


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
    wrong_limit = base["wrong"] + m["wrong_max_increase"]
    f1_limit = round(base["f1"] - m["f1_max_drop"], 4)
    lines = [
        "### LORO accuracy floor (engine recipe, seed 42)",
        "",
        "| | baseline | this run | limit |",
        "|---|---:|---:|---:|",
        f"| wrong matches | {base['wrong']} | {run['wrong']} | <= {wrong_limit} |",
        f"| missed matches | {base['missed']} | {run['missed']} | (not gated) |",
        f"| F1 | {base['f1']:.4f} | {run['f1']:.4f} | >= {f1_limit:.4f} |",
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

    stale = stale_reasons(base, run)
    if stale:
        report(
            lines
            + [
                "**Baseline is stale.** " + "; ".join(stale) + ".",
                "Run `crosswalk eval --scheme loro --feature-set spark --seed 42` and "
                "`python scripts/check_loro_floor.py --output <dir> --write`, commit the new "
                f"`{args.baseline}` in this PR, and say why the numbers moved in the PR text.",
            ]
        )
        return 2
    failed = []
    if run["wrong"] > wrong_limit:
        failed.append(f"wrong matches {run['wrong']} > {wrong_limit}")
    if run["f1"] < f1_limit:
        failed.append(f"F1 {run['f1']:.4f} < {f1_limit:.4f}")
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
