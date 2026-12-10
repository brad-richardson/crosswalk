"""Evaluate already-computed bridges against labels using mbench eval functions.

History: mbench was retired on 2026-12-10 (tag ``mbench-final`` has it). The stitch
metrics now live in ``crosswalk.evaluation.stitch_metrics``; this script is kept as
it was run and no longer imports.

Avoids re-running crosswalk for each (off/on) x (pair/target) combination.
Scores the way mbench's runner does: pair and target metrics count only accepted
(`match_decision == "match"`) rows, and stitch metrics use the groups sidecar.

Usage (from mbench/ venv):
    python <this> <dataset> <labels_human> <labels_stitch> <bridge1> [<bridge2> ...]
"""

import sys
from pathlib import Path

import pandas as pd
from mbench.adapters.crosswalk import CrosswalkAdapter
from mbench.eval.labels import load_labels, load_stitch_labels
from mbench.eval.metrics import evaluate
from mbench.eval.stitch_metrics import evaluate_stitch_groups

from crosswalk.evaluation.holdout import refuse_excluded


def main():
    dataset = sys.argv[1]
    labels_human = sys.argv[2]
    labels_stitch = sys.argv[3]
    bridges = sys.argv[4:]

    # The feature-study holdout and the reserved datasets are never scored here.
    refuse_excluded([dataset])
    gt = load_labels(Path(labels_human), dataset)
    stitch_labels = load_stitch_labels(Path(labels_stitch), dataset)
    adapter = CrosswalkAdapter()

    rows = []
    for bridge in bridges:
        out = adapter.parse_output(Path(bridge))
        matches = out.matches
        accepted = matches
        if "match_decision" in matches.columns:
            decisions = matches["match_decision"].astype("string").str.lower().str.strip()
            accepted = matches[decisions == "match"]
        target_eval = evaluate(accepted, gt, match_level="target")
        pair_eval = evaluate(accepted, gt, match_level="pair")
        row = {"bridge": bridge.split("/")[-1]}
        for lvl, ev in [("target", target_eval), ("pair", pair_eval)]:
            row[f"{lvl}_P"] = round(ev.precision, 4)
            row[f"{lvl}_R"] = round(ev.recall, 4)
            row[f"{lvl}_F1"] = round(ev.f1, 4)
            row[f"{lvl}_TP"] = ev.true_positives
            row[f"{lvl}_FP"] = ev.false_positives
            row[f"{lvl}_FN"] = ev.false_negatives
        if stitch_labels is not None:
            st = evaluate_stitch_groups(matches, stitch_labels, groups=out.groups or None)
            row["stitch_P"] = round(st.precision, 4)
            row["stitch_R"] = round(st.recall, 4)
            row["stitch_F1"] = round(st.f1, 4)
            row["stitch_groups"] = st.groups_evaluated
        rows.append(row)

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
