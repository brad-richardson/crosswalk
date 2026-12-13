"""Tables for the arms: per arm, per dataset and per seed, each against arm A."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _md(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def arms(rows: list[dict], folder: Path) -> None:
    T = pd.DataFrame(rows)
    T["d_no"] = T["no"] - T["a_no"]
    T["d_match"] = T["match"] - T["a_match"]
    T["d_competing"] = T["competing"] - T["a_competing"]
    out = []
    seed_tot = T.groupby(["arm", "seed"])[
        [
            "no",
            "no_m",
            "competing",
            "match",
            "links_dev",
            "links_dev_a",
            "added",
            "lost",
            "via_virtual",
            "via_virtual_new",
            "fits",
            "chosen_v",
            "second_pass",
            "a_no",
            "a_match",
            "a_competing",
            "claimed_twice",
            "no_row",
            "exceptions",
        ]
    ].sum()
    mean = seed_tot.groupby("arm").mean().round(1)
    a = mean.iloc[0]
    head = pd.DataFrame(
        [
            {
                "arm": "A",
                "wrong": a["a_no"],
                "competing": a["a_competing"],
                "matches": a["a_match"],
                "links (dev roads)": a["links_dev_a"],
            }
        ]
        + [
            {
                "arm": k,
                "wrong": r["no"],
                "competing": r["competing"],
                "matches": r["match"],
                "links (dev roads)": r["links_dev"],
                "added": r["added"],
                "lost": r["lost"],
                "via virtual": r["via_virtual"],
                "fits": r["fits"],
                "fits chosen": r["chosen_v"],
                "second pass": r["second_pass"],
            }
            for k, r in mean.iterrows()
        ]
    ).fillna("")
    out.append("## Arms, mean of seeds 42-46\n\n" + _md(head))
    per = T.pivot_table(
        index="dataset", columns="arm", values=["d_no", "d_match"], aggfunc="mean"
    ).round(1)
    per.columns = [f"{v} {a}" for v, a in per.columns]
    out.append("## Change against A per dataset (mean of seeds)\n\n" + _md(per.reset_index()))
    worst = T.groupby(["arm", "dataset"])["d_no"].max().unstack(0)
    out.append(
        "## Largest single-seed rise in wrong links per dataset\n\n" + _md(worst.reset_index())
    )
    ps = (
        T.groupby(["arm", "seed"])[["no", "match", "a_no", "a_match", "added", "lost"]]
        .sum()
        .reset_index()
    )
    out.append("## Per seed\n\n" + _md(ps))
    moved = T[(T["d_no"] != 0) | (T["d_match"] != 0)][
        [
            "arm",
            "dataset",
            "seed",
            "d_no",
            "d_match",
            "new_wrong",
            "gone_wrong",
            "match_lost",
            "match_gained",
        ]
    ]
    out.append("## Rows where labels moved\n\n" + _md(moved))
    gates = (
        T[T["arm"] == T["arm"].iloc[0]]
        .groupby("seed")[
            ["v_rows", "v_p08", "fail_centre", "fail_length", "fail_rival", "fail_names", "fits"]
        ]
        .sum()
        .mean()
        .round(1)
    )
    out.append(
        "## Fits by gate (rows scoring 0.8 or more that fail each gate; mean of seeds)\n\n"
        + _md(gates.to_frame("rows").reset_index())
    )
    text = "\n\n".join(out)
    (folder / "arms.md").write_text(text)
    print(text)


if __name__ == "__main__":
    import sys

    folder = Path(sys.argv[1])
    arms(json.loads((folder / "arms.json").read_text()), folder)
