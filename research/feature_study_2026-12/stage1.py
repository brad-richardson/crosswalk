"""Stage 1: drop-one and drop-group screen on development H (docs/FEATURE_STUDY.md).

Resumable: OOF predictions per (scheme, set) are cached as .npy in OUT/preds.
Writes OUT/stage1_<scheme>.parquet with Δ = reduced - full per set.
Those deltas share one 5-seed F0 run; features.csv is rescored against 35 F0 fits (README.md).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import harness as H
import numpy as np
import pandas as pd

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
SCHEMES = sys.argv[2].split(",") if len(sys.argv) > 2 else ["loro"]
ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else None
(OUT / "preds").mkdir(parents=True, exist_ok=True)


def sets() -> dict[str, list[str]]:
    full = list(H.FEATURE_COLUMNS)
    s = {"F0": full}
    for c, feats in H.CATEGORIES.items():
        s[f"-group:{c}"] = [f for f in full if f not in set(feats)]
    for f in full:
        s[f"-{f}"] = [g for g in full if g != f]
    return s


def main() -> None:
    data = H.load()
    info = {
        "n": int(len(data["y"])),
        "n_pos": int(data["y"].sum()),
        "regions": int(data["df"]["region"].nunique()),
        "datasets": int(data["df"]["dataset"].nunique()),
        "feature_version": H.FEATURE_VERSION,
        "markers": data["markers"],
    }
    # Cached predictions are only valid for the same labels, features, seeds and parameters.
    data_hash = hashlib.sha256(data["X"].tobytes() + data["y"].tobytes()).hexdigest()
    info |= {"seeds": list(H.SEEDS), "params": H._params(0, 1.0), "data_sha256": data_hash}
    path = OUT / "data_info.json"
    text = json.dumps(info, indent=2, default=str)
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{OUT} holds predictions from other inputs; use a new folder")
    path.write_text(text)
    print({k: v for k, v in info.items() if k != "markers"}, flush=True)
    all_sets = sets()
    names = [n for n in all_sets if ONLY is None or n in ONLY or n == "F0"]
    for scheme in SCHEMES:
        by = "region" if scheme == "loro" else "dataset"
        P = {}
        for name in names:
            path = OUT / "preds" / f"{scheme}__{name.replace(':', '_')}.npy"
            if path.exists():
                P[name] = np.load(path)
                continue
            t = time.time()
            P[name] = H.run(data, all_sets[name], scheme)
            np.save(path, P[name])
            print(f"{scheme} {name}: {time.time() - t:.0f}s", flush=True)
        rows = []
        for name in names:
            if name == "F0":
                continue
            c = H.compare(data, P["F0"], P[name], by=by)
            rows.append({"set": name, "n_features": len(all_sets[name]),
                         **{k: v for k, v in c.items() if k != "per_unit"},
                         **{f"pooled_{k}": v for k, v in H.pooled(data, P[name]).items()}})  # fmt: skip
        pd.DataFrame(rows).to_parquet(OUT / f"stage1_{scheme}{'_partial' if ONLY else ''}.parquet")
        base = H.per_region(data, P["F0"], by)
        base.to_csv(OUT / f"F0_{scheme}_per_unit.csv")
        print(f"{scheme} F0 pooled {H.pooled(data, P['F0'])}", flush=True)


if __name__ == "__main__":
    main()
