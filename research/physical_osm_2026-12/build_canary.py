"""Build the critical cases' pairs once, and check the evaluator against the shipped model.

The shipped engine model must reproduce the branch's result: 57 of 71 pass, the 14 known
failures fail (11 rail/water pair cases are decided by subtype, not the model).
Usage: build_canary.py <cases dir> <data dir>
"""

import json
import sys
import tomllib
from pathlib import Path

from canary import build_pairs, evaluate, load_cases
from crosswalk_engine.contract import FEATURE_NAMES
from crosswalk_engine.model import MatchModel

cases_dir, d = sys.argv[1], Path(sys.argv[2])
cases = load_cases(cases_dir)
P = build_pairs(cases)
P.drop(columns=["tgt_flags_lr", "tgt_level_lr", "ref_flags_lr", "ref_level_lr"]).to_parquet(
    d / "canary_pairs.parquet"
)
m = MatchModel.load(
    Path("engine/crosswalk_engine/_model/spark_model.json").read_bytes(),
    json.loads(Path("engine/crosswalk_engine/_model/spark_manifest.json").read_text()),
)
res = evaluate(cases, P, m.calibrate(m.predict_raw_scores(P[list(FEATURE_NAMES)].to_numpy())))
known = set(tomllib.loads((Path(cases_dir).parent / "known_failures.toml").read_text()))
fails = {k for k, (ok, _) in res.items() if not ok}
print(len(P), "pairs,", len(res), "road cases,", len(res) - len(fails), "pass")
assert fails == known, (sorted(fails - known), sorted(known - fails))
