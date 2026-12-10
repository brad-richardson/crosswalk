#!/bin/bash
# Rebuild every table and result of this study. Run from the repo root.
# Needs: CROSSWALK_DATA (a crosswalk checkout's data/ dir with snapshot S1),
# THRISSUR_DATA (dir with the in_thrissur_pmgsy_roads raw target and segment files),
# THR_LABELS (dir with thr_verdicts.json and thr_selection.md: the thr-* pair-label cases),
# PHYS_DATA (the physical-features experiment's data dir: city.parquet, pairs_drift_new.parquet,
# pairs_chain.parquet, overture/<area>_segment.parquet; see research/physical_osm_2026-12),
# OUT (work dir, e.g. data/na).
set -euo pipefail
R=research/network_alignment_2026-12
export PYTHONPATH=$R OMP_NUM_THREADS=1
py() { nice -n 10 uv run python "$@"; }

nice -n 10 uv run pytest -n0 -q $R/test_netalign.py
for s in city thrissur chain drift; do py $R/build.py $s "$OUT/$s.parquet" 6; done
py $R/canary.py tests/critical/cases "$OUT/canary.parquet"
py $R/experiment.py "$OUT" tests/critical/cases "$OUT/results.json" 6
for s in city drift thrissur; do py $R/runtime.py $s "$OUT/runtime_$s.json"; done
py $R/summarize.py "$OUT" $R/results.json
