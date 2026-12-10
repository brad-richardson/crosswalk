#!/bin/bash
# Rebuild every table and result of this study. Run from the repo root.
# Needs: OSM_PARQUET_NEW / OSM_PARQUET_OLD (planet-wide highway OSM parquet roots with
# type=node and type=way tables, 2026-11-30 and 2026-07-06), OSM_WAYS_PARQUET (glob of the
# 2026-11-30 way table),
# OVERTURE_SEGMENTS (glob of Overture 2026-07-22.0 transportation segment parquet),
# SNAPSHOT_S1 (crosswalk snapshot S1 dir), CASES (critical cases dir, tests/critical/cases
# on branch tests/critical-cases), OUT (work dir, e.g. data/phys).
set -euo pipefail
R=research/physical_osm_2026-12
export PYTHONPATH=$R OSMIUM_POOL_THREADS=3
py() { nice -n 10 uv run python "$@"; }

py $R/check_areas.py "$CASES"
mkdir -p "$OUT"/{osm,osm_old,overture,drift_in,drift_out,critical,logs}
cp -r "$CASES" "$OUT/critical/cases"
cp "$CASES/../known_failures.toml" "$OUT/critical/"
py $R/extract_osm_parquet.py "$OSM_PARQUET_NEW" "$OUT/osm"
py $R/extract_osm_parquet.py "$OSM_PARQUET_OLD" "$OUT/osm_old"
py $R/extract_overture.py "$OVERTURE_SEGMENTS" "$OUT/overture"

py $R/city_frame.py "$SNAPSHOT_S1" "$OUT/city.parquet"
py $R/drift_examples.py "$OSM_WAYS_PARQUET" "$OVERTURE_SEGMENTS" "$OUT/critical/cases" "$OUT/pairs_drift_examples.parquet"

for a in $(tail -n +2 $R/areas.csv | cut -d, -f1); do
  ln -sf "$(realpath "$OUT/osm/$a.osm.pbf")" "$OUT/drift_in/${a}_new.osm.pbf"
  ln -sf "$(realpath "$OUT/osm_old/$a.osm.pbf")" "$OUT/drift_in/${a}_old.osm.pbf"
  duckdb -c "copy (select * from '$OUT/overture/${a}_segment.parquet' where subtype='road') to '$OUT/drift_in/${a}_segment.parquet' (format parquet)"
  DRIFT_DATA=$OUT/drift_in DRIFT_OUT=$OUT/drift_out py $R/drift_classify.py "$a"
  DRIFT_DATA=$OUT/drift_in DRIFT_OUT=$OUT/drift_out py $R/drift_build_pairs.py "$a" 3
  py $R/source_pairs.py "$a" "$OUT/osm/$a.osm.pbf" "$OUT/overture/${a}_segment.parquet" "$OUT/src_$a.parquet" 4
done
py $R/drift_pairs.py "$OUT/drift_out" "$OUT/pairs_drift_new.parquet"
py $R/merge_sets.py "$OUT"
py $R/build_canary.py "$CASES" "$OUT"
py $R/prod_inputs.py "$OUT" "$OUT/prod_in.parquet"
# Arm P: the production model (Feb 2026, 28 features) scores $OUT/prod_in.parquet into
# $OUT/prod_out.parquet with its own feature code. That scorer isn't in this repository.
py $R/experiment.py "$OUT" "$OUT/experiment.json" 6
py $R/proxy_check.py "$OUT" $R/proxy_check.json
py $R/summarize.py "$OUT" $R/results.json
nice -n 10 uv run pytest -n0 $R/test_ranges.py
