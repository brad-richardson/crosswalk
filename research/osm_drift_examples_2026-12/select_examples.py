"""Draw the training examples from the built pairs and write labels/auto/osm_drift/data.parquet.

Vehicle roads only. Per area: up to 10 ways with a new id whose segment still has its own
source way beside it (no match), 6 splits or merges and 6 geometry edits (verdict from
lineage), one pair per way. Pairs with a clear audit verdict are kept out, as test data.
Usage: DRIFT_OUT=<results> select_examples.py <output.parquet>
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from crosswalk.config import FEATURE_COLUMNS

HERE = Path(__file__).parent
PATHS = {"footway", "path", "steps", "cycleway", "pedestrian", "bridleway", "track"}
NEW_ID = ["along_old", "across_old", "new_road"]
QUOTA = {"new_id_nonmatch": 10, "split_merge": 6, "geometry_edit": 6}
KEY = ["area", "way_id", "gers_id"]


def main() -> None:
    files = sorted(Path(os.environ["DRIFT_OUT"]).glob("*_pairs.parquet"))
    P = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    P = P.rename(columns={"region": "area"})
    nonmatch = P.type.isin(NEW_ID) & (P.truth < 0) & (P.still >= 0.9)
    lineage = P.type.isin(["split_merge", "geometry_edit"]) & (P.truth >= 0)
    P["kind"] = np.where(nonmatch, "new_id_nonmatch", np.where(lineage, P.type, ""))
    P["label"] = np.where(~nonmatch & (P.truth == 1), "match", "no_match")

    audit = pd.read_csv(HERE / "audit_verdicts.csv")
    audit = audit[(audit.verdict != "unclear") & audit.type.isin(NEW_ID)]
    P = P[~P.target_class.isin(PATHS) & (P.kind != "")]
    P = P.merge(audit[KEY].assign(audited=True), on=KEY, how="left")
    P = P[P.audited.isna()]
    T = pd.concat(
        g.sample(frac=1, random_state=1).drop_duplicates("way_id").head(QUOTA[kind])
        for (_, kind), g in P.groupby(["area", "kind"])
    )

    areas = pd.read_csv(HERE / "areas.csv")
    zone = ((areas.x + 0.25 + 180) // 6).astype(int) + 1
    epsg = dict(zip(areas.area, np.where(areas.y >= 0, 32600, 32700) + zone))
    T = T.assign(
        country=T.area.str[:2],
        target_id="osm_way_" + T.way_id.astype(str),
        epsg=T.area.map(epsg).astype(int),
        source_still_beside=T.still,
    ).astype({c: float for c in FEATURE_COLUMNS})
    columns = [
        *("area", "country", "way_id", "target_id", "gers_id", "label", "kind"),
        *("target_class", "target_subclass", "ref_class", "ref_subclass"),
        *("old_overlap_m", "traced", "source_still_beside", "epsg", "ref_wkb", "target_wkb"),
        *("feature_version", *FEATURE_COLUMNS),
    ]
    T = T[columns].sort_values(["area", "kind", "way_id", "gers_id"]).reset_index(drop=True)
    T.to_parquet(sys.argv[1], index=False, compression="zstd")
    print(pd.crosstab(T.kind, T.label), len(T), "examples", T.country.nunique(), "countries")


if __name__ == "__main__":
    main()
