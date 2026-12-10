"""Print a target's network path: each run of the path and each candidate's E0 stretch."""

import sys

import numpy as np
import shapely
from build import BLOCK_M, _lonlat_area, thrissur_areas
from netalign import Params, align_to_network


def show(area, tkey, p=Params()):
    T, S = area[1], area[2]
    t = T.set_index("tkey").at[tkey, "geom"]
    cand = shapely.STRtree(S.geom.to_numpy()).query(t, predicate="dwithin", distance=BLOCK_M)
    lines = list(S.geom.to_numpy()[cand])
    res = align_to_network(t, lines, p)
    print(tkey, f"L={t.length:.0f} m, {len(cand)} candidates, off {res.off_fraction:.3f}")
    for i, st in sorted(res.stretches.items(), key=lambda kv: kv[1].target_lo):
        sid = S.sid.iat[cand[i]]
        part = (
            shapely.ops.substring(t, st.target_lo, st.target_hi)
            if st.target_hi > st.target_lo
            else None
        )
        seg = shapely.ops.substring(lines[i], st.base_lo, st.base_hi)
        d = shapely.hausdorff_distance(part, seg) if part is not None else np.nan
        print(
            f"  {sid}  tgt {st.target_lo:7.0f}-{st.target_hi:7.0f}  seg {st.base_lo:5.0f}-{st.base_hi:5.0f}/{lines[i].length:5.0f} rev={st.reversed} pts={st.n_points} cls={S['class'].iat[cand[i]]} H={d:.0f}"
        )


if __name__ == "__main__":
    import shapely.ops  # noqa

    _, tf, sf, L = next(thrissur_areas())
    area = _lonlat_area(tf, sf, L, "thr")
    for case in sys.argv[1:]:
        r = L[L.case == case].iloc[0]
        print(case, r.verdict, "pair segment", r.sid)
        show(area, r.tkey)
