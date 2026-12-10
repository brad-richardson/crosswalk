"""Slicing a target along a path of segments (pytest, no data needed)."""

import numpy as np
import pytest
from crosswalk_engine.features import Roads, compute_features
from netalign import Params, align_to_network, compute_features_with, find_junctions, to_alignment
from shapely import LineString

P = Params()


def line(*xy):
    return LineString(xy)


def approx(x, tol=0.6):
    return pytest.approx(x, abs=tol)


def test_target_over_three_segments_is_cut_at_the_junctions():
    target = line((0, 0), (300, 0))
    segs = [line((0, 0), (100, 0)), line((100, 0), (200, 0)), line((200, 0), (300, 0))]
    res = align_to_network(target, segs, P)
    assert sorted(res.stretches) == [0, 1, 2]
    for i, (lo, hi) in enumerate([(0, 100), (100, 200), (200, 300)]):
        st = res.stretches[i]
        assert (st.target_lo, st.target_hi) == (approx(lo), approx(hi))
        assert (st.base_lo, st.base_hi) == (approx(0), approx(100))
        assert not st.reversed
    assert res.off_fraction == 0


def test_a_segment_digitised_the_other_way_is_reversed():
    target = line((0, 0), (300, 0))
    segs = [line((0, 0), (100, 0)), line((200, 0), (100, 0)), line((200, 0), (300, 0))]
    res = align_to_network(target, segs, P)
    st = res.stretches[1]
    assert st.reversed
    assert (st.target_lo, st.target_hi) == (approx(100), approx(200))
    assert (st.base_lo, st.base_hi) == (approx(0), approx(100))
    a = to_alignment(st, target.length, segs[1].length)
    assert a.is_reversed and a.dataset_start_frac == approx(1 / 3, 0.01)


def test_a_far_offset_target_stays_off_the_network():
    target = line((0, 40), (200, 40))
    res = align_to_network(target, [line((0, 0), (200, 0))], P)
    assert res.stretches == {}
    assert res.off_fraction == 1


def test_a_moderate_offset_still_aligns_the_whole_stretch():
    target = line((0, 12), (200, 12))
    res = align_to_network(target, [line((0, 0), (200, 0))], P)
    st = res.stretches[0]
    assert (st.target_lo, st.target_hi, st.base_lo, st.base_hi) == (
        approx(0),
        approx(200),
        approx(0),
        approx(200),
    )


def test_the_nearer_of_two_parallels_takes_the_path():
    target = line((0, 0), (200, 0))
    road, sidewalk = line((0, 1), (200, 1)), line((0, 8), (200, 8))
    res = align_to_network(target, [sidewalk, road], P)
    assert list(res.stretches) == [1]


def test_the_target_beyond_the_network_goes_off_it():
    target = line((0, 0), (100, 0), (100, 200))
    res = align_to_network(target, [line((0, 0), (100, 0))], P)
    st = res.stretches[0]
    assert st.target_lo == approx(0) and st.target_hi == pytest.approx(100, abs=P.step_m)
    assert st.base_hi == approx(100)
    assert 0.5 < res.off_fraction < 0.8


def test_a_short_segment_between_two_junctions_gets_its_stretch():
    target = line((0, 0), (203, 0))
    segs = [line((0, 0), (100, 0)), line((100, 0), (103, 0)), line((103, 0), (203, 0))]
    res = align_to_network(target, segs, P)
    assert 1 in res.stretches
    st = res.stretches[1]
    assert (st.target_lo, st.target_hi) == (approx(100), approx(103))
    assert (st.base_lo, st.base_hi) == (approx(0), approx(3))


def test_a_turn_at_a_junction_follows_the_connected_segment():
    # Target turns left at (100, 0); a straight segment continues past the junction.
    target = line((0, 0), (100, 0), (100, 100))
    segs = [line((0, 0), (100, 0)), line((100, 0), (200, 0)), line((100, 0), (100, 100))]
    res = align_to_network(target, segs, P)
    assert sorted(res.stretches) == [0, 2]
    assert res.stretches[2].target_lo == approx(100)


def test_junctions_include_ends_on_an_interior():
    segs = [line((0, 0), (100, 0)), line((50, 0), (50, 50))]
    j = find_junctions(segs, 1.0)
    assert (1, 0, 0.0, 50.0) in j and (0, 1, 50.0, 0.0) in j


def test_features_with_no_override_equal_the_engines():
    ref = [line((0, 0), (100, 0)), line((0, 5), (80, 9))]
    tgt = [line((10, 1), (120, 2)), line((0, 0), (90, 0))]
    a = compute_features(Roads(ref), Roads(tgt))
    b = compute_features_with(Roads(ref), Roads(tgt), [None, None])
    np.testing.assert_array_equal(a.matrix, b.matrix)


def test_an_override_sets_the_stretch_the_features_see():
    ref, tgt = [line((0, 0), (100, 0))], [line((0, 0), (300, 0))]
    st = align_to_network(tgt[0], ref, P).stretches[0]
    feats = compute_features_with(Roads(ref), Roads(tgt), [to_alignment(st, 300, 100)])
    al = feats.alignments[0]
    assert al.dataset_end_frac == pytest.approx(1 / 3, abs=0.01)
    assert al.overture_start_frac == 0 and al.overture_end_frac == approx(1, 0.01)
