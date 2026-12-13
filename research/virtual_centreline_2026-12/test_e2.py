"""Unit tests for arm E2's rules: side colouring, the per-member name check and the overlap.

Run from the repository root:
    uv run pytest research/virtual_centreline_2026-12/test_e2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "split_carriageways_2026-12"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import entity as E  # noqa: E402
import segruns as S  # noqa: E402
from test_segruns import network  # noqa: E402

# Two facing groups of one road: 1 faces 2, and 4 faces 3.
# 1 -> 3 is one carriageway and 4 -> 2 the other. Seeded per group, 4 is coloured first in its
# group and takes side 0, so 3 (same carriageway as 1) lands on side 1.
FACING = [(1, 2), (4, 3)]
CONTS = [(1, 3), (4, 2)]


def test_facing_only_colouring_can_flip_between_groups():
    col, bad = S.colour_sides(FACING)
    assert col[1] != col[2] and col[3] != col[4]
    assert col[1] != col[3]  # one carriageway coloured as both sides
    assert bad == 0


def test_colouring_through_continuations_keeps_each_carriageway_on_one_side():
    col, bad = S.colour_sides(FACING, CONTS)
    assert col[1] == col[3] and col[4] == col[2]
    assert col[1] != col[2]
    assert bad == 0


def test_colouring_reports_contradictions():
    # 1 faces 2 and continues into 2: no two-colouring fits
    _, bad = S.colour_sides([(1, 2)], [(1, 2)])
    assert bad == 1


def test_v5_sides_follow_each_carriageway_across_aligned_cuts():
    # cuts at the same place on both sides: two facing groups joined only by continuations
    ways = [
        ([(0.0, 0.0), (100.0, 0.0)], 1, "main street"),
        ([(100.0, 0.0), (200.0, 0.0)], 1, "main street"),
        ([(200.0, 10.0), (100.0, 10.0)], 1, "main street"),
        ([(100.0, 10.0), (0.0, 10.0)], 1, "main street"),
    ]
    net = network(ways)
    o = S.TAGS["v5"]
    R, M, TP, T, SD = S.build_runs(net, S.detect(net, o))
    assert len(R) == 1
    side = dict(zip(SD["seg"], SD["side"]))
    assert side[0] == side[1]
    assert side[2] == side[3]
    assert side[0] != side[2]


def test_member_name_check():
    assert E.name_clash("main street", "oak avenue")
    assert not E.name_clash("main street", "main street")
    assert not E.name_clash("main street", "")
    assert not E.name_clash("", "")
    assert E.name_clash("route 9", "route 10")


def test_overlap_is_the_members_own_alignment_without_padding():
    # road 100 m, fit stretch 40-60 m; member aligned over 55-70 m has 5 m inside
    assert np.isclose(E.e2_overlap(0.55, 0.70, 100.0, 40.0, 60.0), 5.0)
    assert np.isclose(E.e2_overlap(0.70, 0.55, 100.0, 40.0, 60.0), 5.0)
    assert E.e2_overlap(0.60, 0.70, 100.0, 40.0, 60.0) == 0.0  # touching ends add nothing
    assert E.e2_overlap(np.nan, np.nan, 100.0, 40.0, 60.0) == 0.0


def test_long_overlap_rule():
    assert E.e2_long(20.0, 500.0)  # 20 m
    assert E.e2_long(8.0, 10.0)  # 80% of the member
    assert not E.e2_long(19.9, 30.0)
    assert not E.e2_long(7.9, 10.0)
