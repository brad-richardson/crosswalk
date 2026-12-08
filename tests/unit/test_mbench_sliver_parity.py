"""Parity guard: mbench's standalone sliver rule must match matcher's.

mbench is a standalone benchmarking package that cannot depend on matcher, so it
replicates the numeric junction-sliver classifier from
``crosswalk.config.is_sliver_edge`` in ``mbench.eval.sliver``. This test asserts
the two implementations agree across a representative grid of inputs (and share
the same thresholds), so they cannot drift silently.
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import pytest

# mbench lives in its own package tree with its own venv; add it to the path so
# the main test suite (which can import both) can compare the two classifiers.
_MBENCH_SRC = Path(__file__).resolve().parents[2] / "mbench" / "src"
if str(_MBENCH_SRC) not in sys.path:
    sys.path.insert(0, str(_MBENCH_SRC))

from mbench.eval import sliver as mbench_sliver  # noqa: E402

from crosswalk import config as matcher_config  # noqa: E402
from crosswalk.matching.sliver import annotate_group_sliver_flags  # noqa: E402


def test_thresholds_match():
    assert mbench_sliver.SLIVER_SPAN_THRESHOLD == matcher_config.SLIVER_SPAN_THRESHOLD
    assert mbench_sliver.SLIVER_ABS_OVERLAP_M == matcher_config.SLIVER_ABS_OVERLAP_M
    assert (
        mbench_sliver.SLIVER_FOOT_BIKE_SPAN_THRESHOLD
        == matcher_config.SLIVER_FOOT_BIKE_SPAN_THRESHOLD
    )
    assert mbench_sliver.SLIVER_FOOT_BIKE_CLASSES == matcher_config.SLIVER_FOOT_BIKE_CLASSES


# Representative inputs including the boundary values (0.50 span, 5 m overlap),
# missing (None) fracs/lengths, and NaN.
_FRACS = [None, 0.0, 0.02, 0.05, 0.10, 0.20, 0.499, 0.50, 0.51, 1.0, float("nan")]
_CLASSES = [None, "", float("nan"), "unknown", "residential", "footway", " Cycleway ", "path"]
_LENS = [None, 0.0, 1.0, 4.9, 5.0, 50.0, 200.0, 2000.0, float("nan")]


@pytest.mark.parametrize("ref_span,tgt_span", list(product(_FRACS, _FRACS)))
def test_sliver_parity_over_grid(ref_span, tgt_span):
    for ref_len, tgt_len in product(_LENS, _LENS):
        expected = matcher_config.is_sliver_edge(ref_span, tgt_span, ref_len, tgt_len)
        actual = mbench_sliver.is_sliver_edge(ref_span, tgt_span, ref_len, tgt_len)
        assert actual == expected, (
            f"mismatch for span=({ref_span},{tgt_span}) len=({ref_len},{tgt_len}): "
            f"matcher={expected} mbench={actual}"
        )


@pytest.mark.parametrize("ref_class,tgt_class", list(product(_CLASSES, _CLASSES)))
def test_sliver_parity_over_classes(ref_class, tgt_class):
    for span in (0.05, 0.10, 0.30, 0.50):
        args = (span, span, 8.0, 8.0, ref_class, tgt_class)
        assert mbench_sliver.is_sliver_edge(*args) == matcher_config.is_sliver_edge(*args), args


@pytest.mark.parametrize("cls,expected", [("footway", False), ("residential", True)])
def test_group_sliver_parity_uses_classes(cls, expected):
    """Both group-level helpers read ``ref_classes`` / ``target_classes``."""
    line = {"type": "LineString", "coordinates": [[0.0, 0.0], [0.0001, 0.0]]}  # about 11 m
    edge = {"ref_id": "r", "target_id": "t", "gers_start_frac": 0.0, "gers_end_frac": 0.3}
    edge |= {"local_start_frac": 0.0, "local_end_frac": 0.3}
    group = {
        "edges": [edge],
        "ref_geometries": {"r": line},
        "target_geometries": {"t": line},
        "ref_classes": {"r": cls},
        "target_classes": {"t": "path"},
    }
    annotated, _ = annotate_group_sliver_flags(group)
    assert annotated[0]["is_sliver"] is expected
    assert (("r", "t") in mbench_sliver.group_sliver_edges(group)) is expected
