"""The compiled batch alignment against the per-pair one, and degenerate lines.

``compute_features`` aligns all pairs in one compiled call (``align_line_arrays``), and the
compiled code divides without numba's zero checks. Neither may change a result: these tests
hold the batch to the per-pair path bit for bit, and degenerate input to what the engine gave
before the change (main at 85b72550), including where it raised ZeroDivisionError.
"""

import json

import numpy as np
import pytest
import shapely
from helpers import FIXTURES
from numba.core import config as numba_config
from shapely import LineString

from crosswalk_engine import alignment as A
from crosswalk_engine.features import Roads, compute_features

# linestring_alignment on main at 85b72550, for 204 varied pairs (parallel, reversed, crossing,
# junction, loop, zigzag, far apart, at UTM-sized and larger coordinates), as float.hex.
GOLDEN = FIXTURES / "alignment_main_85b72550.json"

# Lines of no length: unusable, so they get the whole of both lines (or a row of NaN).
NO_LENGTH = {
    "zero_length": [(0, 0), (0, 0)],
    "all_duplicates": [(5, 5)] * 4,
    "repeated_point_far_out": [(1e6, 1e6)] * 3,
}
# Lines with a length that are degenerate in other ways.
DEGENERATE = {
    "duplicate_vertices": [(0, 0), (0, 0), (10, 0), (10, 0), (10, 0), (20, 0)],
    "doubles_back": [(0, 0), (10, 0), (0, 0)],
    "spike": [(0, 0), (10, 0), (5, 0), (20, 0)],
    "collinear_duplicates": [(0, 0), (0, 5), (0, 5), (0, 10)],
    "closed_loop": [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)],
    "tiny": [(0, 0), (1e-150, 0), (2e-150, 1e-150)],
    "plain": [(-3, 1), (8, 1.5), (25, 2)],
}

# linestring_alignment's fractions and direction on main before the change.
MAIN_ALIGNMENTS = [
    ("duplicate_vertices", "plain", (0.0, 1.0, 0.10545340616581146, 0.8192621655613268), False),
    ("duplicate_vertices", "duplicate_vertices", (0.0, 1.0, 0.0, 1.0), False),
    ("duplicate_vertices", "spike", (0.0, 1.0, 0.3333333333333333, 1.0), False),
    ("doubles_back", "plain", (0.0, 0.5161290322580645, 0.10331970849328674, 0.4717371326974237), False),
    ("doubles_back", "doubles_back", (0.0, 1.0, 0.0, 1.0), False),
    ("doubles_back", "spike", (0.0, 0.7419354838709677, 0.0, 0.4946236559139785), False),
    ("spike", "plain", (0.23377028673817254, 1.0, 0.0, 0.8204122215531097), False),
    ("spike", "spike", (0.0, 0.9999999897734977, 1.0226502315044547e-08, 1.0), False),
    ("collinear_duplicates", "plain", (0.11250599383354506, 0.15512367163849636, 0.10534025484902973, 0.12154644790272662), False),
    ("collinear_duplicates", "collinear_duplicates", (0.0, 1.0, 0.0, 1.0), False),
    ("collinear_duplicates", "spike", (0.0, 0.0, 0.0, 0.0), False),
    ("closed_loop", "plain", (0.0, 0.24320637275494011, 0.10305199739801689, 0.450257675824591), False),
    ("closed_loop", "closed_loop", (0.0, 1.0, 0.0, 1.0), False),
    ("closed_loop", "spike", (1.3976219810090675e-07, 0.38709691395574647, 0.0, 0.5161290322580645), False),
    ("tiny", "plain", (0.0, 1.0, 0.10534025484902973, 0.10534025484902973), False),
    ("tiny", "tiny", (0.0, 1.0, 0.0, 1.0), False),
    ("tiny", "spike", (0.0, 0.8284271247461902, 0.0, 0.0), False),
    ("plain", "plain", (0.0, 1.0, 0.0, 1.0), False),
    ("plain", "spike", (0.0, 0.8204122215531097, 0.23377028673817254, 1.0), False),
]  # fmt: skip


def _line(name: str) -> LineString:
    return LineString({**NO_LENGTH, **DEGENERATE}[name])


def _fields(result: A.AlignmentResult) -> tuple:
    return (
        result.overture_start_frac,
        result.overture_end_frac,
        result.dataset_start_frac,
        result.dataset_end_frac,
        result.is_reversed,
    )


def _bits(values: tuple) -> tuple:
    """Values with floats as their bits, so 0.0 and -0.0 differ."""
    return tuple(np.float64(v).tobytes() if isinstance(v, float) else v for v in values)


@pytest.mark.parametrize(("ref", "target", "fractions", "is_reversed"), MAIN_ALIGNMENTS)
def test_degenerate_lines_align_as_on_main(ref, target, fractions, is_reversed):
    for result in (
        A.linestring_alignment(_line(ref), _line(target)),
        A.align_line_arrays(np.array([_line(ref)]), np.array([_line(target)]))[0],
    ):
        assert _bits(_fields(result)) == _bits((*fractions, is_reversed))


def _hex(result: A.AlignmentResult) -> list:
    return [float(v).hex() for v in _fields(result)[:4]] + [bool(result.is_reversed)]


def test_alignments_match_main_bit_for_bit():
    pairs = json.loads(GOLDEN.read_text())["pairs"]
    refs = np.array([LineString(p["ref"]) for p in pairs])
    targets = np.array([LineString(p["target"]) for p in pairs])
    batch = A.align_line_arrays(refs, targets)
    for pair, ref, target, result in zip(pairs, refs, targets, batch, strict=True):
        assert _hex(A.linestring_alignment(ref, target)) == pair["expected"], pair[
            "kind"
        ]
        assert _hex(result) == pair["expected"], pair["kind"]


def test_3d_lines_as_on_main():
    """3D lines align on their 2D positions (with 3D lengths) as before, and still raise where
    the junction check unpacked 2D points."""
    parallel = LineString([(0, 0, 1), (50, 0, 2), (100, 3, 30)])
    result = A.linestring_alignment(
        parallel, LineString([(2, 3, 0), (60, 4, 5), (98, 6, 1)])
    )
    assert _fields(result) == (
        0.027515668184780212,
        0.9259397994515232,
        0.0,
        1.0,
        False,
    )
    junction = LineString([(0, 0, 1), (10, 0, 2), (20, 1, 3)])
    for target in (
        LineString([(19, 1, 0), (30, 5, 9)]),
        LineString([(19, 1), (30, 5)]),
    ):
        with pytest.raises(ValueError, match="too many values to unpack"):
            A.linestring_alignment(junction, target)


@pytest.mark.parametrize(
    ("refs", "targets"),
    [
        ([LineString()], [LineString([(0, 0), (1, 0)])]),
        ([None], [LineString([(0, 0), (1, 0)])]),
        ([LineString([(0, 0, 0), (1, 0, 0)])], [LineString([(0, 0), (1, 0)])]),
        ([LineString([(0, 0), (1, 0)])] * 2, [LineString([(0, 0), (1, 0)])]),
    ],
)
def test_batch_rejects_what_it_cannot_align(refs, targets):
    with pytest.raises(ValueError):
        A.align_line_arrays(
            np.array(refs, dtype=object), np.array(targets, dtype=object)
        )


def test_batch_matches_per_pair_bit_for_bit():
    names = list(DEGENERATE)
    refs = np.array([_line(r) for r in names for _ in names])
    targets = np.array([_line(t) for _ in names for t in names])
    batch = A.align_line_arrays(refs, targets)
    for ref, target, result in zip(refs, targets, batch, strict=True):
        expected = A.linestring_alignment(ref, target)
        assert _bits(_fields(result)) == _bits(_fields(expected))
        assert all(type(v) is float for v in _fields(result)[:4])


@pytest.mark.parametrize("name", NO_LENGTH)
def test_lines_of_no_length(name):
    plain = _line("plain")
    whole = (0.0, 1.0, 0.0, 1.0, False)
    for ref, target in (
        (_line(name), plain),
        (plain, _line(name)),
        (_line(name), _line(name)),
    ):
        assert _fields(A.linestring_alignment(ref, target)) == whole
        assert (
            _fields(A.align_line_arrays(np.array([ref]), np.array([target]))[0])
            == whole
        )
        features = compute_features(Roads([ref]), Roads([target]))
        assert features.alignments == [None]
        assert np.isnan(features.matrix).all()


def _no_length_cases():
    zero, plain = (
        A.prepare_line_data(_line("zero_length")),
        A.prepare_line_data(_line("plain")),
    )
    return (
        (zero, zero, (1.0, 1.0, 1.0, 1.0)),
        (zero, plain, (1.0, 1.0, 0.0, 0.0)),
        (plain, zero, (0.0, 0.0, 1.0, 1.0)),
    )


# Compiled with error_model="numpy", a division by a NumPy zero gives NaN, which the code
# then clamps. Without numba (NUMBA_DISABLE_JIT, as the coverage run uses) the same division
# raises ZeroDivisionError, so this pins compiled behaviour only.
@pytest.mark.skipif(numba_config.DISABLE_JIT, reason="pins what the compiled code does")
def test_align_prepared_lines_with_no_length_as_on_main():
    """A length of 0 was never allowed. As a NumPy number (as ``prepare_line_data`` returns
    it), it gives the same clamped NaN fractions as before."""
    for ref, target, expected in _no_length_cases():
        result = A.align_prepared_lines(*ref, *target, 0.0, 0.0, 0.0)
        assert _fields(result) == (*expected, False)


def test_align_prepared_lines_with_no_length_as_a_python_number_raises():
    """A length of 0 was never allowed. It still raises as a Python number."""
    for ref, target, _ in _no_length_cases():
        with pytest.raises(ZeroDivisionError):
            A.align_prepared_lines(
                ref[0],
                ref[1],
                float(ref[2]),
                target[0],
                target[1],
                float(target[2]),
                0.0,
                0.0,
                0.0,
            )


def test_kernels_still_raise_on_zero_division():
    coords, distances, length = A.prepare_line_data(_line("plain"))
    with pytest.raises(ZeroDivisionError):  # an overlap and no buffer
        A._get_score_numba(
            coords, distances, length, coords, distances, length, 0.0, 0.0
        )
    assert (
        A._get_score_numba(
            coords, distances, length, coords, distances, length, -99.0, 0.0
        )
        == 0
    )
    zero_coords, zero_distances, _ = A.prepare_line_data(_line("zero_length"))
    with pytest.raises(ZeroDivisionError):
        A._find_agreeing_stretch(
            zero_coords, zero_distances, 0.0, coords, distances, length, 0.0, 1.0
        )
    with pytest.raises(ZeroDivisionError):
        A._closest_approach(coords, distances, length, coords, distances, 0)


def _random_lines(rng: np.random.Generator, n: int) -> list[LineString]:
    lines = []
    for _ in range(n):
        k = int(rng.integers(2, 30))
        steps = np.round(rng.normal(size=(k, 2)) * 10, int(rng.integers(0, 3)))
        steps[rng.random(k) < 0.2] = 0  # repeated vertices
        lines.append(LineString(np.cumsum(steps, axis=0) + rng.choice([0.0, 5e5])))
    return [line for line in lines if line.length > 0]


def test_compiled_helpers_match_the_python_ones():
    rng = np.random.default_rng(7)
    lines = _random_lines(rng, 300)
    for ref, target in zip(lines[::2], lines[1::2], strict=False):
        rc, rd, rl = A.prepare_line_data(ref)
        tc, td, tl = A.prepare_line_data(target)
        px, py = rc[int(rng.integers(len(rc)))] + rng.normal(size=2)
        assert float(A._nearest_frac_on_line(px, py, tc, td, tl)) == (
            A._nearest_frac_on_line_numba(px, py, tc, td, tl, A._POW_TWO)
        )
        fractions = tuple(np.sort(rng.random(2))) + tuple(np.sort(rng.random(2)))
        expected = A._tighten_junction_overlap(rc, rd, rl, tc, td, tl, *fractions)
        actual = A._tighten_junction_overlap_numba(
            rc, rd, rl, tc, td, tl, *fractions, True, A._POW_TWO
        )
        assert tuple(map(float, expected)) == actual


def test_walk_and_pruned_scan_match_the_plain_ones():
    rng = np.random.default_rng(11)
    for line in _random_lines(rng, 200):
        coords, distances, length = A.prepare_line_data(line)
        hint = 0
        for t in np.sort(rng.uniform(-1, length + 1, 40)):
            x, y, hint = A._interpolate_walk(coords, distances, t, hint)
            assert (x, y) == A._interpolate_along_line(coords, distances, t)
        boxes = A._segment_boxes(coords)
        for px, py in (
            coords[rng.integers(len(coords), size=5)] + rng.normal(size=(5, 2)) * 20
        ):
            at, gap = A._nearest_along_line(px, py, coords, distances)
            for limit in (np.inf, gap * 1.5, gap):
                pruned_at, pruned_gap = A._nearest_along_line_below(
                    px, py, coords, distances, boxes, limit
                )
                if gap < limit:
                    assert (pruned_at, pruned_gap) == (at, gap)
                else:
                    assert pruned_gap >= limit


def test_features_take_the_batch_alignment():
    names = list(DEGENERATE)
    refs = [_line(r) for r in names for _ in names]
    targets = [_line(t) for _ in names for t in names]
    features = compute_features(Roads(refs), Roads(targets))
    for ref, target, alignment in zip(refs, targets, features.alignments, strict=True):
        expected = A.linestring_alignment(
            shapely.force_2d(ref), shapely.force_2d(target)
        )
        assert _bits(_fields(alignment)) == _bits(_fields(expected))
