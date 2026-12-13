"""No tool that picks pairs or groups for review offers a reserved dataset's.

Christchurch (``nz_christchurch_streets``) is to be labelled blind, whole road by whole road.
A queue ranked or sampled by a model, the optimizer or a rule would break that. Two checks:

- **Behaviour:** every picker, run on a reserved dataset, returns nothing or refuses: the
  labelling queue, the stitching review queue (``data stitch-batch``, ``--all`` and
  ``stitch-batch-all``, single and combined) and the stitching review pages.
- **Structure:** every function in ``src/`` and ``scripts/`` that calls a picker
  (:data:`PICKERS`) also calls a guard (:data:`GUARDS`), or is in :data:`ALLOWED` with the
  reason it is safe. A new picker that skips the check fails here.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import shapely
from typer.testing import CliRunner

from crosswalk.cli import app
from crosswalk.evaluation import holdout
from crosswalk.filenames import STITCH_ALL_QUEUE

CHCH = "nz_christchurch_streets"
DEV = "us_boston_streets"
REPO = Path(__file__).parents[2]
runner = CliRunner()


# --- behaviour ---------------------------------------------------------------------------


def _group(gid: str) -> dict:
    line = {"type": "LineString", "coordinates": [[172.63, -43.53], [172.64, -43.53]]}
    return {
        "group_id": gid,
        "match_type": "1:1",
        "edges": [
            {
                "ref_id": "r1",
                "target_id": "t1",
                "confidence": 0.9,
                "ref_start_pct": 0.0,
                "ref_end_pct": 1.0,
                "target_start_pct": 0.0,
                "target_end_pct": 1.0,
            }
        ],
        "ref_ids": ["r1"],
        "target_ids": ["t1"],
        "ref_geometries": {"r1": line},
        "target_geometries": {"t1": line},
    }


@pytest.fixture
def stitch_dirs(tmp_path, monkeypatch):
    """A project root with one-group sidecars for Christchurch and a development dataset."""
    output = tmp_path / "data" / "output"
    output.mkdir(parents=True)
    for ds in (CHCH, DEV):
        (output / f"{ds}_groups.json").write_text(json.dumps({"groups": [_group(f"{ds}_g")]}))
    cache = tmp_path / "stitch"
    monkeypatch.setattr("crosswalk.filenames.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("crosswalk.filenames.STITCH_CACHE_DIR", cache)
    monkeypatch.setattr("crosswalk.cli.data._fill_spatial_context", lambda selected, ds: None)
    monkeypatch.setattr(
        "crosswalk.datasets.loader.DatasetLoader.list_available", lambda self: [CHCH, DEV]
    )
    return output, cache


def test_the_stitch_queue_builder_refuses_christchurch(stitch_dirs):
    from crosswalk.cli.data import _generate_stitch_batch_for_dataset

    output, cache = stitch_dirs
    kwargs = {"output_dir": output, "batch_size": 5, "k_alternatives": 2, "include_unvoted": True}
    assert _generate_stitch_batch_for_dataset(DEV, **kwargs)  # the fixture does build a queue
    assert not _generate_stitch_batch_for_dataset(CHCH, **kwargs)
    assert not (cache / f"{CHCH}_batch.json").exists()


def test_stitch_batch_refuses_christchurch_by_name(stitch_dirs):
    _, cache = stitch_dirs
    result = runner.invoke(app, ["data", "stitch-batch", CHCH, "--include-unvoted"])
    assert result.exit_code == 1, result.output
    assert "reserved" in " ".join(result.output.split())
    assert not (cache / f"{CHCH}_batch.json").exists()


@pytest.mark.parametrize(
    "args", [["data", "stitch-batch", "--all"], ["data", "stitch-batch-all", "--refresh"]]
)
def test_the_all_queues_skip_christchurch(stitch_dirs, args):
    _, cache = stitch_dirs
    result = runner.invoke(app, [*args, "--include-unvoted"])
    assert result.exit_code == 0, result.output
    out = " ".join(result.output.split())
    assert f"Skipping reserved dataset {CHCH}" in out
    assert not (cache / f"{CHCH}_batch.json").exists()
    assert (cache / f"{DEV}_batch.json").exists()


def test_the_combined_queue_leaves_out_a_cached_christchurch_batch(stitch_dirs):
    _, cache = stitch_dirs
    cache.mkdir()
    for ds in (CHCH, DEV):
        (cache / f"{ds}_batch.json").write_text(
            json.dumps({"dataset_id": ds, "groups": [{"group_id": f"{ds}_g"}]})
        )
    result = runner.invoke(app, ["data", "stitch-batch-all", "--no-refresh"])
    assert result.exit_code == 0, result.output
    combined = json.loads((cache / f"{STITCH_ALL_QUEUE}_batch.json").read_text())
    assert {g["dataset_id"] for g in combined["groups"]} == {DEV}


def test_the_stitching_pages_never_serve_christchurch(stitch_dirs, monkeypatch):
    from crosswalk.web import services
    from crosswalk.web.routes import stitching

    _, cache = stitch_dirs
    cache.mkdir()
    (cache / f"{CHCH}_batch.json").write_text(
        json.dumps({"dataset_id": CHCH, "groups": [{"group_id": "c"}]})
    )
    (cache / f"{STITCH_ALL_QUEUE}_batch.json").write_text(
        json.dumps(
            {
                "dataset_id": STITCH_ALL_QUEUE,
                "groups": [
                    {"group_id": "c", "dataset_id": CHCH},
                    {"group_id": "d", "dataset_id": DEV},
                ],
            }
        )
    )
    monkeypatch.setattr(stitching, "list_datasets", lambda: [CHCH, DEV])
    assert not stitching._validate_dataset(CHCH)
    assert stitching._validate_dataset(DEV)
    assert services.load_stitch_batch(CHCH) is None
    combined = services.load_stitch_batch(STITCH_ALL_QUEUE)
    assert [g["dataset_id"] for g in combined["groups"]] == [DEV]


def test_the_labelling_queue_offers_no_christchurch_candidate(monkeypatch):
    from crosswalk.labeling.data_loader import CandidatePairView
    from crosswalk.web import services

    line = shapely.LineString([(172.6, -43.5), (172.7, -43.5)])
    views = [
        CandidatePairView(
            ref_id=f"r{i}",
            target_id=f"t{i}",
            ref_geometry=line,
            target_geometry=line,
            ref_name=None,
            target_name=None,
            ref_class=None,
            target_class=None,
            decision="review",
            confidence=0.5,
        )
        for i in range(3)
    ]

    class NoLabels:
        def __init__(self, *a, **k):
            pass

        def get_labeled_pairs(self):
            return set()

    monkeypatch.setattr(services, "LabelStore", NoLabels)
    assert services.get_unlabeled_candidates(CHCH, views) == []


# --- structure ---------------------------------------------------------------------------

#: Calls that pick, rank or sample pairs or groups for someone to review.
PICKERS = frozenset(
    {
        "select_stitching_batch",
        "_stratified_sample",
        "generate_top_k_alternatives",
        "generate_scored_candidates_with_cache",
        "sample_candidates",
    }
)
#: Calls that leave out, or refuse, the reserved and held-out datasets.
GUARDS = frozenset(
    {
        "candidate_lines_in_test_tiles",
        "refuse_excluded",
        "exit_if_excluded",
        "audit_excluded",
        "refuse_reserved",
    }
)
#: Reviewed callers without a guard of their own: ``path::qualname`` -> why it is safe.
ALLOWED: dict[str, str] = {
    "src/crosswalk/matching/alternatives.py::prune_group_options_to_edges": (
        "re-ranks the options of one group a guarded caller already chose; picks no group"
    ),
    "src/crosswalk/agent_labeling/consensus_desired.py::consensus_seed_edge_sets_for_group": (
        "re-ranks the options of one group already in a guarded agent batch"
    ),
    "src/crosswalk/agent_labeling/stitch_expressibility.py::_option_edge_sets": (
        "re-ranks the options of one group already in a guarded agent batch"
    ),
    "src/crosswalk/web/services.py::load_candidates": (
        "scores every candidate for display; the queues built from it "
        "(get_unlabeled_candidates, generate_batch) leave reserved datasets out"
    ),
    "scripts/build_physical_stitch_wave.py::_write_batch": (
        "writes the groups main() chose; main() skips excluded_datasets() first"
    ),
}


def _calls(node: ast.AST) -> set[str]:
    out = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name:
                out.add(name)
    return out


def scan(path: Path) -> Iterator[tuple[str, set[str], set[str]]]:
    """(``path::qualname``, pickers called, guards called) for each outermost function."""
    rel = path.relative_to(REPO).as_posix()
    tree = ast.parse(path.read_text(encoding="utf-8"))

    def visit(node: ast.AST, scope: list[str]) -> Iterator[tuple[str, set[str], set[str]]]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                yield from visit(child, [*scope, child.name])
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                calls = _calls(child)  # nested closures count for their outer function
                yield f"{rel}::{'.'.join([*scope, child.name])}", calls & PICKERS, calls & GUARDS

    yield from visit(tree, [])


def unguarded_pickers() -> dict[str, set[str]]:
    found = {}
    for root in ("src", "scripts"):
        for path in sorted((REPO / root).rglob("*.py")):
            for where, pickers, guards in scan(path):
                if pickers and not guards and where not in ALLOWED:
                    found[where] = pickers
    return found


def test_every_picker_checks_the_reserved_datasets():
    assert unguarded_pickers() == {}


def test_the_allowlist_has_no_stale_entries():
    callers = {
        where
        for root in ("src", "scripts")
        for path in sorted((REPO / root).rglob("*.py"))
        for where, pickers, guards in scan(path)
        if pickers and not guards
    }
    assert set(ALLOWED) <= callers, sorted(set(ALLOWED) - callers)


def test_the_rule_catches_a_picker_without_a_guard(tmp_path, monkeypatch):
    src = tmp_path / "src" / "pkg"
    src.mkdir(parents=True)
    (src / "queue.py").write_text(
        "def guarded(ds):\n"
        "    refuse_excluded([ds])\n"
        "    return select_stitching_batch(groups=[], reviewed_group_ids=set(), k=1)\n\n"
        "def unguarded(ds):\n"
        "    return select_stitching_batch(groups=[], reviewed_group_ids=set(), k=1)\n"
    )
    import sys

    monkeypatch.setattr(sys.modules[__name__], "REPO", tmp_path)
    assert unguarded_pickers() == {"src/pkg/queue.py::unguarded": {"select_stitching_batch"}}


def test_reserved_is_christchurch():
    assert CHCH in holdout.RESERVED_HOLDOUT_DATASETS
