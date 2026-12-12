"""Every reader of ``labels/`` goes through the holdout guard, or is in a reviewed allowlist.

The label loaders (``LabelStore.load_all``/``load_human_labels``/``load_agent_labels``,
``FeatureStore.load_all``, ``StitchingLabelStore.load_all``) and
``crosswalk.evaluation.holdout.label_partitions`` leave out the current holdout (the test
tiles' pairs, and any held-out datasets) and the reserved datasets by default. This test walks ``src/``, ``scripts/`` and ``research/`` and
fails on:

- a function that reads ``labels/`` another way: a ``labels/{human,agent,features,
  stitching,votes,data}`` or ``dataset=`` path, a ``/ "human"`` or ``os.path.join(...,
  "human")``-style join, or a
  per-dataset store (``LabelStore(...)``, ``FeatureStore(...)``,
  ``StitchingLabelStore(...)``), unless the function is in ``[readers]``;
- an opt-in (``include_holdout=`` anything but ``False``, ``purpose=`` anything but
  ``"development"``, ``exclude_test_tiles=`` anything but ``True``) that isn't in
  ``[opt_ins]``, or, for the whole-set purposes that read
  the reserved datasets (backfill, snapshot, label maintenance), in ``[whole_set_opt_ins]``;
- an allowlist entry that no longer matches anything (so the list stays reviewed).

The allowlist is ``holdout_reader_allowlist.toml`` beside this file, one reason per entry.
Adding to it is a review decision: a new reader should normally use the loaders instead.
"""

from __future__ import annotations

import ast
import re
import tomllib
from collections.abc import Iterator
from pathlib import Path

REPO = Path(__file__).parents[2]
ALLOWLIST = Path(__file__).with_name("holdout_reader_allowlist.toml")
SCANNED = ("src", "scripts", "research")

_PATH = re.compile(r"labels/(human|agent|features|stitching|votes|data|ground_truth)\b|dataset=")
_SUBDIRS = {"human", "agent", "features", "stitching", "votes", "ground_truth"}
_STORES = {"LabelStore", "FeatureStore", "StitchingLabelStore"}
_JOINS = {"join", "joinpath", "Path", "PurePath"}
WHOLE_SET_PURPOSES = {"backfill", "snapshot", "label_maintenance"}


def _name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _docstring_nodes(tree: ast.AST) -> set[int]:
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                out.add(id(body[0].value))
    return out


def _help_nodes(tree: ast.AST) -> set[int]:
    """String constants that are CLI help or argparse help text, not paths."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "help":
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Constant):
                    out.add(id(sub))
    return out


def scan(path: Path, root: Path = REPO) -> Iterator[tuple[str, str, str]]:
    """Yield (where, kind, detail) for one file; ``where`` is ``path::qualname``."""
    rel = path.relative_to(root).as_posix()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = _docstring_nodes(tree) | _help_nodes(tree)

    def visit(node: ast.AST, scope: list[str]) -> Iterator[tuple[str, str, str]]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                yield from visit(child, [*scope, child.name])
                continue
            where = f"{rel}::{'.'.join(scope) or '<module>'}"
            if (
                isinstance(child, ast.Constant)
                and isinstance(child.value, str)
                and id(child) not in skip
                and _PATH.search(child.value)
            ):
                yield where, "reader", child.value
            elif (
                isinstance(child, ast.BinOp)
                and isinstance(child.op, ast.Div)
                and isinstance(child.right, ast.Constant)
                and child.right.value in _SUBDIRS
            ):
                yield where, "reader", f"/ {child.right.value!r}"
            elif isinstance(child, ast.Call):
                if _name(child.func) in _STORES:
                    yield where, "reader", f"{_name(child.func)}(...)"
                if _name(child.func) in _JOINS and any(
                    isinstance(a, ast.Constant) and a.value in _SUBDIRS for a in child.args
                ):
                    yield where, "reader", f"{_name(child.func)}(..., <label subdir>)"
                for kw in child.keywords:
                    if kw.arg == "include_holdout" and not (
                        isinstance(kw.value, ast.Constant) and kw.value.value is False
                    ):
                        yield where, "opt_in", f"include_holdout={ast.unparse(kw.value)}"
                    if kw.arg == "exclude_test_tiles" and not (
                        isinstance(kw.value, ast.Constant) and kw.value.value is True
                    ):
                        yield where, "opt_in", f"exclude_test_tiles={ast.unparse(kw.value)}"
                    if kw.arg == "purpose" and not (
                        isinstance(kw.value, ast.Constant) and kw.value.value == "development"
                    ):
                        yield where, "opt_in", f"purpose={ast.unparse(kw.value)}"
            yield from visit(child, scope)

    yield from visit(tree, [])


def _findings() -> tuple[set[str], set[str]]:
    readers, opt_ins = set(), set()
    for base in SCANNED:
        for path in sorted((REPO / base).rglob("*.py")):
            for where, kind, detail in scan(path):
                if kind == "reader":
                    readers.add(where)
                else:
                    opt_ins.add(f"{where} {detail}")
    return readers, opt_ins


def _allowlist() -> dict:
    return tomllib.loads(ALLOWLIST.read_text(encoding="utf-8"))


def _is_whole_set(entry: str) -> bool:
    return any(f"purpose={p!r}" in entry or f'purpose="{p}"' in entry for p in WHOLE_SET_PURPOSES)


def test_every_label_reader_is_reviewed():
    readers, _ = _findings()
    allowed = set(_allowlist()["readers"])
    unreviewed = sorted(readers - allowed)
    assert not unreviewed, (
        "These functions read labels/ without the guarded loaders "
        "(crosswalk.evaluation.holdout.label_partitions, LabelStore/FeatureStore.load_*). "
        "Use the loaders, or add a reviewed entry to holdout_reader_allowlist.toml [readers]:\n"
        + "\n".join(unreviewed)
    )


def test_every_holdout_opt_in_is_reviewed():
    _, opt_ins = _findings()
    allow = _allowlist()
    general, whole_set = set(allow["opt_ins"]), set(allow["whole_set_opt_ins"])
    misplaced = sorted(e for e in general if _is_whole_set(e))
    assert not misplaced, f"whole-set purposes belong in [whole_set_opt_ins]: {misplaced}"
    not_whole_set = sorted(e for e in whole_set if not _is_whole_set(e))
    assert not not_whole_set, f"[whole_set_opt_ins] takes whole-set purposes only: {not_whole_set}"
    unreviewed = sorted(opt_ins - general - whole_set)
    assert not unreviewed, (
        "These calls opt in to the feature-study holdout or the reserved datasets. Add a "
        "reviewed entry to holdout_reader_allowlist.toml ([whole_set_opt_ins] for backfill, "
        "snapshot and label maintenance only):\n" + "\n".join(unreviewed)
    )


def test_allowlist_has_no_stale_entries():
    readers, opt_ins = _findings()
    allow = _allowlist()
    stale = sorted(
        (set(allow["readers"]) - readers)
        | (set(allow["opt_ins"]) - opt_ins)
        | (set(allow["whole_set_opt_ins"]) - opt_ins)
    )
    assert not stale, f"allowlist entries that match nothing (remove them): {stale}"


def test_whole_set_opt_ins_stay_out_of_training_and_shipping():
    """Only backfill, snapshot and label maintenance see the reserved datasets."""
    for entry in _allowlist()["whole_set_opt_ins"]:
        where = entry.split(" ", 1)[0]
        assert "matching/ml.py" not in where and "model_export" not in where, entry
        assert not re.search(r"\.(train|export_spark_model|eval_model)\b", where), entry


def test_the_scan_catches_a_raw_read(tmp_path):
    """A new raw read of labels/ is reported (guards the scanner itself)."""
    fake = tmp_path / "src" / "probe.py"
    fake.parent.mkdir()
    source = (
        "import pandas as pd\n"
        "def peek(root, ds):\n"
        "    return pd.read_csv(root / 'human' / f'dataset={ds}' / 'data.csv')\n"
        "def joined(root):\n"
        "    return os.path.join(root, 'labels', 'human')\n"
        "def opt(store):\n"
        "    return store.load_all('labels', include_holdout=True, purpose='snapshot')\n"
    )
    fake.write_text(source, encoding="utf-8")
    found = list(scan(fake, root=tmp_path))
    where = "src/probe.py::"
    assert (where + "peek", "reader", "/ 'human'") in found
    assert (where + "peek", "reader", "dataset=") in found
    assert (where + "joined", "reader", "join(..., <label subdir>)") in found
    assert (where + "opt", "opt_in", "include_holdout=True") in found
    assert (where + "opt", "opt_in", "purpose='snapshot'") in found
