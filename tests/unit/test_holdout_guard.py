"""The label loaders' holdout default, and the paths the 2026-12-10 holdout audit closed.

Loaders leave out the current holdout and the reserved datasets unless a caller opts
in (``purpose=``, ``include_holdout=``). The review and audit pages, agent batches,
blocking-recall, class mappings and the stitching tools refuse or skip them. Every label
tree here is synthetic and lives in tmp_path.
"""

import pandas as pd
import pytest
from typer.testing import CliRunner

from crosswalk.cli import app
from crosswalk.evaluation.holdout import (
    label_exclusions,
    label_partitions,
    partition_dataset,
    refuse_excluded,
)
from crosswalk.labeling.feature_store import FeatureStore
from crosswalk.labeling.label_store import LabelStore
from crosswalk.labeling.stitching_store import StitchingLabelStore

from .test_eval_holdout import DEV, HELD, _write_dataset

RESERVED = "jp_sapporo_roads"
ALL = {*DEV, HELD, RESERVED}

# There is no current holdout since 2026-12-11: these tests exercise the mechanism with the
# v1.0 holdout as a stand-in for the next one (tests/conftest.py).
pytestmark = pytest.mark.usefixtures("v1_holdout_current")


@pytest.fixture
def labels_dir(tmp_path):
    root = tmp_path / "labels"
    for i, ds in enumerate((*DEV, HELD, RESERVED)):
        _write_dataset(root, ds, seed=i)
    return root


def _datasets(frame: pd.DataFrame) -> set[str]:
    return set(frame["dataset"].astype(str))


# --- the loaders -----------------------------------------------------------------------


def test_reserved_is_the_set_the_audit_named_while_the_v1_read_is_current():
    from crosswalk.evaluation import holdout

    assert RESERVED in holdout.RESERVED_HOLDOUT_DATASETS  # the module runs under v1_holdout_current


def test_loaders_leave_the_holdout_and_reserved_out_by_default(labels_dir):
    assert _datasets(LabelStore.load_all(labels_dir)) == set(DEV)
    assert _datasets(LabelStore.load_human_labels(labels_dir / "human")) == set(DEV)
    assert _datasets(FeatureStore.load_all(labels_dir / "features")) == set(DEV)
    assert [partition_dataset(p) for p in label_partitions(labels_dir / "human")] == sorted(DEV)


def test_include_holdout_brings_back_the_holdout_only(labels_dir):
    frame = LabelStore.load_all(labels_dir, skip_errors=False, include_holdout=True)
    assert _datasets(frame) == {*DEV, HELD}


def test_ship_reads_the_holdout_but_never_reserved(labels_dir):
    frame = LabelStore.load_all(labels_dir, skip_errors=False, purpose="ship")
    assert _datasets(frame) == {*DEV, HELD}
    with pytest.raises(ValueError, match="development"):
        label_exclusions("ship", include_holdout=True)


@pytest.mark.parametrize("purpose", ["backfill", "snapshot", "label_maintenance"])
def test_only_whole_set_purposes_read_reserved(labels_dir, purpose):
    assert _datasets(LabelStore.load_all(labels_dir, purpose=purpose)) == ALL
    assert _datasets(LabelStore.load_human_labels(labels_dir / "human", purpose=purpose)) == ALL


def test_asking_for_an_excluded_dataset_by_name_raises(labels_dir):
    with pytest.raises(ValueError, match="current holdout"):
        LabelStore.load_human_labels(labels_dir / "human", required_datasets=[HELD])
    with pytest.raises(ValueError, match="reserved for the next holdout"):
        FeatureStore.load_all(
            labels_dir / "features", required_datasets=[RESERVED], include_holdout=True
        )
    # An exclusion the caller made itself is not a request.
    frame = LabelStore.load_human_labels(
        labels_dir / "human", required_datasets=[DEV[0], HELD], exclude_datasets=[HELD]
    )
    assert _datasets(frame) == {DEV[0]}


def test_unknown_purpose_is_refused():
    with pytest.raises(ValueError, match="Unknown label purpose"):
        label_exclusions("everything")


def test_refuse_excluded_names_both_kinds():
    with pytest.raises(ValueError) as exc:
        refuse_excluded([HELD, RESERVED, DEV[0]])
    assert HELD in str(exc.value) and RESERVED in str(exc.value) and DEV[0] not in str(exc.value)
    refuse_excluded([HELD], include_holdout=True)
    with pytest.raises(ValueError, match="reserved"):
        refuse_excluded([RESERVED], include_holdout=True)


def test_stitching_loader_leaves_them_out(tmp_path):
    root = tmp_path / "stitching"
    for ds in ALL:
        store = StitchingLabelStore(ds, labels_dir=root)
        store._df = pd.DataFrame({"group_id": ["g1"], "dataset_id": [ds]})
        store.save()
    assert set(StitchingLabelStore.load_all(root)["dataset_id"]) == set(DEV)
    assert set(StitchingLabelStore.load_all(root, purpose="label_maintenance")["dataset_id"]) == ALL


# --- review and audit pages ------------------------------------------------------------


@pytest.fixture
def web(labels_dir, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from crosswalk.web import services
    from crosswalk.web.app import create_app
    from crosswalk.web.routes import audit

    monkeypatch.chdir(labels_dir.parent)  # LabelStore's default root is ./labels
    monkeypatch.setattr(services, "list_datasets", lambda: sorted(ALL))
    monkeypatch.setattr(audit, "LABELS_DIR", labels_dir)
    return TestClient(create_app())


def test_review_page_refuses_the_holdout_and_reserved(web, labels_dir):
    from crosswalk.web import services

    assert services.reviewable_datasets() == sorted(DEV)
    for ds in (HELD, RESERVED):
        with pytest.raises(ValueError):
            services.get_labels_for_review(ds)
        page = web.get("/review", params={"dataset": ds})
        assert page.status_code == 200
        assert "never read here" in page.text or "current holdout" in page.text
        assert f"{ds}_G0" not in page.text
        assert (
            web.put(f"/review/{ds}_G0/t", data={"dataset": ds, "label": "match"}).status_code == 403
        )
        assert web.request("DELETE", f"/review/{ds}_G0/t", data={"dataset": ds}).status_code == 403
    labels, total = services.get_labels_for_review(DEV[0])
    assert total > 0 and labels


def test_audit_page_hides_the_holdout_too():
    from crosswalk.web.routes import audit

    assert audit._load_audit_data(HELD)["pairs"] == []


def test_audit_page_lists_development_datasets_only(web):
    from crosswalk.web.routes import audit

    assert audit._list_audit_datasets() == sorted(DEV)


# --- agent batches ---------------------------------------------------------------------


@pytest.mark.parametrize("ds", [HELD, RESERVED])
def test_agent_sweep_and_test_batch_refuse_them(labels_dir, tmp_path, ds):
    human = labels_dir / "human"
    for cmd in (["agent", "sweep"], ["agent", "test-batch"]):
        result = CliRunner().invoke(app, [*cmd, "-l", str(human), "-o", str(tmp_path), "-d", ds])
        assert result.exit_code == 1, result.output
        assert "holdout" in result.output


def test_agent_test_batch_default_leaves_the_holdout_out(labels_dir, tmp_path):
    only = tmp_path / "only"
    (only / f"dataset={HELD}").mkdir(parents=True)
    (only / f"dataset={HELD}" / "data.csv").write_bytes(
        (labels_dir / "human" / f"dataset={HELD}" / "data.csv").read_bytes()
    )
    result = CliRunner().invoke(app, ["agent", "test-batch", "-l", str(only), "-o", str(tmp_path)])
    assert result.exit_code == 1 and "No labels found" in result.output


# --- blocking-recall, class mappings, stitching tools ----------------------------------


def test_blocking_recall_refuses_reserved_always_and_the_holdout_by_default(labels_dir, tmp_path):
    ref = tmp_path / "ref.parquet"
    tgt = tmp_path / "tgt.parquet"
    ref.write_bytes(b"")
    tgt.write_bytes(b"")
    base = ["blocking-recall", str(ref), str(tgt), "--labels-dir", str(labels_dir)]
    for extra in ([], ["--include-holdout"]):
        result = CliRunner().invoke(app, [*base, "-d", RESERVED, *extra])
        assert result.exit_code == 1 and "reserved" in result.output
    result = CliRunner().invoke(app, [*base, "-d", HELD])
    assert result.exit_code == 1 and "--include-holdout" in result.output


@pytest.mark.parametrize("ds", [HELD, RESERVED])
def test_class_update_mappings_refuses_them(labels_dir, ds):
    result = CliRunner().invoke(
        app, ["class", "update-mappings", ds, "--labels-dir", str(labels_dir / "human")]
    )
    assert result.exit_code == 1 and "holdout" in result.output


def test_stitch_labels_and_resolver_specs_leave_them_out(tmp_path):
    from crosswalk.evaluation.stitch_metrics import load_stitch_labels
    from crosswalk.resolver.train import _discover_specs

    root = tmp_path / "labels" / "stitching"
    for ds in ALL:
        part = root / f"dataset={ds}"
        part.mkdir(parents=True)
        (part / "data.csv").write_text("group_id,selected_edges\ng1,[]\n")
    with pytest.raises(ValueError):
        load_stitch_labels(root, HELD)
    assert load_stitch_labels(root, HELD, include_holdout=True) is not None
    with pytest.raises(ValueError):
        load_stitch_labels(root, RESERVED, include_holdout=True)
    datasets = {spec[0] for spec in _discover_specs(tmp_path, root)}
    assert not datasets & {HELD, RESERVED}


@pytest.mark.parametrize("ds", [HELD, RESERVED])
def test_stitch_eval_refuses_them(tmp_path, ds):
    result = CliRunner().invoke(app, ["agent", "stitch-eval", "--batch", str(tmp_path), "-d", ds])
    assert result.exit_code == 1 and "holdout" in result.output


def test_stitch_review_queue_withholds_prior_label_delta(monkeypatch):
    """The human stitching queue never prefills an excluded dataset's earlier verdict."""
    from types import SimpleNamespace

    from crosswalk.labeling import stitch_coverage
    from crosswalk.web import services

    class FakeStore:
        def __init__(self, dataset_id, *a, **k):
            pass

        def load(self, dataset_id=None):
            return pd.DataFrame()

    partial = SimpleNamespace(fully_covered=False, to_batch_dict=lambda: {"kept": ["r1"]})
    full = SimpleNamespace(fully_covered=True, to_batch_dict=lambda: {})
    covers = {"g_partial": partial, "g_full": full}
    monkeypatch.setattr("crosswalk.labeling.stitching_store.StitchingLabelStore", FakeStore)
    monkeypatch.setattr(
        stitch_coverage,
        "compute_prior_coverage",
        lambda groups, df: {
            g["group_id"]: covers[g["group_id"]] for g in groups if g["group_id"] in covers
        },
    )
    monkeypatch.setattr(services, "excluded_datasets", lambda: frozenset({"ds_held"}))
    key = stitch_coverage.PRIOR_LABEL_KEY

    def queue(ds):
        groups = [
            {"group_id": gid, "dataset_id": ds, key: {"stale": True}}
            for gid in ("g_partial", "g_full", "g_fresh")
        ]
        return services.get_unreviewed_stitch_groups(ds, groups)

    held = queue("ds_held")
    assert [g["group_id"] for g in held] == ["g_partial", "g_fresh"]
    assert all(key not in g for g in held)
    open_ = queue("ds_open")
    assert [g["group_id"] for g in open_] == ["g_partial", "g_fresh"]
    assert open_[0][key] == {"kept": ["r1"]}
