"""Grouped evaluation harness (roadmap 0.3): geography, folds, manifests, metrics, CLI."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from crosswalk.cli import app
from crosswalk.evaluation import (
    EvalFrame,
    ManifestConflictError,
    build_manifest,
    load_regions,
    make_folds,
    pair_metrics,
    paired_cluster_bootstrap,
    run_oof,
)
from crosswalk.evaluation.folds import assign_kfold, pair_keys

REPO = Path(__file__).parents[2]


def _frame(n_per=40, datasets=("a_x", "a_y", "b_z", "c_w"), seed=0):
    """Synthetic frame: chains of pairs sharing segments, one city per dataset prefix."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in datasets:
        for i in range(n_per):
            rows.append(
                {
                    "dataset": d,
                    "gers_id": f"{d}_G{i // 2}",  # pairs 2i and 2i+1 share a segment
                    "target_id": f"{d}_T{i}",
                    "label": "match" if rng.random() < 0.6 else "no_match",
                    "seg_group": f"{d}_{i // 2}",
                    "city": d.split("_")[0],
                    "country": d.split("_")[0],
                    "region": {"a": "r1", "b": "r2", "c": "r3"}[d[0]],
                    "type_group": "road_good",
                    "h3_6": f"{d}_cell{i // 8}",
                }
            )
    meta = pd.DataFrame(rows)
    y = (meta["label"] == "match").astype(int).to_numpy()
    X = np.column_stack([y + rng.normal(0, 0.5, len(y)), rng.normal(size=len(y))]).astype(
        np.float32
    )
    return EvalFrame(meta=meta, X=X, y=y, feature_names=["signal", "noise"])


# --- geography -------------------------------------------------------------


def test_regions_cover_every_dataset_config():
    from crosswalk.datasets.schema import list_dataset_configs

    regions = load_regions()
    names = set(list_dataset_configs())
    assert names <= set(regions), sorted(names - set(regions))


def test_regions_cover_every_labelled_dataset():
    human = REPO / "labels" / "human"
    if not human.is_dir():
        pytest.skip("no labels in this checkout")
    labelled = {p.name.split("=", 1)[1] for p in human.glob("dataset=*")}
    assert labelled <= set(load_regions()), sorted(labelled - set(load_regions()))


def test_same_city_datasets_share_a_city():
    regions = load_regions()
    assert regions["us_boston_streets"]["city"] == regions["us_boston_sidewalks"]["city"]
    assert (
        regions["ch_geneva_hiking_routes"]["city"]
        == regions["ch_geneva_pedestrian_network"]["city"]
    )


# --- folds -----------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["seg", "spatial", "lodo", "locity", "locountry", "loro"])
def test_folds_partition_the_rows(scheme):
    frame = _frame()
    folds = make_folds(frame, scheme)
    tests = np.concatenate([f.test_idx for f in folds])
    assert sorted(tests.tolist()) == list(range(len(frame.y)))
    for f in folds:
        assert not set(f.train_idx) & set(f.test_idx)


@pytest.mark.parametrize("scheme,unit", [("seg", "seg_group"), ("spatial", "h3_6")])
def test_kfold_keeps_components_together(scheme, unit):
    frame = _frame()
    folds = assign_kfold(frame.meta, scheme)
    per_unit = pd.Series(folds).groupby(frame.meta[unit].to_numpy()).nunique()
    assert (per_unit == 1).all()


def test_leave_one_city_holds_out_same_city_datasets_together():
    frame = _frame()
    for fold in make_folds(frame, "locity"):
        held = set(frame.meta["dataset"].iloc[fold.test_idx])
        assert held in ({"a_x", "a_y"}, {"b_z"}, {"c_w"})


def test_kfold_assignment_is_deterministic_and_order_free():
    frame = _frame()
    shuffled = frame.meta.sample(frac=1.0, random_state=3).reset_index(drop=True)
    a = dict(zip(pair_keys(frame.meta), assign_kfold(frame.meta, "seg"), strict=True))
    b = dict(zip(pair_keys(shuffled), assign_kfold(shuffled, "seg"), strict=True))
    assert a == b


def test_manifest_freezes_assignments_and_new_components_hash():
    frame = _frame()
    manifest = build_manifest(frame, "seg")
    assert manifest["version"] == 1 and manifest["n_pairs"] == len(frame.y)
    # Corrupt the hash for one existing component in the manifest: frozen wins.
    key = pair_keys(frame.meta)[0]
    sibling = pair_keys(frame.meta)[1]  # same seg_group
    forced = (manifest["assignments"][key] + 1) % 5
    manifest["assignments"][key] = manifest["assignments"][sibling] = forced
    folds = assign_kfold(frame.meta, "seg", manifest=manifest)
    assert folds[0] == folds[1] == forced
    # A brand-new component falls back to the deterministic hash.
    extra = frame.meta.iloc[[0]].assign(gers_id="new_G", target_id="new_T", seg_group="new")
    meta2 = pd.concat([frame.meta, extra], ignore_index=True)
    fresh = assign_kfold(meta2, "seg")[-1]
    assert assign_kfold(meta2, "seg", manifest=manifest)[-1] == fresh


def test_label_linking_frozen_folds_conflicts():
    frame = _frame()
    manifest = build_manifest(frame, "seg")
    keys = pair_keys(frame.meta)
    folds = assign_kfold(frame.meta, "seg")
    i, j = next((i, j) for i in range(len(keys)) for j in range(len(keys)) if folds[i] != folds[j])
    merged = frame.meta.copy()
    merged.loc[j, "seg_group"] = merged.loc[i, "seg_group"]  # a new label links them
    with pytest.raises(ManifestConflictError, match="new manifest version"):
        assign_kfold(merged, "seg", manifest=manifest)


def test_refreeze_after_added_labels_keeps_assignments_and_version():
    frame = _frame()
    v1 = build_manifest(frame, "seg")
    assert build_manifest(frame, "seg", previous=v1) == v1  # same labels: identical
    # New pairs that join existing components with a *smaller* pair key: a fresh
    # hash would move those components; re-freezing must not.
    extra = frame.meta.iloc[::2].assign(target_id=lambda d: "0_" + d["target_id"])
    meta2 = pd.concat([frame.meta, extra], ignore_index=True)
    grown = EvalFrame(
        meta=meta2,
        X=np.zeros((len(meta2), 2)),
        y=np.zeros(len(meta2), int),
        feature_names=frame.feature_names,
    )
    v1b = build_manifest(grown, "seg", previous=v1)
    assert v1b["version"] == 1
    assert all(v1b["assignments"][key] == fold for key, fold in v1["assignments"].items())
    moved = assign_kfold(meta2, "seg")  # what a fresh hash would do
    assert any(
        f != v1["assignments"].get(key, f) for key, f in zip(pair_keys(meta2), moved, strict=True)
    ), "fixture should exercise a component whose min key changed"


def test_refreeze_bumps_on_removal_and_on_conflict():
    frame = _frame()
    v1 = build_manifest(frame, "seg")
    fewer = EvalFrame(
        meta=frame.meta.iloc[1:].reset_index(drop=True),
        X=frame.X[1:],
        y=frame.y[1:],
        feature_names=frame.feature_names,
    )
    assert build_manifest(fewer, "seg", previous=v1)["version"] == 2
    folds = assign_kfold(frame.meta, "seg")
    j = int(np.flatnonzero(folds != folds[0])[0])
    linked = frame.meta.copy()
    linked.loc[j, "seg_group"] = linked.loc[0, "seg_group"]
    relinked = EvalFrame(meta=linked, X=frame.X, y=frame.y, feature_names=frame.feature_names)
    v2 = build_manifest(relinked, "seg", previous=v1)
    assert v2["version"] == 2
    assert v2["assignments"][pair_keys(linked)[0]] == v2["assignments"][pair_keys(linked)[j]]


def test_manifest_coverage():
    from crosswalk.evaluation.folds import manifest_coverage

    frame = _frame()
    manifest = build_manifest(frame, "seg")
    assert manifest_coverage(frame.meta, manifest) == {
        "pairs_in_manifest": 1.0,
        "manifest_pairs_present": 1.0,
    }
    rekeyed = frame.meta.assign(gers_id=lambda d: "new_" + d["gers_id"])
    assert manifest_coverage(rekeyed, manifest)["pairs_in_manifest"] == 0.0
    assert manifest_coverage(frame.meta, None) is None


def test_manifest_for_another_scheme_is_rejected():
    frame = _frame()
    with pytest.raises(ValueError, match="scheme"):
        assign_kfold(frame.meta, "spatial", manifest=build_manifest(frame, "seg"))


# --- metrics ---------------------------------------------------------------


def test_pair_metrics_trivial_floor_and_single_class():
    y = np.array([1, 1, 1, 0])
    m = pair_metrics(y, np.array([0.9, 0.8, 0.2, 0.1]))
    assert m["trivial_f1"] == pytest.approx(2 * 0.75 / 1.75)
    assert m["f1"] == pytest.approx(0.8)
    single = pair_metrics(np.ones(3, dtype=int), np.array([0.9, 0.8, 0.7]))
    assert np.isnan(single["auc"]) and single["f1"] == 1.0 and np.isnan(single["f1_no_match"])
    none = pair_metrics(np.zeros(3, dtype=int), np.array([0.1, 0.2, 0.3]))
    assert np.isnan(none["f1"]) and none["f1_no_match"] == 1.0


def test_macro_means_skip_single_class_groups_alike_and_count_them():
    from crosswalk.evaluation.metrics import summarize

    frame = _frame()
    y = frame.y.copy()
    y[frame.meta["dataset"] == "c_w"] = 0  # one all-no_match dataset
    s = summarize(frame.meta, y, y.astype(float), n_boot=20)
    assert s["macro_by_dataset"]["f1"] == s["macro_by_dataset"]["auc"] == 1.0
    assert s["macro_groups_by_dataset"]["f1"] == 3 and s["n_datasets"] == 4
    assert s["n_regions"] == 3 and "f1" in s["pooled_ci90_dataset_bootstrap"]


def test_paired_bootstrap_identical_models_is_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = rng.random(200)
    clusters = np.repeat(np.arange(20), 10)
    assert paired_cluster_bootstrap(y, p, p, clusters, n_boot=50) == (0.0, 0.0, 0.0)


def test_paired_bootstrap_detects_a_better_model():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    noisy = np.clip(y + rng.normal(0, 0.6, 400), 0, 1)
    clean = np.clip(y + rng.normal(0, 0.2, 400), 0, 1)
    delta, lo, hi = paired_cluster_bootstrap(
        y, noisy, clean, np.repeat(np.arange(40), 10), metric="f1", n_boot=200
    )
    assert delta > 0 and lo > 0


# --- out-of-fold scoring ---------------------------------------------------


@pytest.mark.parametrize("scheme", ["seg", "loro"])
def test_run_oof_scores_every_row_out_of_fold(scheme):
    pytest.importorskip("xgboost")
    frame = _frame()
    p = run_oof(frame, scheme, params={"n_estimators": 10, "max_depth": 2}, n_workers=1)
    assert np.isfinite(p).all()
    assert pair_metrics(frame.y, p)["auc"] > 0.7  # the signal column is informative


def test_run_oof_feature_subset_and_seed_average():
    pytest.importorskip("xgboost")
    frame = _frame()
    params = {"n_estimators": 10, "max_depth": 2}
    noise = run_oof(frame, "seg", features=["noise"], params=params, n_workers=1)
    assert pair_metrics(frame.y, noise)["auc"] < 0.7
    two = run_oof(frame, "seg", params=params, seeds=(0, 1), n_workers=1)
    assert np.isfinite(two).all()


def test_fold_params_merge_like_ml_matcher_train():
    """A fold's params are DEFAULT_XGB_PARAMS, then the given ones, then per-fold settings."""
    from crosswalk.config import SPARK_PORTABLE_XGB_PARAMS
    from crosswalk.evaluation.harness import _xgb_params
    from crosswalk.matching.ml import DEFAULT_XGB_PARAMS

    y = np.array([1, 0, 0, 0, 1, 0])
    full = _xgb_params(None, 3, y)
    spark = _xgb_params(SPARK_PORTABLE_XGB_PARAMS, 3, y)
    assert {k: full[k] for k in DEFAULT_XGB_PARAMS} == DEFAULT_XGB_PARAMS
    assert {k: spark[k] for k in SPARK_PORTABLE_XGB_PARAMS} == SPARK_PORTABLE_XGB_PARAMS
    # Keys the Spark set doesn't name (tree_method) come from the defaults, as in train().
    assert spark["tree_method"] == DEFAULT_XGB_PARAMS["tree_method"]
    for p in (full, spark):
        assert p["scale_pos_weight"] == 2.0  # negatives / positives in the training fold
        assert p["random_state"] == 3 and p["n_jobs"] == 1
        assert p["objective"] == "binary:logistic"


@pytest.mark.parametrize(
    ("feature_set", "name"),
    [("full", "DEFAULT_XGB_PARAMS"), ("spark", "SPARK_PORTABLE_XGB_PARAMS")],
)
def test_feature_set_fits_with_its_own_params(feature_set, name, monkeypatch):
    """--feature-set spark fits every fold with the shipped Spark model's parameters."""
    import crosswalk.evaluation.harness as harness
    import crosswalk.evaluation.report as report
    from crosswalk.config import SPARK_PORTABLE_XGB_PARAMS
    from crosswalk.matching.ml import DEFAULT_XGB_PARAMS

    frame = _frame()
    monkeypatch.setattr(report, "load_eval_frame", lambda labels_dir, **kw: frame)
    monkeypatch.setattr(report, "FEATURE_SETS", {feature_set: ["signal", "noise"]})
    fitted = []

    class Spy:
        def __init__(self, **params):
            fitted.append(params)

        def fit(self, X, y, verbose=False):
            return self

        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

    monkeypatch.setattr("xgboost.XGBClassifier", Spy)
    real_oof = harness.run_oof
    monkeypatch.setattr(report, "run_oof", lambda *a, **kw: real_oof(*a, **kw, n_workers=1))
    result = report.run_scheme_eval(Path("unused"), "lodo", feature_set=feature_set, n_boot=10)

    expected = {
        **DEFAULT_XGB_PARAMS,
        **(SPARK_PORTABLE_XGB_PARAMS if feature_set == "spark" else {}),
    }
    assert len(fitted) == result.n_folds == 4
    for params in fitted:
        assert {k: params[k] for k in expected} == expected
    assert result.params_name == name and result.xgb_params == expected


# --- CLI -------------------------------------------------------------------


def test_cli_rejects_unknown_scheme_and_conflicts(tmp_path):
    runner = CliRunner()
    bad = runner.invoke(app, ["eval", "--scheme", "nope", "--labels", str(tmp_path)])
    assert bad.exit_code == 1 and "Unknown scheme" in bad.output
    both = runner.invoke(app, ["eval", "--scheme", "loro", "-d", "x", "--labels", str(tmp_path)])
    assert both.exit_code == 1 and "can't be combined" in both.output
    overall = runner.invoke(app, ["eval", "--scheme", "loro", "--overall"])
    assert overall.exit_code == 1 and "doesn't use" in overall.output
    orphan = runner.invoke(app, ["eval", "--seeds", "3", "--labels", str(tmp_path)])
    assert orphan.exit_code == 1 and "need --scheme" in orphan.output
    folds = runner.invoke(app, ["eval", "--scheme", "loro", "-k", "3"])
    assert folds.exit_code == 1 and "only applies" in folds.output
    zero = runner.invoke(app, ["eval", "--scheme", "loro", "--seeds", "0"])
    assert zero.exit_code == 1 and "at least 1" in zero.output
    empty = runner.invoke(app, ["eval", "--scheme", "loro", "--labels", str(tmp_path)])
    assert empty.exit_code == 1 and "No labels" in empty.output


def test_cli_scheme_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("xgboost")
    import crosswalk.evaluation.report as report

    frame = _frame()
    monkeypatch.setattr(report, "load_eval_frame", lambda labels_dir, **kw: frame)
    monkeypatch.setattr(report, "FEATURE_SETS", {"full": ["signal", "noise"]})
    # Keep it fast: small boosters, few bootstrap draws.
    real_oof, real_summarize = report.run_oof, report.summarize
    seeds_run = []

    def small_oof(*a, **kw):
        seeds_run.append(kw["seeds"])
        return real_oof(*a, **{**kw, "params": {"n_estimators": 10, "max_depth": 2}})

    monkeypatch.setattr(report, "run_oof", small_oof)
    monkeypatch.setattr(
        report, "summarize", lambda *a, **kw: real_summarize(*a, **{**kw, "n_boot": 20})
    )
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        app, ["eval", "--scheme", "seg", "--freeze-manifest", "-o", str(tmp_path / "out")]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "eval" / "manifests" / "seg-k5.json").is_file()
    assert "manifest v1" in result.output
    runs = list((tmp_path / "out" / "harness").glob("*_seg_full"))
    assert runs and (runs[0] / "summary.json").is_file() and (runs[0] / "oof.parquet").is_file()
    import json

    summary = json.loads((runs[0] / "summary.json").read_text())
    assert summary["manifest_version"] == 1 and summary["k"] == 5 and summary["n_seeds"] == 1
    assert summary["first_seed"] == 0 and seeds_run[-1] == (0,)
    assert summary["manifest_coverage"]["pairs_in_manifest"] == 1.0
    assert len(summary["labels_sha256"]) == 64
    assert summary["xgb_params_name"] == "DEFAULT_XGB_PARAMS"
    assert summary["xgb_params"]["max_depth"] == 10  # DEFAULT_XGB_PARAMS, as recorded
    assert "scale_pos_weight" in summary["xgb_per_fold"]
    assert len(summary["features_sha256"]) == 64 and summary["osm_rows_sha256"] is None
    assert summary["xgboost_version"] and summary["numpy_version"] and summary["platform"]
    ten = CliRunner().invoke(app, ["eval", "--scheme", "seg", "-k", "3", "--skip-save"])
    assert ten.exit_code == 0, ten.output
    assert "3 folds" in ten.output and "No frozen manifest" in ten.output
    # --seed sets the harness's first seed (0 when not given).
    seeded = CliRunner().invoke(
        app, ["eval", "--scheme", "seg", "--seed", "42", "--seeds", "2", "--skip-save"]
    )
    assert seeded.exit_code == 0, seeded.output
    assert seeds_run[-1] == (42, 43) and "2 seed(s) from 42" in seeded.output


def test_input_fingerprints_follow_every_input_that_moves_the_numbers():
    import dataclasses

    from crosswalk.evaluation.harness import ExtraTrainingRows
    from crosswalk.evaluation.report import input_fingerprints

    frame = _frame()
    extra = ExtraTrainingRows(
        X=np.ones((4, 2), np.float32),
        y=np.array([1, 0, 1, 0]),
        region=np.array(["r1", "r1", "r2", "r2"]),
        group=np.array(["g", "g", "h", "h"]),
    )
    base = input_fingerprints(frame, extra, ["signal", "noise"])
    assert base == input_fingerprints(frame, extra, ["signal", "noise"])
    assert len(base["osm_rows_sha256"]) == 64

    X = frame.X.copy()
    X[0, 1] += 0.25  # a re-backfilled feature value, same labels
    moved = input_fingerprints(dataclasses.replace(frame, X=X), extra, ["signal", "noise"])
    assert moved["features_sha256"] != base["features_sha256"]
    nan_X = frame.X.copy()
    nan_X[0, 1] = np.nan
    nan_frame = dataclasses.replace(frame, X=nan_X)
    assert input_fingerprints(nan_frame, extra, ["signal", "noise"]) == input_fingerprints(
        dataclasses.replace(frame, X=nan_X.copy()), extra, ["signal", "noise"]
    )

    osm = dataclasses.replace(extra, y=np.array([0, 0, 1, 0]))  # same count, other rows
    assert (
        input_fingerprints(frame, osm, ["signal", "noise"])["osm_rows_sha256"]
        != base["osm_rows_sha256"]
    )

    meta = frame.meta.copy()
    meta.loc[meta["dataset"] == "c_w", "region"] = "r2"  # regions.toml moves a dataset
    regions = input_fingerprints(dataclasses.replace(frame, meta=meta), extra, ["signal", "noise"])
    assert regions["regions_sha256"] != base["regions_sha256"]
    assert regions["features_sha256"] == base["features_sha256"]

    fewer = input_fingerprints(frame, extra, ["signal"])
    assert fewer["feature_list_sha256"] != base["feature_list_sha256"]


# --- real labels -----------------------------------------------------------


@pytest.fixture(scope="module")
def real_frame():
    if not (REPO / "labels" / "human").is_dir():
        pytest.skip("no labels in this checkout")
    from crosswalk.evaluation import load_eval_frame

    return load_eval_frame(REPO / "labels")


def test_real_labels_have_no_segment_leakage(real_frame):
    meta = real_frame.meta
    tgt = meta["dataset"] + "\t" + meta["target_id"]
    for scheme in ("seg", "spatial", "locity", "loro"):
        for fold in make_folds(real_frame, scheme):
            for ids in (meta["gers_id"], tgt):
                train, test = set(ids.iloc[fold.train_idx]), set(ids.iloc[fold.test_idx])
                assert not train & test, (scheme, fold.name, sorted(train & test)[:3])


def test_real_frame_rows_match_the_label_store(real_frame):
    from crosswalk.evaluation.holdout import excluded_datasets
    from crosswalk.labeling.label_store import LabelStore

    raw = LabelStore.load_all(REPO / "labels", exclude_datasets=excluded_datasets())
    raw = raw[raw["label"].isin({"match", "no_match"})].astype({"gers_id": str, "target_id": str})
    key = ["dataset", "gers_id", "target_id"]
    joined = real_frame.meta[key].merge(raw, on=key, how="left", validate="1:1")
    expected = joined.reindex(columns=real_frame.feature_names).to_numpy(np.float32)
    got = real_frame.X
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(got[finite], expected[finite])
    assert (real_frame.y == (joined["label"] == "match")).all()
    assert real_frame.meta["region"].notna().all() and real_frame.meta["lat"].notna().mean() > 0.95


def test_missing_feature_column_raises(tmp_path, monkeypatch):
    import crosswalk.labeling.label_store as store
    from crosswalk.evaluation import load_eval_frame

    def fake_load_all(labels_dir, skip_errors=False, **kw):
        return pd.DataFrame(
            {"dataset": ["a"], "gers_id": ["g"], "target_id": ["t"], "label": ["match"]}
        )

    monkeypatch.setattr(store.LabelStore, "load_all", staticmethod(fake_load_all))
    import crosswalk.matching.ml as ml

    monkeypatch.setattr(ml.MLMatcher, "_check_feature_versions", lambda self, df, **kw: None)
    monkeypatch.setattr(ml.MLMatcher, "_validate_training_pairs", lambda self, df, **kw: df)
    monkeypatch.setattr(ml, "_canonicalize_training_frame", lambda df, source: df)
    with pytest.raises(ValueError, match="missing"):
        load_eval_frame(tmp_path, feature_names=["hausdorff_distance"])
