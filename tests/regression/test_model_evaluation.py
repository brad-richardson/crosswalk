"""Model evaluation regression test - ensure F1 score meets quality threshold.

This test evaluates the trained model on a held-out test dataset and verifies
that the F1 score is at least 0.90. This prevents model quality regressions.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score

from crosswalk.config import METRIC_AVERAGE, bundled_model_path, settings
from crosswalk.evaluation import holdout
from crosswalk.labeling.label_store import LabelStore
from crosswalk.matching.ml import (
    MLMatcher,
    model_holdout,
    recorded_reserved_datasets,
    segment_aware_split,
)

# Minimum acceptable F1 scores on the held-out test set. The production gate is
# the important one; raw XGBoost classification remains visible for diagnosis.
MIN_PRODUCTION_F1_SCORE = 0.90
MIN_RAW_F1_SCORE = 0.90
MIN_CROSS_PLATFORM_DECISION_AGREEMENT = 0.97
MAX_CROSS_PLATFORM_F1_DELTA = 0.02


@pytest.fixture
def trained_model_path() -> Path:
    """Return path to the trained model.

    The model is trained by the CI workflow before running tests.
    """
    path = Path(__file__).parent.parent.parent / "data" / "models" / "matcher_model_combined.joblib"
    if not path.exists():
        pytest.skip(f"Model not found at {path}. Run 'crosswalk train' first.")
    return path


@pytest.fixture
def labels_dir() -> Path:
    """Return path to labels directory."""
    path = Path(__file__).parent.parent.parent / "labels"
    if not path.exists():
        pytest.skip(f"Labels directory not found at {path}")
    return path


#: sha256 of the frozen v1.0 bundled model (``src/crosswalk/_model/``, shipped in #548). It
#: trained on Tokyo's and Mumbai's labels, removed from the repo for licence reasons on
#: 2026-12-12, so its provenance can't match the repo's labels. Only this artifact may skip
#: the provenance checks; any other bundled model trained on an excluded dataset fails.
V1_BUNDLED_MODEL_SHA256 = "97050299034d4e8cc60c3cfa3b3df0a1d6d00ddd295565c6047ac73694246c25"
V1_LICENCE_REMOVED = frozenset({"jp_tokyo_emergency_roads", "in_mumbai_streets"})


def _licence_removed_datasets_in(metadata: dict) -> set[str]:
    """Datasets a model trained on that ``datasets/licenses.toml`` now marks ``excluded``."""
    from crosswalk.factory.licenses import LicenseRegistry

    trained = set((metadata.get("counts") or {}).get("training_datasets") or {})
    trained |= set(
        ((metadata.get("refit") or {}).get("counts") or {}).get("training_datasets") or {}
    )
    return trained & set(LicenseRegistry.load().excluded_datasets())


def _gate_on_own_split(matcher: MLMatcher, labels_dir: Path) -> None:
    """Production and raw F1 gates on the model's own holdout, rebuilt and verified."""
    holdout = model_holdout(matcher, labels_dir)
    assert holdout.verified, "CI's artifact's split no longer matches the labels it was fit on"
    assert matcher.calibration_active, "CI's artifact has no active calibrator"
    X, y = matcher._extract_features_and_labels(holdout.test_df, binary=True)
    raw_f1 = f1_score(y, matcher.model.predict(matcher._cap_infinities(X)), average=METRIC_AVERAGE)
    records = holdout.test_df.reindex(columns=matcher.feature_names).to_dict("records")
    decisions = (matcher.predict(records) >= settings.scoring_match_threshold).astype(int)
    production_f1 = f1_score(y, decisions, average=METRIC_AVERAGE)
    assert production_f1 >= MIN_PRODUCTION_F1_SCORE, (
        f"CI's artifact: production F1 {production_f1:.3f} on its own split is below "
        f"{MIN_PRODUCTION_F1_SCORE} (raw F1={raw_f1:.3f})."
    )
    assert raw_f1 >= MIN_RAW_F1_SCORE, f"CI's artifact: raw F1 {raw_f1:.3f} on its own split"


class TestModelEvaluation:
    """Test that model meets F1 score quality threshold on held-out test data."""

    def test_f1_score_meets_threshold(self, trained_model_path, labels_dir, monkeypatch):
        """Calibrated deployment predictions should achieve F1 >= 0.90.

        This test loads all labels, splits into train/test using segment-aware
        splitting (same as training), then evaluates both raw XGBoost classes
        and the actual production path: calibrated probabilities thresholded at
        ``settings.scoring_match_threshold``.
        """
        # CI trains one artifact from scratch; the second is the exact artifact
        # shipped to fresh installs. Both must clear the deployment gate and
        # agree on provenance and scores.
        matchers = {
            "ci-trained": MLMatcher(model_path=str(trained_model_path)),
            "bundled": MLMatcher(model_path=str(bundled_model_path())),
        }
        matcher = matchers["ci-trained"]
        # A shipped model (`crosswalk train --ship`) is refit on ALL labels, so the
        # holdout below is in-sample for it. Then the quality gates apply to CI's
        # 80% artifact, the bundled model's recorded holdout metrics must match
        # CI's, and its decisions are compared with a refit trained here.
        bundled_metadata = matchers["bundled"].training_metadata or {}
        bundled_refit = bundled_metadata.get("refit")
        split = bundled_metadata.get("split") or {}
        recipe = {
            "labels_dir": str(labels_dir),
            "seed": int(split.get("random_state", 42)),
            "test_size": float(split.get("test_size", 0.2)),
            "osm_examples": bool(
                (bundled_metadata.get("training_options") or {}).get("osm_examples", False)
            ),
            # The shipped recipe: every label but the reserved datasets, the current
            # holdout (the test tiles) included; train() leaves it out by default.
            "exclude_holdout": False,
        }
        reference = None
        ci_options = (matcher.training_metadata or {}).get("training_options") or {}
        if ci_options.get("exclude_holdout"):
            # `crosswalk train` leaves the current holdout (the test tiles) out by default,
            # but the shipped recipe splits every label, holdout included. Gate CI's artifact on
            # its own split, and compare the bundled model with the shipped recipe trained
            # here: a refit (whose metadata describes its 80% reporting model) or, for a
            # bundled model that isn't refit, that 80% model itself.
            _gate_on_own_split(matcher, labels_dir)
        # From here, the shipped recipe and its frame use the reserved datasets the bundled
        # model left out: models shipped before 2026-12-12 left Sapporo out, which has
        # joined development since. CI's own artifact was gated above on its own record.
        # Datasets reserved now stay out too: a shipped model never trained on one, so this
        # changes no reproduction, and no test trains on a held-out region (Christchurch).
        monkeypatch.setattr(
            holdout,
            "RESERVED_HOLDOUT_DATASETS",
            recorded_reserved_datasets(bundled_metadata.get("training_options") or {})
            | holdout.RESERVED_HOLDOUT_DATASETS,
        )
        if ci_options.get("exclude_holdout"):
            if bundled_refit:
                del matchers["ci-trained"]
                reference = MLMatcher()
                reference.train(refit_full=True, **recipe)
            else:
                matchers["ci-trained"] = MLMatcher()
                matchers["ci-trained"].train(**recipe)

        # Load all labels
        # The frame the shipped recipe splits: the holdout in, the reserved datasets out.
        all_labels = LabelStore.load_all(labels_dir, skip_errors=False, purpose="ship")

        if len(all_labels) == 0:
            pytest.skip("No labels found for evaluation")

        # Filter to valid labels (match/no_match)
        valid_labels = {"match", "no_match"}
        df = all_labels[all_labels["label"].isin(valid_labels)].copy()
        matcher._check_feature_versions(df, allow_stale_features=False)
        df = matcher._validate_training_pairs(df, max_hausdorff_m=1000.0)

        if len(df) < 100:
            pytest.skip(f"Not enough labels for evaluation (found {len(df)}, need >= 100)")

        # Segment-aware split (same as training) to get test set
        # Uses same parameters as training: test_size=0.2, random_state=42
        _, test_idx = segment_aware_split(df, test_size=0.2, random_state=42)
        test_df = df.iloc[test_idx].copy()

        # Extract features and labels (same as training evaluation)
        X_test, y_test = matcher._extract_features_and_labels(test_df, binary=True)
        X_test = matcher._cap_infinities(X_test)

        feature_records = test_df.reindex(columns=matcher.feature_names).to_dict("records")
        production_decisions = {}
        production_f1_scores = {}
        for artifact_name, artifact_matcher in matchers.items():
            assert artifact_matcher.feature_names == matcher.feature_names
            if artifact_name == "bundled" and bundled_refit:
                continue  # in-sample on this holdout; gated through holdout_metrics below

            # Raw diagnostic: XGBoost's built-in class prediction.
            y_pred_raw = artifact_matcher.model.predict(X_test)
            raw_f1 = f1_score(y_test, y_pred_raw, average=METRIC_AVERAGE)

            # Deployment gate: exercise MLMatcher.predict(), which applies the
            # loaded isotonic calibrator when production calibration is enabled.
            assert artifact_matcher.calibration_active, (
                f"{artifact_name} model regression must exercise calibrated "
                "production predictions; the model has no active calibrator or "
                "calibration was disabled."
            )
            production_probs = artifact_matcher.predict(feature_records)
            y_pred_production = (production_probs >= settings.scoring_match_threshold).astype(int)
            production_f1 = f1_score(y_test, y_pred_production, average=METRIC_AVERAGE)
            production_decisions[artifact_name] = y_pred_production
            production_f1_scores[artifact_name] = production_f1

            assert production_f1 >= MIN_PRODUCTION_F1_SCORE, (
                f"{artifact_name} production F1 {production_f1:.3f} below threshold "
                f"{MIN_PRODUCTION_F1_SCORE} at scoring_match_threshold="
                f"{settings.scoring_match_threshold:.3f} (raw F1={raw_f1:.3f}). "
                "Deployment-path model quality has regressed."
            )
            assert raw_f1 >= MIN_RAW_F1_SCORE, (
                f"{artifact_name} raw XGBoost F1 {raw_f1:.3f} below diagnostic "
                f"threshold {MIN_RAW_F1_SCORE} (production F1={production_f1:.3f})."
            )

        reporting = reference if reference is not None else matchers["ci-trained"]
        ci_metadata = reporting.training_metadata or {}
        # Datasets removed from the repo for licence reasons after the bundled model was
        # trained on them (Tokyo and Mumbai, 2026-12-12; the frozen v1.0 model still ships).
        # Its labels can't match the repo's any more, so the provenance checks give way to
        # the agreement gates below, on today's labels.
        licence_removed = _licence_removed_datasets_in(bundled_metadata)
        if licence_removed:
            import hashlib
            import warnings

            bundled_sha = hashlib.sha256(bundled_model_path().read_bytes()).hexdigest()
            assert bundled_sha == V1_BUNDLED_MODEL_SHA256, (
                "The bundled model trained on datasets removed from the repo for licence "
                f"reasons ({', '.join(sorted(licence_removed))}) and isn't the frozen v1.0 "
                "model. Retrain without them and reship."
            )
            assert licence_removed == V1_LICENCE_REMOVED, (
                f"Excluded datasets in the v1.0 model's training data changed: "
                f"{sorted(licence_removed)}"
            )
            warnings.warn(
                "Provenance checks skipped for the frozen v1.0 bundled model: it trained on "
                f"{', '.join(sorted(licence_removed))}, removed from the repo for licence "
                "reasons on 2026-12-12. The quality and agreement gates still run.",
                stacklevel=1,
            )
        else:
            assert ci_metadata.get("fingerprints") == bundled_metadata.get("fingerprints"), (
                "The bundled model was not trained from the same labeled data and split "
                "as CI's fresh artifact. Retrain and reship the bundled model."
            )
        reference_name = "ci-trained"
        if bundled_refit:
            recorded = bundled_metadata.get("holdout_metrics") or {}
            recorded_f1 = recorded.get("test_f1_production")
            assert recorded_f1 is not None, "Refit bundled model has no recorded holdout F1"
            assert recorded_f1 >= MIN_PRODUCTION_F1_SCORE, (
                f"Bundled model's recorded holdout production F1 {recorded_f1:.3f} is below "
                f"{MIN_PRODUCTION_F1_SCORE}."
            )
            ci_f1 = (
                ci_metadata["holdout_metrics"]["test_f1_production"]
                if reference is not None
                else production_f1_scores["ci-trained"]
            )
            if not licence_removed:
                assert abs(recorded_f1 - ci_f1) <= MAX_CROSS_PLATFORM_F1_DELTA, (
                    f"Bundled model's recorded holdout F1 {recorded_f1:.3f} differs from "
                    f"CI's {ci_f1:.3f} for the same split."
                )
            if reference is None:
                reference = MLMatcher()
                reference.train(refit_full=True, **recipe)
            if not licence_removed:
                assert (reference.training_metadata["refit"]["training_data_sha256"]) == (
                    bundled_refit.get("training_data_sha256")
                ), "The bundled refit was not trained on the current labels. Reship it."
            matchers["ci-refit"] = reference
            reference_name = "ci-refit"
            production_probs = reference.predict(feature_records)
            production_decisions[reference_name] = (
                production_probs >= settings.scoring_match_threshold
            ).astype(int)
            production_f1_scores[reference_name] = f1_score(
                y_test, production_decisions[reference_name], average=METRIC_AVERAGE
            )
            bundled_probs = matchers["bundled"].predict(feature_records)
            production_decisions["bundled"] = (
                bundled_probs >= settings.scoring_match_threshold
            ).astype(int)
            production_f1_scores["bundled"] = f1_score(
                y_test, production_decisions["bundled"], average=METRIC_AVERAGE
            )
        # XGBoost histogram construction and OOF isotonic knots are not
        # bit-identical across Linux/macOS or Python runtimes even with the same
        # data, split, params, and package versions. Gate the deployment
        # semantics instead of every floating-point probability.
        decision_agreement = np.mean(
            production_decisions[reference_name] == production_decisions["bundled"]
        )
        f1_delta = abs(production_f1_scores[reference_name] - production_f1_scores["bundled"])
        agreement_line = (
            "cross_platform_model_agreement "
            f"reference={reference_name} "
            f"holdout_rows={len(test_df)} "
            f"ci_production_f1={production_f1_scores[reference_name]:.6f} "
            f"bundled_production_f1={production_f1_scores['bundled']:.6f} "
            f"decision_agreement={decision_agreement:.6f} "
            f"absolute_f1_delta={f1_delta:.6f}"
        )
        print(agreement_line)
        if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
            with Path(summary_path).open("a", encoding="utf-8") as summary:
                summary.write(f"### Cross-platform model agreement\n\n`{agreement_line}`\n")
        # Emit the complete diagnostics before either gate. A red agreement/F1
        # check is exactly when the step summary is most useful for triage.
        assert decision_agreement >= MIN_CROSS_PLATFORM_DECISION_AGREEMENT, (
            f"Bundled and freshly trained deployment decisions agree on only "
            f"{decision_agreement:.1%} of holdout rows; expected at least "
            f"{MIN_CROSS_PLATFORM_DECISION_AGREEMENT:.1%}."
        )
        assert f1_delta <= MAX_CROSS_PLATFORM_F1_DELTA, (
            f"Bundled and freshly trained production F1 differ by {f1_delta:.3f}; "
            f"maximum allowed cross-platform delta is {MAX_CROSS_PLATFORM_F1_DELTA:.3f}."
        )
