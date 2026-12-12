"""Training regression test - verify model quality hasn't degraded."""

import os

import pytest

from crosswalk.matching.ml import train_model

pytestmark = pytest.mark.skipif(
    os.environ.get("GITHUB_ACTIONS") != "true",
    reason="Training regression test only runs on CI",
)

# Minimum acceptable thresholds
MIN_TEST_ACCURACY = 0.88
MIN_CV_F1_MEAN = 0.88


class TestTrainingRegression:
    """Regression tests for ML model training."""

    def test_training_meets_quality_thresholds(self, labels_dir, tmp_path):
        """The 83-feature model trained on all development labels meets both thresholds.

        It is the lab's model (``crosswalk train``), not the engine model, trained on the human
        labels plus the OSM-drift examples (``osm_examples=True``, the shipped recipe). The
        numbers are on its seed-42 segment-grouped split, not across regions.

        Trains the model once and verifies both metrics to avoid redundant
        expensive training operations.
        """
        results = train_model(
            labels_dir=str(labels_dir),
            output_path=str(tmp_path / "test_model.joblib"),
            osm_examples=True,  # the shipped recipe
        )

        # Check accuracy threshold
        assert results["test_accuracy"] >= MIN_TEST_ACCURACY, (
            f"Test accuracy {results['test_accuracy']:.3f} below threshold {MIN_TEST_ACCURACY}"
        )

        # Check F1 threshold
        assert results["cv_f1_mean"] >= MIN_CV_F1_MEAN, (
            f"CV F1 mean {results['cv_f1_mean']:.3f} below threshold {MIN_CV_F1_MEAN}"
        )
