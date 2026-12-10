# SPDX-License-Identifier: MIT
"""Load the matching model and turn features into match probabilities."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import xgboost

from .contract import FEATURE_VERSION, MODEL_FEATURE_NAMES


@dataclass(frozen=True)
class MatchModel:
    """The XGBoost model, and the calibration that makes its scores usable as probabilities.

    Attributes:
        booster: Reads a matrix with ``MODEL_FEATURE_NAMES`` columns.
        calibration_scores: Raw scores, ascending.
        calibration_probabilities: The probability at each of those scores.
    """

    booster: xgboost.Booster
    calibration_scores: np.ndarray
    calibration_probabilities: np.ndarray

    @classmethod
    def load(cls, model_json: bytes, manifest: Mapping[str, Any]) -> "MatchModel":
        """Load the model from its two files.

        Args:
            model_json: The contents of ``spark_model.json``.
            manifest: The parsed ``spark_manifest.json``.

        Raises:
            ValueError: If the model wants other features than this package computes, was
                trained on another feature version, or was saved by a newer XGBoost. Each
                would give wrong scores without an error.
        """
        if tuple(manifest["features"]) != MODEL_FEATURE_NAMES:
            raise ValueError("the model's features don't match crosswalk_engine.contract")
        if manifest.get("feature_version") != FEATURE_VERSION:
            raise ValueError(
                f"the model was trained on feature version {manifest.get('feature_version')!r}, "
                f"this code computes {FEATURE_VERSION!r}"
            )
        saved_by = tuple(json.loads(model_json)["version"][:2])
        installed = tuple(int(part) for part in xgboost.__version__.split(".")[:2])
        if installed < saved_by or installed[0] != saved_by[0]:
            raise ValueError(f"XGBoost {installed} can't safely read a model from {saved_by}")
        booster = xgboost.Booster({"nthread": 1})
        booster.load_model(bytearray(model_json))
        if booster.num_features() != len(MODEL_FEATURE_NAMES):
            raise ValueError("the model and its manifest have different feature counts")
        calibration = manifest["calibration"]
        return cls(
            booster,
            np.asarray(calibration["x_thresholds"], dtype=np.float64),
            np.asarray(calibration["y_thresholds"], dtype=np.float64),
        )

    def predict_raw_scores(self, matrix: np.ndarray) -> np.ndarray:
        """Return the uncalibrated score per row, or NaN for rows without any feature."""
        scores = np.full(len(matrix), np.nan)
        usable = ~np.isnan(matrix).all(axis=1)
        if usable.any():
            scores[usable] = self.booster.inplace_predict(matrix[usable].astype(np.float32))
        return scores

    def calibrate(self, raw_scores: np.ndarray) -> np.ndarray:
        """Turn raw scores into the probability that the two roads are the same."""
        return np.interp(raw_scores, self.calibration_scores, self.calibration_probabilities)
