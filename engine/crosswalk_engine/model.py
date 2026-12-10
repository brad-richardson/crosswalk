# SPDX-License-Identifier: MIT
"""Load the matching model and turn features into match probabilities."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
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
        version: Names the model: a hash of its two files (``model_version``). Every score
            row carries it.
    """

    booster: xgboost.Booster
    calibration_scores: np.ndarray
    calibration_probabilities: np.ndarray
    version: str = "unknown"

    @classmethod
    def load_bundled(cls) -> "MatchModel":
        """Load the model that ships inside this package (``_model/``).

        It is the model the package was tested with, so a copy of the folder or a wheel
        needs no other file. ``load`` checks it as it checks any other.
        """
        return cls.load(*bundled_model_files())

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
            model_version(model_json, manifest),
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


# The model that ships with the package, read as package data so that it travels with the
# folder: a wheel, a zip on Spark's path, or a copy under another package name.
BUNDLED_FOLDER = "_model"
BUNDLED_MODEL = "spark_model.json"
BUNDLED_MANIFEST = "spark_manifest.json"


def bundled_model_files() -> tuple[bytes, dict[str, Any]]:
    """Return the bundled model's two files: the model's bytes and the parsed manifest."""
    folder = files(__package__) / BUNDLED_FOLDER
    model_json = (folder / BUNDLED_MODEL).read_bytes()
    manifest = json.loads((folder / BUNDLED_MANIFEST).read_text(encoding="utf-8"))
    return model_json, manifest


def model_version(model_json: bytes, manifest: Mapping[str, Any]) -> str:
    """Name a model by its contents: the first 12 hex digits of a SHA-256 of both files.

    The manifest counts because it holds the calibration. It is hashed in a canonical form
    (sorted keys), so the same model gets the same name however its manifest was written.
    """
    digest = hashlib.sha256(bytes(model_json))
    digest.update(b"\0")
    digest.update(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()[:12]
