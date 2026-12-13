# SPDX-License-Identifier: MIT
"""Load the matching model and turn features into match probabilities."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from typing import TYPE_CHECKING, Any

import numpy as np

from .contract import FEATURE_VERSION, MODEL_FEATURE_NAMES

if TYPE_CHECKING:
    import xgboost

#: Raised, as an ImportError, when a model is loaded without XGBoost installed.
MISSING_XGBOOST = (
    "loading the model needs XGBoost: install crosswalk-engine with the [xgboost] extra "
    "(the full build) or the [xgboost-cpu] extra (the CPU-only build), not both"
)


def _xgboost():
    """The xgboost module, imported when a model is loaded, not with this module.

    XGBoost comes from one of two extras, so the engine imports without it; loading a
    model without it raises an ImportError naming both extras.
    """
    try:
        import xgboost
    except ModuleNotFoundError as error:
        if error.name != "xgboost":
            raise
        raise ImportError(MISSING_XGBOOST) from error
    return xgboost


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

    booster: "xgboost.Booster"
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
            ImportError: If XGBoost isn't installed (``MISSING_XGBOOST``).
            ValueError: If the model file isn't the one the manifest names
                (``model_sha256``), the model wants other features than this package
                computes, was trained on another feature version, or was saved by a newer
                XGBoost, or the calibration isn't a monotone map into [0, 1]. Each would give
                wrong scores without an error.
        """
        xgboost = _xgboost()
        _check_digest(model_json, manifest)
        if tuple(manifest["features"]) != MODEL_FEATURE_NAMES:
            raise ValueError(
                "the model's features don't match crosswalk_engine.contract"
            )
        if manifest.get("feature_version") != FEATURE_VERSION:
            raise ValueError(
                f"the model was trained on feature version {manifest.get('feature_version')!r}, "
                f"this code computes {FEATURE_VERSION!r}"
            )
        saved_by = tuple(json.loads(model_json)["version"][:2])
        installed = tuple(int(part) for part in xgboost.__version__.split(".")[:2])
        if installed < saved_by or installed[0] != saved_by[0]:
            raise ValueError(
                f"XGBoost {installed} can't safely read a model from {saved_by}"
            )
        booster = xgboost.Booster({"nthread": 1})
        booster.load_model(bytearray(model_json))
        if booster.num_features() != len(MODEL_FEATURE_NAMES):
            raise ValueError("the model and its manifest have different feature counts")
        return cls(
            booster, *_calibration(manifest), model_version(model_json, manifest)
        )

    def predict_raw_scores(self, matrix: np.ndarray) -> np.ndarray:
        """Return the uncalibrated score per row, or NaN for rows without any feature."""
        scores = np.full(len(matrix), np.nan)
        usable = ~np.isnan(matrix).all(axis=1)
        if usable.any():
            scores[usable] = self.booster.inplace_predict(
                matrix[usable].astype(np.float32)
            )
        return scores

    def calibrate(self, raw_scores: np.ndarray) -> np.ndarray:
        """Turn raw scores into the probability that the two roads are the same."""
        return np.interp(
            raw_scores, self.calibration_scores, self.calibration_probabilities
        )


# The manifest's key for the SHA-256 of the model file it goes with (``model_digest``).
MODEL_DIGEST_KEY = "model_sha256"


def model_digest(model_json: bytes) -> str:
    """The SHA-256 of a model file's bytes, in hex, as a manifest's ``model_sha256``."""
    return hashlib.sha256(bytes(model_json)).hexdigest()


def _check_digest(model_json: bytes, manifest: Mapping[str, Any]) -> None:
    """Refuse a model file other than the one the manifest was written for.

    Any booster with as many features would load and score, with the other's calibration.
    """
    digest = manifest.get(MODEL_DIGEST_KEY)
    if not isinstance(digest, str):
        raise ValueError(  # noqa: TRY004 - a missing digest, not a wrong type
            f"the manifest has no {MODEL_DIGEST_KEY}, so it can't be checked against the "
            "model file: add the model file's model_digest to it"
        )
    if digest != model_digest(model_json):
        raise ValueError(
            f"the model file isn't the one its manifest was written for ({MODEL_DIGEST_KEY} "
            "differs)"
        )


def _calibration(manifest: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The calibration knots, checked: a monotone map of raw scores into [0, 1].

    ``np.interp`` checks none of this, and returns nonsense for knots out of order.
    """
    calibration = manifest.get("calibration")
    try:
        scores = np.asarray(calibration["x_thresholds"], dtype=np.float64)
        probabilities = np.asarray(calibration["y_thresholds"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "the manifest's calibration must have x_thresholds and y_thresholds, lists of numbers"
        ) from error
    if scores.ndim != 1 or scores.shape != probabilities.shape or len(scores) == 0:
        raise ValueError(
            "the calibration's x_thresholds and y_thresholds must be lists of one length"
        )
    if not (np.isfinite(scores).all() and np.isfinite(probabilities).all()):
        raise ValueError("the calibration's thresholds must be finite numbers")
    if (np.diff(scores) <= 0).any():
        raise ValueError("the calibration's x_thresholds must increase")
    if (np.diff(probabilities) < 0).any():
        raise ValueError("the calibration's y_thresholds must not decrease")
    if probabilities.min() < 0 or probabilities.max() > 1:
        raise ValueError(
            "the calibration's y_thresholds must be probabilities, from 0 to 1"
        )
    return scores, probabilities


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
    Its ``model_sha256`` is left out: it only repeats the model file, which is hashed
    already, so adding it to a manifest doesn't rename the model.
    """
    digest = hashlib.sha256(bytes(model_json))
    digest.update(b"\0")
    named = {key: value for key, value in manifest.items() if key != MODEL_DIGEST_KEY}
    digest.update(json.dumps(named, sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()[:12]
