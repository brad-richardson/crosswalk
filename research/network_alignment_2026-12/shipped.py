"""The shipped engine model (34 features, calibrated), as the engine scores pairs."""

import numpy as np
from crosswalk_engine.model import MatchModel

from crosswalk.spark import spark_manifest, spark_model_json

_MODEL = None


def model() -> MatchModel:
    global _MODEL
    if _MODEL is None:
        _MODEL = MatchModel.load(spark_model_json().encode(), spark_manifest())
    return _MODEL


def score(matrix: np.ndarray) -> np.ndarray:
    """Calibrated probability; NaN where the row has no features."""
    m = model()
    p = np.asarray(m.calibrate(m.predict_raw_scores(matrix)), dtype=float)
    p[np.isnan(matrix).all(axis=1)] = np.nan
    return p
