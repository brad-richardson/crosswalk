"""Small pandas helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd


def set_cell(df: pd.DataFrame, idx: Any, col: str, value: Any) -> None:
    """Assign one cell, widening the column to ``object`` if its dtype can't hold ``value``.

    pandas < 3 silently upcast a column on an incompatible scalar assignment
    (e.g. a bool or str into an all-NaN float64 column read from CSV or
    parquet). pandas 3 raises ``TypeError`` instead. This keeps the old
    behaviour explicitly for the label and data stores, whose optional columns
    often start out all-missing.
    """
    try:
        df.at[idx, col] = value
    except (TypeError, ValueError):
        df[col] = df[col].astype(object)
        df.at[idx, col] = value
