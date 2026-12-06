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
    except TypeError:
        # pandas 3 raises TypeError for every dtype mismatch. ValueError means a
        # shape mistake (e.g. a list into a scalar cell) and must surface here.
        df[col] = df[col].astype(object)
        df.at[idx, col] = value


def na_to_none(value: Any) -> Any:
    """Map a scalar missing value (None, NaN, pd.NA, NaT) to None; pass anything else through.

    pandas 3 reads null strings as NaN (its ``str`` dtype) where pandas 2 gave
    None, so ``x is not None`` checks on such values no longer catch missing.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and value != value:
        return None
    return value


def str_nulls_to_none(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with its pandas ``str``-dtype columns as object, nulls as None.

    Restores pandas 2's representation (object dtype, None for missing) before
    ``to_dict`` so per-row consumers that test ``x is None`` or truthiness keep
    working. Non-string columns are left untouched, so this stays cheap.
    """
    cols = [c for c in df.columns if isinstance(df[c].dtype, pd.StringDtype)]
    if not cols:
        return df
    out = df.copy(deep=False)
    for c in cols:
        out[c] = out[c].astype(object).where(out[c].notna(), None)
    return out
