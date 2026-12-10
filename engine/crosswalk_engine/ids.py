# SPDX-License-Identifier: MIT
"""Each id names one line: the overlap fractions in the output refer to that line."""

import numpy as np
import pandas as pd
import shapely


def check_one_line_per_id(ids: pd.Series, lines: np.ndarray, name: str) -> None:
    """Refuse an id given with two different lines: the spans would refer to either.

    Rows without a readable line or an id are left out, and so are lines with a NaN or
    infinite coordinate: they are never scored, and NaN never equals itself. The same line
    given twice is fine.

    Raises:
        ValueError: Naming one such id.
    """
    ids = pd.Series(ids.to_numpy(dtype=object))
    readable = ~shapely.is_missing(lines) & ids.notna().to_numpy()
    coords, owner = shapely.get_coordinates(lines, return_index=True)
    not_finite = np.unique(owner[~np.isfinite(coords).all(axis=1)])
    readable[not_finite] = False
    if not ids[readable].duplicated().any():
        return
    codes, _ = pd.factorize(ids[readable])
    _, first = np.unique(codes, return_index=True)
    usable = lines[readable]
    same = shapely.equals_exact(usable, usable[first[codes]], tolerance=0.0)
    if not same.all():
        example = ids[readable].iloc[int(np.argmin(same))]
        raise ValueError(
            f"{name} give the id {example!r} two different lines; give each line its own id"
        )
