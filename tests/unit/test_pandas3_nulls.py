"""pandas 3 reads null strings as NaN (str dtype) where pandas 2 gave None.

Regression guards for the places that relied on ``x is None`` / truthiness.
"""

import math

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

import crosswalk.labeling.data_loader as dl
from crosswalk.labeling.data_store import DataStore
from crosswalk.utils.frames import na_to_none, set_cell, str_nulls_to_none


@pytest.mark.parametrize("missing", [None, float("nan"), np.nan, pd.NA, pd.NaT])
def test_na_to_none_maps_missing(missing):
    assert na_to_none(missing) is None


@pytest.mark.parametrize("value", ["footway", 0.0, 0, False, [1], {"a": 1}])
def test_na_to_none_passes_values(value):
    assert na_to_none(value) == value


def test_str_nulls_to_none_restores_object_none():
    df = pd.DataFrame({"s": pd.array(["a", None], dtype="str"), "f": [1.0, np.nan]})
    out = str_nulls_to_none(df)
    assert out["s"].tolist() == ["a", None]
    assert math.isnan(out["f"].iloc[1])  # numeric columns untouched


def test_set_cell_surfaces_shape_errors():
    df = pd.DataFrame({"x": [1.0, 2.0]})
    set_cell(df, 0, "x", True)  # dtype mismatch widens, as pandas 2 did
    assert df.at[0, "x"] is True
    df2 = pd.DataFrame({"x": [1.0, 2.0]})
    with pytest.raises(ValueError):
        set_cell(df2, 0, "x", [1, 2])


def test_null_overture_subclass_is_stored_as_none(tmp_path):
    """An Overture parquet row with a null subclass must not be labelled as "nan"."""
    ref = pd.DataFrame({"id": ["r1"], "class": ["footway"], "subclass": [None]})
    path = tmp_path / "ref.parquet"
    ref.to_parquet(path)
    row = str_nulls_to_none(pd.read_parquet(path)).set_index("id").to_dict("index")["r1"]
    raw = pd.read_parquet(path).set_index("id").to_dict("index")["r1"]

    for data in (row, raw):  # with and without the frame-level conversion
        attrs = dl.extract_pair_attributes(
            data,
            {"class": "footway", "subclass": "sidewalk"},
            "class",
            "class",
            0.0,
            1.0,
            0.0,
            1.0,
            False,
            False,
            True,
            True,
            True,
            True,
        )
        assert attrs[4] is None, attrs

    store = DataStore("ds", data_dir=tmp_path / "data")
    store.add(
        gers_id="r1",
        target_id="t1",
        ref_geometry=LineString([(0, 0), (1, 1)]),
        target_geometry=LineString([(0, 0.1), (1, 1.1)]),
        ref_class="footway",
        ref_subclass=float("nan"),
    )
    pair = store.get_pair("r1", "t1")
    assert pair["ref_subclass"] is None
    assert pair["ref_class"] == "footway"


def test_cached_candidate_without_aligned_geometry_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "get_cache_path", lambda dataset_id: tmp_path / f"{dataset_id}.parquet")
    cand = dl.CandidatePairView(
        ref_id="r1",
        target_id="t1",
        ref_geometry=LineString([(0, 0), (1, 1)]),
        target_geometry=LineString([(0, 0.1), (1, 1.1)]),
        ref_name=None,
        target_name=None,
        ref_class=None,
        target_class=None,
        decision="review",
        confidence=0.5,
    )
    dl.save_candidates_to_cache("ds", [cand])
    loaded = dl.load_cached_candidates("ds")
    assert loaded is not None and len(loaded) == 1
    assert loaded[0].ref_aligned_geometry is None
    assert loaded[0].ref_subclass is None
