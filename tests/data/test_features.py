import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin

from conftest import DEFAULT_CONFIG
from fluoride.config import ProjectConfig
from fluoride.data.features import FeatureBuilder
from fluoride.data.splitting import DatasetSplitter
from fluoride.exceptions import DataFormatError
from fluoride.geo.raster import RasterMap

RAIN_2001 = 50.0
TRANSFORM = from_origin(70, 22, 1, 1)


@pytest.fixture
def builder(tmp_path):
    RasterMap(np.full((2, 2), 30.0), TRANSFORM).write(tmp_path / "2000.tif")
    rain = np.full((2, 2), RAIN_2001)
    RasterMap(rain, TRANSFORM).write(tmp_path / "2001.tif")
    soil = np.array([[5.0, np.nan], [6.0, 7.0]])
    RasterMap(soil, TRANSFORM).write(tmp_path / "soil.tif")
    cfg = ProjectConfig.load(DEFAULT_CONFIG).features
    cfg = type(cfg)(**{**cfg.__dict__, "nearest_cells": 0})
    return FeatureBuilder(
        cfg,
        {2000: tmp_path / "2000.tif", 2001: tmp_path / "2001.tif"},
        tmp_path / "soil.tif",
    )


def rows(**columns):
    size = len(next(iter(columns.values())))
    base = {
        "year": [2002] * size,
        "LONGITUDE": [70.5] * size,
        "LATITUDE": [21.5] * size,
        "FLUORIDE": [0.0] * size,
    }
    return pd.DataFrame(base | columns)


def test_features_use_previous_year(builder):
    frame, dropped = builder.build(rows(year=[2000, 2002]))
    assert frame.AVG_PRECIPITATION_LAST_YEAR.tolist() == [RAIN_2001]
    assert frame.CALCISOLS_PROBABILITY.tolist() == [5.0]
    assert dropped == {"before_first_year": 1, "no_rainfall": 0, "no_calcisols": 0}


def test_dropped_rows_are_counted(builder):
    frame, dropped = builder.build(
        rows(year=[2002, 2009, 2002], LONGITUDE=[70.5, 70.5, 71.5])
    )
    assert len(frame) == 1
    assert dropped == {"before_first_year": 0, "no_rainfall": 1, "no_calcisols": 1}


def test_target_is_strictly_above(builder):
    frame, _ = builder.build(rows(FLUORIDE=[1.5, 1.51]))
    assert frame.FLUORIDE_OVER_LIMIT.tolist() == [0, 1]
    assert frame.FLUORIDE_OVER_LIMIT_1.tolist() == [1, 1]


def frame_100():
    return pd.DataFrame(
        {"a": np.arange(100), "b": np.arange(100), "FLUORIDE_OVER_LIMIT": [0, 1] * 50}
    )


def test_split_is_reproducible():
    splitter = DatasetSplitter(["a", "b"], 0.3, 42)
    first, second = splitter.split(frame_100()), splitter.split(frame_100())
    assert len(first.X_test) == 30 and len(first.X_train) == 70
    assert first.test_index.equals(second.test_index)
    assert first.feature_names == ("a", "b")
    assert first.X_test[:, 0].tolist() == first.test_index.tolist()


def test_split_names_missing_feature():
    with pytest.raises(DataFormatError, match="zz"):
        DatasetSplitter(["a", "zz"], 0.3, 42).split(frame_100())
