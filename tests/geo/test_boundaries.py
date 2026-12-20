import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from fluoride.exceptions import DataFormatError
from fluoride.geo.boundaries import IndiaBoundaries


@pytest.fixture
def shapes(tmp_path):
    country = gpd.GeoDataFrame(geometry=[box(70, 20, 72, 21)], crs="EPSG:4326")
    states = gpd.GeoDataFrame(
        {"State_Name": ["A", "A", "B"]},
        geometry=[box(70, 20, 70.5, 21), box(70.5, 20, 71, 21), box(71, 20, 72, 21)],
        crs="EPSG:4326",
    )
    # The real shapefiles are in Web Mercator.
    country.to_crs("EPSG:3857").to_file(tmp_path / "country.shp")
    states.to_crs("EPSG:3857").to_file(tmp_path / "states.shp")
    return IndiaBoundaries(tmp_path / "country.shp", tmp_path / "states.shp")


def points():
    return pd.DataFrame(
        {"LONGITUDE": [70.7, 10.0, 71.5], "LATITUDE": [20.5, 10.0, 20.5]},
        index=[5, 6, 7],
    )


def test_assign_states(shapes):
    states = shapes.assign_states(points())
    assert states.index.tolist() == [5, 6, 7]
    assert states[5] == "A" and pd.isna(states[6]) and states[7] == "B"


def test_inside_country(shapes):
    assert shapes.inside(points()).index.tolist() == [5, 7]


def test_states_are_dissolved(shapes):
    assert sorted(shapes.states.State_Name) == ["A", "B"]


def test_missing_shapefile_names_path(tmp_path):
    with pytest.raises(DataFormatError, match="no.shp"):
        IndiaBoundaries(tmp_path / "no.shp", tmp_path / "no.shp")
