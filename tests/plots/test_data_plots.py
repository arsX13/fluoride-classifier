import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box

from fluoride.artifacts import ArtifactStore
from fluoride.geo.raster import RasterMap
from fluoride.plots.exploration import ExplorationPlotter
from fluoride.plots.maps import MapPlotter

COLUMNS = [
    "PH",
    "EC",
    "NITRATE",
    "BICARBONATE",
    "CA",
    "AVG_PRECIPITATION_LAST_YEAR",
    "CALCISOLS_PROBABILITY",
]


def features(size=120):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {column: rng.uniform(1, 9, size) for column in [*COLUMNS, "MG", "NA"]}
    )
    frame["FLUORIDE"] = rng.uniform(0, 3, size)
    frame["FLUORIDE_OVER_LIMIT"] = (frame.FLUORIDE > 1.5).astype(int)
    frame["FLUORIDE_OVER_LIMIT_1"] = (frame.FLUORIDE > 1.0).astype(int)
    frame["year"] = rng.integers(2001, 2004, size)
    frame["STATE_NAME"] = rng.choice(["A", "B"], size)
    frame["LONGITUDE"] = rng.uniform(70, 72, size)
    frame["LATITUDE"] = rng.uniform(20, 22, size)
    return frame


class Boundaries:
    states = gpd.GeoDataFrame(
        {"State_Name": ["A", "B"]},
        geometry=[box(70, 20, 71, 22), box(71, 20, 72, 22)],
        crs="EPSG:4326",
    )

    def inside(self, frame):
        return frame


def exploration(tmp_path):
    plotter = ExplorationPlotter(ArtifactStore(tmp_path))
    return plotter.plot(features(), COLUMNS)


def maps(tmp_path):
    store = ArtifactStore(tmp_path)
    for name in ("rain", "soil", "precipitation_2001"):
        grid = np.arange(16, dtype=float).reshape(4, 4)
        RasterMap(grid, from_origin(70, 22, 0.5, 0.5)).write(store.map(name))
    plotter = MapPlotter(store, Boundaries(), store.map("rain"), store.map("soil"))
    return plotter.plot(features())


@pytest.mark.parametrize(
    "make, expected",
    [
        (
            exploration,
            {
                "top_correlations",
                "all_parameters",
                "box_parameters",
                "box_by_year",
                "box_by_state",
                "pair_plot",
                "pca_variance",
            },
        ),
        (
            maps,
            {
                "high_fluoride_by_year",
                "limit_1_5_vs_1",
                "over_rainfall",
                "over_calcisols",
            },
        ),
    ],
)
def test_writes_figures(tmp_path, make, expected):
    paths = make(tmp_path)
    assert {path.stem for path in paths} == expected
    assert all(path.stat().st_size > 1000 for path in paths)
    assert not plt.get_fignums()


@pytest.mark.parametrize("method", ["_boxes", "_boxes_by_year"])
def test_flat_box_panels_say_how_many_values_are_zero(tmp_path, monkeypatch, method):
    frame = features()
    frame["FE"] = [1.0] * 12 + [0.0] * (len(frame) - 12)
    plotter = ExplorationPlotter(ArtifactStore(tmp_path))
    titles = []
    monkeypatch.setattr(
        plotter,
        "save",
        lambda figure, name: titles.extend(a.get_title() for a in figure.axes),
    )
    getattr(plotter, method)(frame, ["FE", "PH"])
    plt.close("all")
    assert "FE (90% are 0)" in titles
    assert not any("PH" in title and "are 0" in title for title in titles)
