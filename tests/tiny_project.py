"""Synthetic inputs that run through every stage in about a minute."""

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from rasterio.transform import from_origin
from shapely.geometry import box

from fluoride.data.cleaning import MEASUREMENT_COLUMNS
from fluoride.geo.raster import RasterMap


def _workbook(path, seed, names):
    rng = np.random.default_rng(seed)
    size = 250
    frame = pd.DataFrame(
        {column: rng.uniform(1, 9, size).round(2) for column in MEASUREMENT_COLUMNS}
    )
    frame["FLUORIDE"] = (frame.EC / 4 + rng.normal(0, 0.3, size)).clip(0).round(2)
    frame["SITE_ID"] = [f"W{i}" for i in range(size)]
    frame["SITE_TYPE"] = "DUG WELL"
    frame["year"] = rng.integers(2001, 2004, size)
    frame[names[0]] = rng.uniform(20.1, 21.9, size).round(4)
    frame[names[1]] = rng.uniform(70.1, 71.9, size).round(4)
    frame["STATE_NAME"] = np.where(frame[names[1]] < 71, "A", "B")
    frame.to_excel(path, index=False)


def build(root, config):
    _workbook(root / "a.xlsx", 0, ("LATITUDE", "LONGITUDE"))
    _workbook(root / "b.xlsx", 1, ("LATITUD", "LOGITUD"))
    country = gpd.GeoDataFrame(geometry=[box(70, 20, 72, 22)], crs="EPSG:4326")
    country.to_file(root / "country.shp")
    gpd.GeoDataFrame(
        {"State_Name": ["A", "B"]},
        geometry=[box(70, 20, 71, 22), box(71, 20, 72, 22)],
        crs="EPSG:4326",
    ).to_file(root / "states.shp")
    rng = np.random.default_rng(2)
    transform = from_origin(70, 22, 0.5, 0.5)
    (root / "rain").mkdir()
    for year in range(2000, 2019):
        grid = rng.uniform(10, 200, (4, 4))
        RasterMap(grid, transform).write(root / "rain" / f"{year}_precipitation.tif")
    RasterMap(rng.uniform(0, 40, (4, 4)), transform).write(root / "soil.tif")

    config["paths"] |= {
        "raw_files": ["a.xlsx", "b.xlsx"],
        "country_shape": "country.shp",
        "state_shape": "states.shp",
        "legacy_csv": "unused.csv",
        "artifacts": "artifacts",
        "rainfall_dir": "rain",
        "calcisols_url": "soil.tif",
    }
    for model in config["models"].values():
        model |= {"trials": 2, "cv_folds": 2, "search_jobs": 1}
    forest = config["models"]["random_forest"]
    forest["estimator"] |= {"n_estimators": 10, "min_samples_leaf": 5}
    forest["search_space"]["n_estimators"] = {"type": "int", "low": 5, "high": 10}
    forest["search_space"]["min_samples_leaf"] = {"type": "int", "low": 2, "high": 9}
    boost = config["models"]["adaboost"]
    boost["estimator"]["n_estimators"] = 10
    boost["estimator"]["estimator"]["max_depth"] = 2
    boost["search_space"]["n_estimators"] = {"type": "int", "low": 5, "high": 10}
    boost["search_space"]["estimator__max_depth"] = {"type": "int", "low": 1, "high": 3}
    network = config["models"]["neural_network"]
    network["estimator"] |= {"neurons": 8, "layers": 1, "batch_size": 64, "epochs": 2}
    network["search_space"] = {
        "dropout": {"type": "float", "low": 0.1, "high": 0.4},
    }
    # Switched on by the tests that need it, as creating the database is slow.
    config["tracking"] |= {"enabled": False, "folder": "tracking"}
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path
