"""Country and state shapes of India."""

from pathlib import Path

import geopandas as gpd
import pandas as pd

from fluoride.exceptions import DataFormatError

_CRS = "EPSG:4326"


class IndiaBoundaries:
    """Answers which points are in India and in which state."""

    def __init__(self, country: Path, states: Path) -> None:
        self.country = self._read(country)
        self.states = self._read(states).dissolve(by="State_Name").reset_index()

    @staticmethod
    def _read(path: Path) -> gpd.GeoDataFrame:
        if not Path(path).is_file():
            raise DataFormatError(f"Shapefile not found: {path}")
        return gpd.read_file(path).to_crs(_CRS)

    @staticmethod
    def _points(frame: pd.DataFrame) -> gpd.GeoDataFrame:
        geometry = gpd.points_from_xy(frame["LONGITUDE"], frame["LATITUDE"])
        return gpd.GeoDataFrame(geometry=geometry, index=frame.index, crs=_CRS)

    def inside(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Rows whose point lies inside the country."""
        joined = gpd.sjoin(
            self._points(frame), self.country[["geometry"]], predicate="within"
        )
        return frame[frame.index.isin(joined.index)]

    def assign_states(self, frame: pd.DataFrame) -> pd.Series:
        """The state of every row, NaN for points outside all states."""
        joined = gpd.sjoin(
            self._points(frame),
            self.states[["State_Name", "geometry"]],
            predicate="within",
        )
        names = joined["State_Name"]
        return names[~names.index.duplicated()].reindex(frame.index)
