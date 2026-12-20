"""Add the map values and the targets to the cleaned table."""

from pathlib import Path

import numpy as np
import pandas as pd

from fluoride.config import FeaturesConfig
from fluoride.geo.raster import RasterMap

RAINFALL = "AVG_PRECIPITATION_LAST_YEAR"
CALCISOLS = "CALCISOLS_PROBABILITY"
TARGET = "FLUORIDE_OVER_LIMIT"
SECONDARY_TARGET = "FLUORIDE_OVER_LIMIT_1"


class FeatureBuilder:
    """Builds the model-ready table."""

    def __init__(
        self, cfg: FeaturesConfig, rainfall: dict[int, Path], calcisols: Path
    ) -> None:
        self.cfg = cfg
        self.rainfall = rainfall
        self.calcisols = calcisols

    def build(self, clean: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        """Return the features and how many rows were dropped for each reason."""
        frame = clean[clean["year"] >= self.cfg.first_year].copy()
        dropped = {"before_first_year": len(clean) - len(frame)}

        frame[RAINFALL] = self._previous_year_rain(frame)
        dropped["no_rainfall"] = int(frame[RAINFALL].isna().sum())
        frame = frame.dropna(subset=[RAINFALL])

        frame[CALCISOLS] = self._sample(self.calcisols, frame)
        dropped["no_calcisols"] = int(frame[CALCISOLS].isna().sum())
        frame = frame.dropna(subset=[CALCISOLS])

        fluoride = frame["FLUORIDE"]
        frame[TARGET] = (fluoride > self.cfg.target_threshold).astype(int)
        frame[SECONDARY_TARGET] = (fluoride > self.cfg.secondary_threshold).astype(int)
        return frame.reset_index(drop=True), dropped

    def _previous_year_rain(self, frame: pd.DataFrame) -> pd.Series:
        rain = pd.Series(np.nan, index=frame.index)
        for year, rows in frame.groupby("year"):
            path = self.rainfall.get(int(year) - 1)
            if path is not None:
                rain[rows.index] = self._sample(path, rows)
        return rain

    def _sample(self, path: Path, frame: pd.DataFrame) -> np.ndarray:
        return RasterMap.read(path).sample(
            frame["LONGITUDE"].to_numpy(),
            frame["LATITUDE"].to_numpy(),
            self.cfg.nearest_cells,
        )
