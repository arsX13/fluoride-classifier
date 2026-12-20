"""Figures that put the samples on the map of India."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from fluoride.artifacts import ArtifactStore
from fluoride.data.features import SECONDARY_TARGET, TARGET
from fluoride.geo.raster import RasterMap
from fluoride.plots.base import EDGE, GREY, RED, YELLOW, Plotter

RAIN_MAX = 250  # mm per month
CALCISOLS_MAX = 40  # percent
_PIXELS = 1500  # large maps are thinned to about this many cells per side


class MapPlotter(Plotter):
    """Where the high-fluoride samples are."""

    group = "maps"

    def __init__(
        self,
        store: ArtifactStore,
        boundaries: Any,
        rainfall_average: Path,
        calcisols: Path,
    ) -> None:
        super().__init__(store)
        self.boundaries = boundaries
        self.rainfall_average = rainfall_average
        self.calcisols = calcisols

    def plot(self, features: pd.DataFrame) -> list[Path]:
        """Draw every map figure from the samples inside India."""
        samples = self.boundaries.inside(features)
        high = samples[samples[TARGET] == 1]
        return [
            self._by_year(high),
            self._limits(samples),
            self._over_rainfall(samples),
            self._over_calcisols(high),
        ]

    def _states(self, axis: Axes, fill: bool = False) -> None:
        self.boundaries.states.plot(
            ax=axis,
            facecolor=GREY if fill else "none",
            edgecolor=EDGE,
            linewidth=0.3,
        )
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)

    @staticmethod
    def _raster(axis: Axes, path: Path, cmap: str, maximum: float) -> Any:
        raster = RasterMap.read(path)
        step = max(1, max(raster.data.shape) // _PIXELS)
        height, width = raster.data.shape
        west, north = raster.transform.c, raster.transform.f
        east = west + width * raster.transform.a
        south = north + height * raster.transform.e
        return axis.imshow(
            np.ma.masked_invalid(raster.data[::step, ::step]),
            extent=(west, east, south, north),
            cmap=cmap,
            vmin=0,
            vmax=maximum,
            interpolation="nearest",
        )

    @staticmethod
    def _points(axis: Axes, samples: pd.DataFrame, color: str) -> None:
        axis.scatter(
            samples["LONGITUDE"],
            samples["LATITUDE"],
            color=color,
            s=1.5,
            alpha=0.4,
            linewidths=0,
            rasterized=True,
        )

    def _by_year(self, high: pd.DataFrame) -> Path:
        years = sorted(high["year"].unique())
        figure, axes = self.grid(len(years), 6, 14, 2.6)
        for axis, year in zip(axes, years, strict=True):
            rain = self.store.map(f"precipitation_{year}")
            if rain.exists():
                self._raster(axis, rain, "Blues", RAIN_MAX)
            self._states(axis, fill=not rain.exists())
            self._points(axis, high[high["year"] == year], RED)
            axis.set_title(str(year))
        figure.suptitle("Samples above 1.5 mg/L, over that year's precipitation")
        return self.save(figure, "high_fluoride_by_year")

    def _limits(self, samples: pd.DataFrame) -> Path:
        figure, axes = self.subplots(1, 2, figsize=(12, 6.5))
        for axis, column, title in (
            (axes[0], TARGET, "Above 1.5 mg/L (WHO)"),
            (axes[1], SECONDARY_TARGET, "Above 1.0 mg/L (Indian standard)"),
        ):
            self._states(axis, fill=True)
            self._points(axis, samples[samples[column] == 1], RED)
            axis.set_title(title)
        return self.save(figure, "limit_1_5_vs_1")

    def _over_rainfall(self, samples: pd.DataFrame) -> Path:
        figure, axes = self.subplots(1, 2, figsize=(12, 6.5))
        for axis, value, color, title in (
            (axes[0], 1, RED, "Above 1.5 mg/L"),
            (axes[1], 0, YELLOW, "At or below 1.5 mg/L"),
        ):
            image = self._raster(axis, self.rainfall_average, "Blues", RAIN_MAX)
            self._states(axis)
            self._points(axis, samples[samples[TARGET] == value], color)
            axis.set_title(title)
        figure.colorbar(
            image,
            ax=axes,
            orientation="horizontal",
            shrink=0.5,
            label="Mean monthly precipitation (mm)",
        )
        return self.save(figure, "over_rainfall")

    def _over_calcisols(self, high: pd.DataFrame) -> Path:
        figure, axis = self.subplots(figsize=(8, 8))
        image = self._raster(axis, self.calcisols, "Purples", CALCISOLS_MAX)
        self._states(axis)
        self._points(axis, high, RED)
        axis.set_title("Samples above 1.5 mg/L over Calcisols probability")
        figure.colorbar(
            image, ax=axis, orientation="horizontal", shrink=0.6, label="Percent"
        )
        return self.save(figure, "over_calcisols")
