"""A single-band map in longitude and latitude."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.errors import RasterioError, WindowError
from rasterio.windows import Window, from_bounds

from fluoride.exceptions import RasterError

INDIA_BOUNDS = (68.0, 6.0, 98.0, 38.0)  # west, south, east, north
Bounds = tuple[float, float, float, float]


class RasterMap:
    """Map values with NaN where there is no data."""

    def __init__(self, data: np.ndarray, transform: Affine) -> None:
        self.data = np.asarray(data, dtype=np.float32)
        self.transform = transform

    @classmethod
    def read(cls, source: str | Path, bounds: Bounds | None = None) -> "RasterMap":
        """Read a map file, optionally only the part inside ``bounds``.

        Raises:
            RasterError: If the file cannot be read or does not overlap ``bounds``.
        """
        try:
            with rasterio.open(source) as dataset:
                return cls.from_dataset(dataset, bounds)
        except (RasterioError, OSError) as error:
            raise RasterError(f"Cannot read map {source}: {error}") from error

    @classmethod
    def from_dataset(
        cls, dataset: rasterio.DatasetReader, bounds: Bounds | None = None
    ) -> "RasterMap":
        """Read the first band of an already open dataset."""
        if dataset.crs is not None and not dataset.crs.is_geographic:
            raise RasterError(f"Map {dataset.name} is not in longitude and latitude")
        window = Window(0, 0, dataset.width, dataset.height)
        if bounds is not None:
            try:
                wanted = from_bounds(*bounds, transform=dataset.transform)
                window = wanted.round_offsets().round_lengths().intersection(window)
            except WindowError as error:
                raise RasterError(f"Map {dataset.name} misses {bounds}") from error
        values = dataset.read(1, window=window, masked=True)
        data = values.data.astype(np.float32)
        data[np.ma.getmaskarray(values)] = np.nan
        return cls(data, dataset.window_transform(window))

    @staticmethod
    def is_built(path: Path, source: str) -> bool:
        """Whether ``path`` exists and was made from ``source``."""
        note = path.with_suffix(".source")
        return (
            path.exists()
            and note.exists()
            and note.read_text(encoding="utf-8") == source
        )

    def write_from(self, path: Path, source: str) -> None:
        """Save the map and note what it was made from."""
        note = path.with_suffix(".source")
        note.unlink(missing_ok=True)
        self.write(path)
        note.write_text(source, encoding="utf-8")

    def write(self, path: Path) -> None:
        """Save as a compressed GeoTIFF; a failed write leaves no file behind."""
        temporary = path.with_name(path.name + ".part")
        with rasterio.open(
            temporary,
            "w",
            driver="GTiff",
            height=self.data.shape[0],
            width=self.data.shape[1],
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=self.transform,
            nodata=np.nan,
            compress="deflate",
        ) as dataset:
            dataset.write(self.data, 1)
        temporary.replace(path)

    def sample(
        self, lon: np.ndarray, lat: np.ndarray, nearest_cells: int = 0
    ) -> np.ndarray:
        """Return the value under each point.

        Args:
            lon: Longitudes of the points.
            lat: Latitudes of the points.
            nearest_cells: For a point on an empty cell, how many cells away to
                look for the nearest value.

        Returns:
            One value per point, NaN outside the map or where nothing is found.
        """
        lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
        inverse = ~self.transform
        columns = inverse.a * lon + inverse.b * lat + inverse.c
        rows = inverse.d * lon + inverse.e * lat + inverse.f
        height, width = self.data.shape
        inside = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
        values = np.full(lon.shape, np.nan)
        row_index = rows[inside].astype(int)
        column_index = columns[inside].astype(int)
        values[inside] = self.data[row_index, column_index]
        if nearest_cells:
            for index in np.flatnonzero(inside & np.isnan(values)):
                values[index] = self._nearest(
                    rows[index], columns[index], nearest_cells
                )
        return values

    def _nearest(self, row: float, column: float, reach: int) -> float:
        top, left = max(int(row) - reach, 0), max(int(column) - reach, 0)
        block = self.data[top : int(row) + reach + 1, left : int(column) + reach + 1]
        valid_rows, valid_columns = np.nonzero(~np.isnan(block))
        if valid_rows.size == 0:
            return np.nan
        distance = np.hypot(
            top + valid_rows + 0.5 - row, left + valid_columns + 0.5 - column
        )
        best = np.argmin(distance)
        return float(block[valid_rows[best], valid_columns[best]])

    @classmethod
    def mean(cls, maps: Sequence["RasterMap"]) -> "RasterMap":
        """Cell-by-cell average of maps on the same grid."""
        first = maps[0]
        total = np.zeros_like(first.data, dtype=np.float64)
        for item in maps:
            if item.data.shape != first.data.shape or item.transform != first.transform:
                raise RasterError("Maps to average are on different grids")
            total += item.data
        return cls(total / len(maps), first.transform)
