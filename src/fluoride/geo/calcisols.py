"""The SoilGrids map of Calcisols probability over India."""

import logging
from pathlib import Path

import numpy as np
import rasterio

from fluoride.artifacts import ArtifactStore
from fluoride.geo.raster import INDIA_BOUNDS, RasterMap

logger = logging.getLogger(__name__)

_NO_DATA = 255


class CalcisolsMap:
    """Cuts the India window out of the global soil map."""

    def __init__(self, url: str, store: ArtifactStore) -> None:
        self.url = url
        self.store = store

    def build(self) -> Path:
        """Return the map; it is read again only if the source changes."""
        target = self.store.map("calcisols")
        if RasterMap.is_built(target, self.url):
            logger.info("Keeping the existing Calcisols map")
            return target
        remote = self.url.startswith("http")
        source = f"/vsicurl/{self.url}" if remote else self.url
        logger.info("Reading the Calcisols map (this takes a while)")
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            window = RasterMap.read(source, INDIA_BOUNDS)
        window.data[window.data == _NO_DATA] = np.nan
        window.write_from(target, self.url)
        return target
