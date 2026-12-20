"""Yearly precipitation maps of India."""

import logging
import zipfile
from pathlib import Path

from rasterio.io import MemoryFile

from fluoride.artifacts import ArtifactStore
from fluoride.exceptions import RasterError
from fluoride.geo.download import Downloader
from fluoride.geo.raster import INDIA_BOUNDS, RasterMap

logger = logging.getLogger(__name__)


class RainfallMaps:
    """Builds one mean-monthly-precipitation map per year.

    The source is either WorldClim's zip of monthly maps per decade, or a local
    folder of maps whose names start with the year.
    """

    def __init__(
        self,
        url_template: str,
        rainfall_dir: Path | None,
        store: ArtifactStore,
        downloader: Downloader,
    ) -> None:
        self.url_template = url_template
        self.rainfall_dir = rainfall_dir
        self.store = store
        self.downloader = downloader

    def build(self, years: range) -> dict[int, Path]:
        """Return the map of every year, creating the ones that do not exist."""
        source = str(self.rainfall_dir or self.url_template)
        paths = {}
        for year in years:
            target = self.store.map(f"precipitation_{year}")
            if RasterMap.is_built(target, source):
                logger.info("Keeping the existing map for %d", year)
            else:
                logger.info("Building precipitation map for %d", year)
                RasterMap.mean(self._sources(year)).write_from(target, source)
            paths[year] = target
        return paths

    def _sources(self, year: int) -> list[RasterMap]:
        if self.rainfall_dir is None:
            return self._monthly(year)
        files = sorted(self.rainfall_dir.glob(f"{year}*.tif"))
        if not files:
            raise RasterError(f"No map for {year} in {self.rainfall_dir}")
        return [RasterMap.read(file, INDIA_BOUNDS) for file in files]

    def _monthly(self, year: int) -> list[RasterMap]:
        start = year // 10 * 10
        url = self.url_template.format(decade=f"{start}-{start + 9}")
        archive_path = self.downloader.fetch(
            url, self.store.downloads / url.rsplit("/", 1)[-1]
        )
        try:
            with zipfile.ZipFile(archive_path) as archive:
                return [
                    self._member(archive, f"_{year}-{month:02d}.tif")
                    for month in range(1, 13)
                ]
        except zipfile.BadZipFile as error:
            raise RasterError(
                f"{archive_path} is damaged; delete it and run again"
            ) from error

    @staticmethod
    def _member(archive: zipfile.ZipFile, suffix: str) -> RasterMap:
        names = [name for name in archive.namelist() if name.endswith(suffix)]
        if not names:
            raise RasterError(f"{archive.filename} has no file ending {suffix}")
        with MemoryFile(archive.read(names[0])) as memory, memory.open() as dataset:
            return RasterMap.from_dataset(dataset, INDIA_BOUNDS)
