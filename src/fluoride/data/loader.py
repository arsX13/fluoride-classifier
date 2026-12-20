"""Read the raw CGWB workbooks into one table."""

import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from fluoride.exceptions import DataFormatError

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = (
    "SITE_ID",
    "SITE_TYPE",
    "STATE_NAME",
    "year",
    "LATITUDE",
    "LONGITUDE",
    "PH",
    "EC",
    "TH",
    "TOT_ALKALINITY",
    "CA",
    "MG",
    "NA",
    "K",
    "FE",
    "CARBONATE",
    "BICARBONATE",
    "CHLORIDE",
    "SULPHATE",
    "NITRATE",
    "FLUORIDE",
    "SAR",
    "RSC",
)


class GroundwaterLoader:
    """Loads several workbooks and gives them the same column names."""

    def __init__(
        self,
        files: Sequence[Path],
        renames: dict[str, str],
        drop: Sequence[str],
    ) -> None:
        self.files = [Path(file) for file in files]
        self.renames = renames
        self.drop = list(drop)

    def load(self) -> pd.DataFrame:
        """Return all rows of all files.

        Raises:
            DataFormatError: If a file cannot be read or lacks a required column.
        """
        frames = [self._read(path) for path in self.files]
        return pd.concat(frames, ignore_index=True)

    def _read(self, path: Path) -> pd.DataFrame:
        if not path.is_file():
            raise DataFormatError(f"Data file not found: {path}")
        logger.info("Reading %s", path.name)
        try:
            frame = pd.read_excel(path, engine="calamine")
        except PermissionError as error:
            raise DataFormatError(
                f"Cannot open {path}; close it in Excel and try again"
            ) from error
        except Exception as error:  # the Excel engine has no common base error
            raise DataFormatError(f"Cannot read {path}: {error}") from error
        frame = frame.rename(columns=self.renames)
        missing = [column for column in REQUIRED_COLUMNS if column not in frame]
        if missing:
            raise DataFormatError(f"{path} lacks column(s): {', '.join(missing)}")
        return frame.drop(columns=self.drop, errors="ignore")
