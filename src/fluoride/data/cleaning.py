"""Ordered cleaning rules, each counted in a report."""

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from fluoride.config import CleaningConfig
from fluoride.data.coordinates import CoordinateParser
from fluoride.data.measurements import MeasurementParser

logger = logging.getLogger(__name__)

MEASUREMENT_COLUMNS = (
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


class CleaningStep(ABC):
    """One rule of the cleaning process."""

    name: str

    @abstractmethod
    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return the table after this rule; the input is not changed."""


class ParseCoordinates(CleaningStep):
    """Converts coordinates to degrees and drops rows outside India."""

    name = "coordinates"

    def __init__(self, latitude: CoordinateParser, longitude: CoordinateParser) -> None:
        self.parsers = {"LATITUDE": latitude, "LONGITUDE": longitude}

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        parsed = frame.assign(
            **{
                column: frame[column].map(parser.parse).astype(float)
                for column, parser in self.parsers.items()
            }
        )
        return parsed.dropna(subset=list(self.parsers))


class ParseMeasurements(CleaningStep):
    """Converts measurement cells to numbers; removes no rows."""

    name = "measurements"

    def __init__(self, parser: MeasurementParser, columns: Sequence[str]) -> None:
        self.parser = parser
        self.columns = list(columns)

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(
            **{
                column: frame[column].map(self.parser.parse).astype(float)
                for column in self.columns
            }
        )


class FilterPh(CleaningStep):
    """Keeps a physically possible pH."""

    name = "ph"

    def __init__(self, maximum: float) -> None:
        self.maximum = maximum

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame[(frame["PH"] > 0) & (frame["PH"] <= self.maximum)]


class FilterSiteType(CleaningStep):
    """Removes site types that are not wells."""

    name = "site_type"

    def __init__(self, excluded: Sequence[str]) -> None:
        self.excluded = list(excluded)

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame[~frame["SITE_TYPE"].isin(self.excluded)]


class FilterFluoride(CleaningStep):
    """Keeps plausible fluoride values; missing ones are removed here."""

    name = "fluoride"

    def __init__(self, low: float, high: float) -> None:
        self.low = low
        self.high = high

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame[frame["FLUORIDE"].between(self.low, self.high)]


class DropMissing(CleaningStep):
    """Removes rows with any empty column."""

    name = "missing"

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame.dropna()


@dataclass(frozen=True)
class CleaningReport:
    """Rows left after loading and after each rule."""

    rows: list[tuple[str, int]]

    def to_frame(self) -> pd.DataFrame:
        """The report as a two-column table."""
        return pd.DataFrame(self.rows, columns=["step", "rows"])


class DataCleaner:
    """Runs cleaning steps in order."""

    def __init__(self, steps: Sequence[CleaningStep]) -> None:
        self.steps = list(steps)

    @classmethod
    def from_config(cls, cfg: CleaningConfig) -> "DataCleaner":
        """Build the standard sequence of rules."""
        return cls(
            [
                ParseCoordinates(
                    CoordinateParser(*cfg.latitude_range, fix_time_format=True),
                    CoordinateParser(*cfg.longitude_range),
                ),
                ParseMeasurements(
                    MeasurementParser(cfg.zero_tokens), MEASUREMENT_COLUMNS
                ),
                FilterPh(cfg.ph_max),
                FilterSiteType(cfg.excluded_site_types),
                FilterFluoride(*cfg.fluoride_range),
                DropMissing(),
            ]
        )

    def clean(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
        """Apply every step and count the rows each one leaves."""
        rows = [("load", len(frame))]
        for step in self.steps:
            frame = step.apply(frame)
            rows.append((step.name, len(frame)))
            logger.info("After %s: %d rows", step.name, len(frame))
        # Excel columns mix numbers and text, which cannot be saved as they are.
        text = frame.select_dtypes(include="object").columns
        frame = frame.astype({column: "string" for column in text})
        return frame.reset_index(drop=True), CleaningReport(rows)
