"""Turn one raw latitude or longitude cell into decimal degrees."""

import math
import re

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
# Excel stores some "DD:MM:SS" cells as fractions of a day, which reads 24x too large.
_TIME_FACTOR = 24


class CoordinateParser:
    """Parses decimals and degree-minute-second text within a valid range."""

    def __init__(self, low: float, high: float, fix_time_format: bool = False) -> None:
        self.low = low
        self.high = high
        self.fix_time_format = fix_time_format

    def parse(self, value: object) -> float:
        """Return degrees rounded to 4 decimals, or NaN if the cell is invalid."""
        if isinstance(value, int | float):
            degrees = float(value)
        elif isinstance(value, str):
            degrees = self._from_text(value)
        else:
            return math.nan
        if self.fix_time_format and (
            self.low * _TIME_FACTOR <= degrees <= self.high * _TIME_FACTOR
        ):
            degrees /= _TIME_FACTOR
        if not self.low <= degrees <= self.high:
            return math.nan
        return round(degrees, 4)

    @staticmethod
    def _from_text(text: str) -> float:
        parts = [float(part) for part in _NUMBER.findall(text)]
        if text.strip().startswith("-") or not 1 <= len(parts) <= 3:
            return math.nan
        if any(part > 60 for part in parts[1:]):
            return math.nan
        return sum(part / 60**position for position, part in enumerate(parts))
