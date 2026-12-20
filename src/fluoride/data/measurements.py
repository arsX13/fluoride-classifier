"""Turn one raw measurement cell into a number."""

import math
from collections.abc import Sequence


class MeasurementParser:
    """Reads numbers, "not detected" words (as 0) and everything else as missing."""

    def __init__(self, zero_tokens: Sequence[str]) -> None:
        self.zero_tokens = frozenset(token.strip().lower() for token in zero_tokens)

    def parse(self, value: object) -> float:
        """Return the value as a float, or NaN if it is not a measurement."""
        if isinstance(value, int | float):
            number = float(value)
        elif isinstance(value, str):
            text = value.strip().lower()
            if text in self.zero_tokens:
                return 0.0
            try:
                number = float(text)
            except ValueError:
                return math.nan
        else:
            return math.nan
        return number if math.isfinite(number) else math.nan
