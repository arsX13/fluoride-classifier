import math

import pytest

from fluoride.data.coordinates import CoordinateParser
from fluoride.data.measurements import MeasurementParser

LAT = CoordinateParser(6, 38, fix_time_format=True)
LON = CoordinateParser(68, 98)
MEAS = MeasurementParser(
    ["nd", "bdl", "nil", "trace", "traces", "tr", "<0.05", "<0.02"]
)


@pytest.mark.parametrize(
    "parser, raw, expected",
    [
        (LAT, 13.230833333, 13.2308),
        (LAT, "12°30'14\" N", 12.5039),
        (LAT, "26˚ 30' 36''", 26.51),
        (LAT, "22:41:30.0::", 22.6917),
        (LAT, "22:41’60.0", 22.7),
        (LAT, " 23.5°", 23.5),
        (LAT, 227.80008, 9.4917),  # Excel time value, 24x too large
        (LON, "73:35’60.0", 73.6),
    ],
)
def test_coordinate(parser, raw, expected):
    assert parser.parse(raw) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize(
    "parser, raw",
    [
        (LON, 7414),
        (LON, "7315:10.8::"),
        (LON, "91°52'72\""),
        (LON, None),
        (LON, float("nan")),
        (LAT, 45.0),
        (LAT, "n/a"),
        (LAT, "-12.5"),
        (LON, 227.8),
    ],
)
def test_bad_coordinate(parser, raw):
    assert math.isnan(parser.parse(raw))


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("ND", 0.0),
        ("ND ", 0.0),
        ("BDl", 0.0),
        ("Nil", 0.0),
        ("traces", 0.0),
        ("<0.05", 0.0),
        ("0.1", 0.1),
        (" 12 ", 12.0),
        (7, 7.0),
    ],
)
def test_measurement(raw, expected):
    assert MEAS.parse(raw) == expected


@pytest.mark.parametrize(
    "raw", [" ", "-", "<0.2", ">0.20", "leakage", "45..3", "inf", None]
)
def test_missing_measurement(raw):
    assert math.isnan(MEAS.parse(raw))
