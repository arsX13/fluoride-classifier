import pandas as pd
import pytest

from conftest import DEFAULT_CONFIG
from fluoride.config import ProjectConfig
from fluoride.data.cleaning import MEASUREMENT_COLUMNS, DataCleaner


@pytest.fixture
def cleaning_cfg():
    return ProjectConfig.load(DEFAULT_CONFIG).cleaning


def good_row(**changes):
    row = {
        "SITE_ID": "W1",
        "SITE_TYPE": "DUG WELL",
        "STATE_NAME": "Kerala",
        "year": 2005,
        "LATITUDE": "12°30'00\"",
        "LONGITUDE": 77.0,
    }
    row |= {column: "1" for column in MEASUREMENT_COLUMNS}
    return row | changes


@pytest.fixture
def dirty_frame():
    return pd.DataFrame(
        [
            good_row(),
            good_row(LATITUDE=50.0),
            good_row(PH=15),
            good_row(SITE_TYPE="MONITORING"),
            good_row(FLUORIDE=41),
            good_row(EC="leakage"),
        ]
    )


def test_each_rule_removes_its_row(dirty_frame, cleaning_cfg):
    clean, report = DataCleaner.from_config(cleaning_cfg).clean(dirty_frame)
    assert [n for _, n in report.rows] == [6, 5, 5, 4, 3, 2, 1]
    assert [name for name, _ in report.rows] == [
        "load",
        "coordinates",
        "measurements",
        "ph",
        "site_type",
        "fluoride",
        "missing",
    ]
    assert clean.FLUORIDE.dtype == float
    assert clean.LATITUDE.tolist() == [12.5]
    assert list(report.to_frame().columns) == ["step", "rows"]


def test_not_detected_fluoride_is_kept(cleaning_cfg):
    frame = pd.DataFrame([good_row(FLUORIDE="ND")])
    clean, _ = DataCleaner.from_config(cleaning_cfg).clean(frame)
    assert clean.FLUORIDE.tolist() == [0.0]


def test_mixed_type_text_columns_can_be_saved(cleaning_cfg, tmp_path):
    frame = pd.DataFrame([good_row(SITE_ID="W1"), good_row(SITE_ID=7)])
    clean, _ = DataCleaner.from_config(cleaning_cfg).clean(frame)
    clean.to_parquet(tmp_path / "clean.parquet")
