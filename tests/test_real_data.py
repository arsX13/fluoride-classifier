"""Acceptance counts measured on the project's real workbooks."""

import pytest

from conftest import DEFAULT_CONFIG
from fluoride.config import ProjectConfig
from fluoride.data.cleaning import DataCleaner
from fluoride.data.loader import GroundwaterLoader


@pytest.mark.slow
def test_real_row_counts():
    cfg = ProjectConfig.load(DEFAULT_CONFIG)
    frame = GroundwaterLoader(
        cfg.paths.raw_files,
        cfg.cleaning.rename_columns,
        cfg.cleaning.drop_columns,
    ).load()
    clean, report = DataCleaner.from_config(cfg.cleaning).clean(frame)
    counts = dict(report.rows)
    assert counts["load"] == 151262
    assert counts["coordinates"] == 150972
    assert counts["ph"] == 139255
    assert counts["site_type"] == 137016
    assert counts["fluoride"] == 135802
    assert counts["missing"] == 113884
    assert (clean.year > 2000).sum() == 108378
    assert (clean.FLUORIDE == 0).sum() == 10976
