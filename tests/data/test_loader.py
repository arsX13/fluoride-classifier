import pandas as pd
import pytest

from fluoride.data.loader import REQUIRED_COLUMNS, GroundwaterLoader
from fluoride.exceptions import DataFormatError

RENAMES = {"LATITUD": "LATITUDE", "LOGITUD": "LONGITUDE"}


def row():
    return {column: 1 for column in REQUIRED_COLUMNS} | {"SiO2": 1}


def write(path, frame):
    frame.to_excel(path, index=False)
    return path


def loader(files):
    return GroundwaterLoader(files, RENAMES, ["SiO2"])


@pytest.fixture
def two_files(tmp_path):
    first = pd.DataFrame([row()])
    second = first.rename(columns={"LATITUDE": "LATITUD", "LONGITUDE": "LOGITUD"})
    return [write(tmp_path / "a.xlsx", first), write(tmp_path / "b.xlsx", second)]


def test_load_unifies_columns(two_files):
    frame = loader(two_files).load()
    assert len(frame) == 2
    assert frame.LATITUDE.notna().all()
    assert "SiO2" not in frame


def test_missing_file_names_path(tmp_path):
    with pytest.raises(DataFormatError, match="nope.xlsx"):
        loader([tmp_path / "nope.xlsx"]).load()


def test_locked_file_names_path(two_files, monkeypatch):
    def locked(*args, **kwargs):
        raise PermissionError("locked")

    monkeypatch.setattr(pd, "read_excel", locked)
    with pytest.raises(DataFormatError, match="close it"):
        loader(two_files).load()


def test_broken_file_names_path(tmp_path):
    path = tmp_path / "broken.xlsx"
    path.write_text("not a workbook")
    with pytest.raises(DataFormatError, match="broken.xlsx"):
        loader([path]).load()


def test_missing_column_is_listed(tmp_path):
    frame = pd.DataFrame([row()]).drop(columns=["PH", "EC"])
    with pytest.raises(DataFormatError, match="PH, EC"):
        loader([write(tmp_path / "c.xlsx", frame)]).load()
