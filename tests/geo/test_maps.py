import io
import zipfile

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from fluoride.artifacts import ArtifactStore
from fluoride.exceptions import DownloadError, RasterError
from fluoride.geo.calcisols import CalcisolsMap
from fluoride.geo.download import Downloader
from fluoride.geo.rainfall import RainfallMaps
from fluoride.geo.raster import INDIA_BOUNDS, RasterMap

TRANSFORM = from_origin(70, 22, 1, 1)


def write_tif(path, data, dtype="float32", nodata=None):
    data = np.asarray(data, dtype=dtype)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=dtype,
        crs="EPSG:4326",
        transform=TRANSFORM,
        nodata=nodata,
    ) as dataset:
        dataset.write(data, 1)
    return path


def test_sample_and_nearest():
    grid = RasterMap(np.array([[1.0, np.nan], [3.0, 4.0]]), TRANSFORM)
    lon = np.array([70.5, 71.6, 90.0, np.nan])
    lat = np.array([21.5, 21.2, 21.5, 21.5])
    plain = grid.sample(lon, lat)
    assert plain[0] == 1.0 and np.isnan(plain[1:]).all()
    filled = grid.sample(lon, lat, nearest_cells=1)
    assert filled[1] == 4.0  # nearest valid centre
    assert np.isnan(filled[2:]).all()  # outside the map


def test_mean_of_months():
    maps = [RasterMap(np.full((2, 2), v), TRANSFORM) for v in (2.0, 4.0)]
    assert RasterMap.mean(maps).data[0, 0] == 3.0


def test_window_is_limited_to_bounds(tmp_path):
    path = write_tif(tmp_path / "w.tif", np.arange(4).reshape(2, 2))
    window = RasterMap.read(path, bounds=(71.0, 20.0, 90.0, 22.0))
    assert window.data.tolist() == [[1.0], [3.0]]
    assert window.transform.c == 71.0


def test_write_round_trip_keeps_missing(tmp_path):
    RasterMap(np.array([[1.0, np.nan]]), TRANSFORM).write(tmp_path / "r.tif")
    again = RasterMap.read(tmp_path / "r.tif")
    assert again.data[0, 0] == 1.0 and np.isnan(again.data[0, 1])


def test_unreadable_map_names_path(tmp_path):
    with pytest.raises(RasterError, match="nope.tif"):
        RasterMap.read(tmp_path / "nope.tif")


@pytest.fixture
def zip_url(tmp_path):
    with zipfile.ZipFile(tmp_path / "prec_2000-2009.zip", "w") as archive:
        for month in range(1, 13):
            tif = write_tif(tmp_path / "m.tif", np.full((2, 2), month))
            archive.write(tif, f"wc2.1_cruts4.09_2.5m_prec_2004-{month:02d}.tif")
    return tmp_path.as_uri() + "/prec_{decade}.zip"


def test_rainfall_year_is_mean_of_12(tmp_path, zip_url):
    store = ArtifactStore(tmp_path / "art")
    rainfall = RainfallMaps(zip_url, None, store, Downloader())
    paths = rainfall.build(range(2004, 2005))
    assert RasterMap.read(paths[2004]).data[0, 0] == pytest.approx(6.5)


def test_rainfall_from_a_local_folder(tmp_path):
    folder = tmp_path / "yearly"
    folder.mkdir()
    write_tif(folder / "2004_precipitation.tif", np.full((2, 2), 9.0))
    rainfall = RainfallMaps("unused", folder, ArtifactStore(tmp_path), Downloader())
    assert RasterMap.read(rainfall.build(range(2004, 2005))[2004]).data[0, 0] == 9.0
    with pytest.raises(RasterError, match="2005"):
        rainfall.build(range(2005, 2006))


class ShortResponse(io.BytesIO):
    headers = {"Content-Length": "100"}


def test_partial_download_is_not_used(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **k: ShortResponse(b"x" * 40)
    )
    target = tmp_path / "a.zip"
    with pytest.raises(DownloadError):
        Downloader().fetch("http://x/a.zip", target)
    assert list(tmp_path.iterdir()) == []


def test_unreachable_url_is_reported(tmp_path):
    with pytest.raises(DownloadError, match="nothing.zip"):
        Downloader().fetch((tmp_path / "nothing.zip").as_uri(), tmp_path / "out.zip")


def test_calcisols_255_is_missing(tmp_path):
    source = write_tif(tmp_path / "c.tif", [[255, 40]], dtype="uint8")
    out = CalcisolsMap(str(source), ArtifactStore(tmp_path / "art")).build()
    data = RasterMap.read(out).data
    assert np.isnan(data[0, 0]) and data[0, 1] == 40


def test_india_bounds():
    assert INDIA_BOUNDS == (68.0, 6.0, 98.0, 38.0)


def test_maps_are_rebuilt_when_the_source_changes(tmp_path):
    store = ArtifactStore(tmp_path / "art")
    values = []
    for name, value in (("first", 1.0), ("second", 2.0)):
        folder = tmp_path / name
        folder.mkdir()
        write_tif(folder / "2004.tif", np.full((2, 2), value))
        rainfall = RainfallMaps("unused", folder, store, Downloader())
        path = rainfall.build(range(2004, 2005))[2004]
        values.append(RasterMap.read(path).data[0, 0])
    assert values == [1.0, 2.0]


def test_calcisols_is_rebuilt_when_the_source_changes(tmp_path):
    store = ArtifactStore(tmp_path / "art")
    for name, value in (("a.tif", 1), ("b.tif", 2)):
        source = write_tif(tmp_path / name, [[value]], dtype="uint8")
        out = CalcisolsMap(str(source), store).build()
        assert RasterMap.read(out).data[0, 0] == value
