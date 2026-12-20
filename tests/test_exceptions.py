import pytest

from fluoride.exceptions import (
    ConfigError,
    DataFormatError,
    DownloadError,
    FluorideError,
    MissingArtifactError,
    RasterError,
)


@pytest.mark.parametrize(
    "cls",
    [ConfigError, DataFormatError, MissingArtifactError, RasterError, DownloadError],
)
def test_errors_share_a_base(cls):
    assert issubclass(cls, FluorideError)
