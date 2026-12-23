"""Errors raised by the package. The command line shows them as one-line messages."""


def one_line(error: Exception) -> str:
    """The message of a library's error without line breaks and Hydra's hints."""
    text = " ".join(str(error).split())
    return text.replace(
        ", set env var HYDRA_FULL_ERROR=1 to see chained exception.", ""
    )


class FluorideError(Exception):
    """Base class for every expected error."""


class ConfigError(FluorideError):
    """The configuration file is invalid."""


class DataFormatError(FluorideError):
    """An input data file is missing, locked or has the wrong layout."""


class MissingArtifactError(FluorideError):
    """A file that an earlier stage should have produced is not there or is stale."""


class RasterError(FluorideError):
    """A map could not be read or built."""


class DownloadError(FluorideError):
    """A download failed or was incomplete."""
