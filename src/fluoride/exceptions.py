"""Errors raised by the package. The command line shows them as one-line messages."""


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
