"""Download large files without ever leaving a half-written one behind."""

import http.client
import logging
import shutil
import urllib.request
from pathlib import Path

from fluoride.exceptions import DownloadError

logger = logging.getLogger(__name__)


class Downloader:
    """Fetches a URL into a file."""

    def __init__(self, timeout: float = 120) -> None:
        self.timeout = timeout

    def fetch(self, url: str, target: Path) -> Path:
        """Download ``url`` to ``target`` unless it is already there.

        The data goes to ``<target>.part`` and is renamed only when complete.

        Raises:
            DownloadError: If the download fails or is shorter than announced.
        """
        if target.exists():
            return target
        partial = target.with_name(target.name + ".part")
        logger.info("Downloading %s", url)
        try:
            with urllib.request.urlopen(url, timeout=self.timeout) as response:
                expected = response.headers.get("Content-Length")
                with partial.open("wb") as stream:
                    shutil.copyfileobj(response, stream, length=1 << 20)
            size = partial.stat().st_size
            if expected is not None and size != int(expected):
                raise DownloadError(
                    f"Incomplete download of {url}: {size} of {expected} bytes"
                )
            partial.replace(target)
        except (OSError, http.client.HTTPException) as error:
            raise DownloadError(f"Cannot download {url}: {error}") from error
        finally:
            partial.unlink(missing_ok=True)
        return target
