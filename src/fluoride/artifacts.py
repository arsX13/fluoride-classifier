"""Where every generated file lives."""

from pathlib import Path

from fluoride.exceptions import MissingArtifactError


class ArtifactStore:
    """Builds the paths under the artifacts folder."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _path(self, *parts: str) -> Path:
        path = self.root.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def clean_data(self) -> Path:
        """Cleaned measurements."""
        return self._path("data", "clean.parquet")

    @property
    def cleaning_report(self) -> Path:
        """Rows left after each cleaning step."""
        return self._path("data", "cleaning_report.csv")

    @property
    def feature_report(self) -> Path:
        """Rows dropped while adding map values."""
        return self._path("data", "feature_report.csv")

    @property
    def features(self) -> Path:
        """Model-ready table."""
        return self._path("data", "features.parquet")

    @property
    def downloads(self) -> Path:
        """Folder for downloaded archives."""
        path = self.root / "downloads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def comparison(self) -> Path:
        """Old against new scores."""
        return self._path("results", "comparison.csv")

    @property
    def mlflow_runs(self) -> Path:
        """Which MLflow run each model was trained in."""
        return self._path("results", "mlflow_runs.json")

    def map(self, name: str) -> Path:
        """A GeoTIFF map."""
        return self._path("maps", f"{name}.tif")

    def model(self, name: str) -> Path:
        """A saved model."""
        return self._path("models", name, "model.joblib")

    def trials(self, name: str) -> Path:
        """Every search trial of one model."""
        return self._path("results", f"{name}_trials.csv")

    def result(self, name: str) -> Path:
        """Test scores of one model."""
        return self._path("results", f"{name}.json")

    def figure(self, group: str, name: str) -> Path:
        """A figure inside its group folder."""
        return self._path("figures", group, f"{name}.png")

    def require(self, path: Path, command: str) -> Path:
        """Return ``path`` if it exists.

        Raises:
            MissingArtifactError: Naming the command that creates the file.
        """
        if not path.exists():
            raise MissingArtifactError(
                f"{path} is missing; run 'fluoride {command}' first"
            )
        return path
