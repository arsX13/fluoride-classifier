"""The interface every classifier shares."""

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import joblib
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fluoride.exceptions import MissingArtifactError

logger = logging.getLogger(__name__)


class FluorideClassifier(ABC):
    """Predicts whether a sample is above the fluoride limit."""

    name: str
    feature_names: tuple[str, ...] = ()
    fingerprint: str = ""  # identifies what the model was built from

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Sequence[str]) -> Self:
        """Train on rows whose columns are ``feature_names``."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of being above the limit, one value per row."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        """1 where the probability is above 0.5, otherwise 0."""
        return (self.predict_proba(X) > 0.5).astype(int)

    def save(self, path: Path) -> None:
        """Write the model; an interrupted save leaves the old file in place."""
        temporary = path.with_name(path.name + ".part")
        joblib.dump(self, temporary)
        temporary.replace(path)

    @staticmethod
    def load(path: Path, expected_features: Sequence[str]) -> "FluorideClassifier":
        """Read a saved model and check it was trained on the same features.

        Raises:
            MissingArtifactError: If the file is absent, unreadable or outdated.
        """
        if not path.is_file():
            raise MissingArtifactError(f"{path} is missing; run 'fluoride train' first")
        try:
            model = joblib.load(path)
        except Exception as error:  # unpickling can fail with any exception type
            raise MissingArtifactError(
                f"Cannot read {path}; run 'fluoride train' again: {error}"
            ) from error
        if model.feature_names != tuple(expected_features):
            raise MissingArtifactError(
                f"{path} was trained on other features "
                f"({', '.join(model.feature_names)}); run 'fluoride train' again"
            )
        return model


class PipelineClassifier(FluorideClassifier):
    """A classifier made of scaling, PCA and one estimator."""

    def __init__(
        self, params: Mapping[str, Any], pca_components: int, seed: int
    ) -> None:
        self.params = dict(params)
        self.pca_components = pca_components
        self.seed = seed
        self.pipeline = Pipeline(
            [
                ("scale", StandardScaler()),
                ("pca", PCA(n_components=pca_components)),
                ("model", self.build_estimator()),
            ]
        )

    @abstractmethod
    def build_estimator(self) -> BaseEstimator:
        """Create the untrained estimator from ``params``."""

    def param_path(self, param: str) -> str:
        """Name of a parameter inside the pipeline."""
        return f"model__{param}"

    def with_params(self, params: Mapping[str, Any]) -> Self:
        """An untrained copy with some parameters changed."""
        return type(self)({**self.params, **params}, self.pca_components, self.seed)

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Sequence[str]) -> Self:
        """Fit scaling, PCA and the estimator on the training rows."""
        logger.info("Fitting %s on %d rows", self.name, len(y))
        self.pipeline.fit(X, y)
        self.feature_names = tuple(feature_names)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of being above the limit, one value per row."""
        return self.pipeline.predict_proba(X)[:, 1]
