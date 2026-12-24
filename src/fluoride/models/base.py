"""The interface every classifier shares."""

import logging
import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import joblib
import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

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
    """A classifier made of scaling, PCA and any scikit-learn estimator.

    ``standard`` scaling centres each input. ``quantile`` scaling also gives it a
    bell shape, which evens out skewed measurements.
    """

    scaling: str = "standard"  # also for models saved before this was a setting

    def __init__(
        self,
        name: str,
        estimator: BaseEstimator,
        pca_components: int,
        seed: int,
        scaling: str = "standard",
    ) -> None:
        self.name = name
        self.pca_components = pca_components
        self.seed = seed
        self.scaling = scaling
        scaler = (
            QuantileTransformer(output_distribution="normal", random_state=seed)
            if scaling == "quantile"
            else StandardScaler()
        )
        self.pipeline = Pipeline(
            [
                ("scale", scaler),
                ("pca", PCA(n_components=pca_components)),
                ("model", estimator),
            ]
        )

    @property
    def params(self) -> dict[str, Any]:
        """The estimator's settings; those of nested objects as ``outer__inner``."""
        return {
            name: value
            for name, value in self.pipeline["model"].get_params(deep=True).items()
            if not isinstance(value, BaseEstimator)
        }

    @property
    def history(self) -> dict[str, list[float]] | None:
        """Loss and accuracy of every epoch, if the estimator records them."""
        return getattr(self.pipeline["model"], "history_", None)

    @staticmethod
    def param_path(param: str) -> str:
        """Name of an estimator parameter inside the pipeline."""
        return f"model__{param}"

    def with_params(self, params: Mapping[str, Any]) -> "PipelineClassifier":
        """An untrained copy with some parameters changed."""
        estimator = clone(self.pipeline["model"]).set_params(**params)
        return PipelineClassifier(
            self.name, estimator, self.pca_components, self.seed, self.scaling
        )

    def without_history(self) -> "PipelineClassifier":
        """An untrained copy that keeps no training rows back for a history."""
        keeps_rows = "history_fraction" in self.params
        return self.with_params({"history_fraction": 0.0} if keeps_rows else {})

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Sequence[str]) -> Self:
        """Fit scaling, PCA and the estimator on the training rows."""
        logger.info("Fitting %s on %d rows", self.name, len(y))
        with warnings.catch_warnings():
            # AdaBoost as used in the report
            warnings.filterwarnings("ignore", "The SAMME.R algorithm", FutureWarning)
            self.pipeline.fit(X, y)
        self.feature_names = tuple(feature_names)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of being above the limit, one value per row."""
        return self.pipeline.predict_proba(X)[:, 1]
