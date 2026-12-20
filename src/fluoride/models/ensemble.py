"""Combine the base models into one classifier."""

import warnings
from abc import ABC
from collections.abc import Mapping, Sequence
from typing import Self

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from fluoride.config import EnsembleConfig
from fluoride.exceptions import ConfigError
from fluoride.models.base import FluorideClassifier, PipelineClassifier


class EnsembleModel(FluorideClassifier, ABC):
    """A classifier built from other classifiers."""

    name = "ensemble"

    def __init__(self, members: Sequence[PipelineClassifier], seed: int) -> None:
        if len(members) < 2:
            raise ConfigError("An ensemble needs at least two models")
        self.members = list(members)
        self.seed = seed


class SoftVotingEnsemble(EnsembleModel):
    """Weighted mean of the members' probabilities; members arrive trained."""

    def __init__(
        self,
        members: Sequence[PipelineClassifier],
        weights: Mapping[str, float],
        seed: int,
    ) -> None:
        super().__init__(members, seed)
        self.weights = [float(weights[member.name]) for member in self.members]

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Sequence[str]) -> Self:
        """Nothing to train; only remember the features."""
        self.feature_names = tuple(feature_names)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Weighted mean probability."""
        probabilities = [member.predict_proba(X) for member in self.members]
        return np.average(probabilities, axis=0, weights=self.weights)


class StackingEnsemble(EnsembleModel):
    """Logistic regression over out-of-fold probabilities of the members."""

    def __init__(
        self, members: Sequence[PipelineClassifier], folds: int, seed: int
    ) -> None:
        super().__init__(members, seed)
        self.folds = folds

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Sequence[str]) -> Self:
        """Train copies of the members fold by fold, then the combiner."""
        estimators = []
        for member in self.members:
            pipeline = clone(member.pipeline)
            if "history_fraction" in member.params:
                pipeline.set_params(model__history_fraction=0.0)
            estimators.append((member.name, pipeline))
        self.stack = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(),
            cv=StratifiedKFold(self.folds, shuffle=True, random_state=self.seed),
            stack_method="predict_proba",
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The SAMME.R algorithm", FutureWarning)
            self.stack.fit(X, y)
        self.feature_names = tuple(feature_names)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """The combiner's probability."""
        return self.stack.predict_proba(X)[:, 1]


def create_ensemble(
    cfg: EnsembleConfig, members: Sequence[PipelineClassifier], seed: int
) -> EnsembleModel:
    """Build the ensemble chosen in the configuration."""
    if cfg.method == "stacking":
        return StackingEnsemble(members, cfg.stacking_folds, seed)
    return SoftVotingEnsemble(members, cfg.weights, seed)
