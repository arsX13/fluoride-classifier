"""AdaBoost over depth-limited decision trees."""

import warnings
from collections.abc import Sequence
from typing import Self

import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

from fluoride.models.base import PipelineClassifier


class AdaBoostModel(PipelineClassifier):
    """Boosted trees with balanced class weights."""

    name = "adaboost"

    def build_estimator(self) -> AdaBoostClassifier:
        """Create the untrained ensemble of trees."""
        params = dict(self.params)
        tree = DecisionTreeClassifier(
            max_depth=params.pop("max_depth"), class_weight="balanced"
        )
        return AdaBoostClassifier(estimator=tree, **params, random_state=self.seed)

    def param_path(self, param: str) -> str:
        """``max_depth`` belongs to the tree inside AdaBoost."""
        if param == "max_depth":
            return "model__estimator__max_depth"
        return super().param_path(param)

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: Sequence[str]) -> Self:
        """Fit without repeating the notice that ``SAMME.R`` is deprecated."""
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The SAMME.R algorithm", FutureWarning)
            return super().fit(X, y, feature_names)
