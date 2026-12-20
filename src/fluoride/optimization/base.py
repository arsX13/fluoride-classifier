"""The common interface of the three ways of choosing parameters."""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from fluoride.config import ModelConfig
from fluoride.models.base import PipelineClassifier
from fluoride.optimization.objective import CompositeScore
from fluoride.optimization.search_space import SearchSpace

logger = logging.getLogger(__name__)

SCORING = {"recall": "recall", "accuracy": "accuracy", "auc": "roc_auc"}


@dataclass(frozen=True)
class OptimizationResult:
    """The chosen parameters and every trial that was scored."""

    best_params: dict[str, Any]
    trials: pd.DataFrame


class Optimizer(ABC):
    """Chooses the parameters of one model using only training rows."""

    @abstractmethod
    def optimize(
        self,
        model: PipelineClassifier,
        space: SearchSpace,
        X: np.ndarray,
        y: np.ndarray,
        trials_path: Path,
    ) -> OptimizationResult:
        """Return the best parameters and write the trials to ``trials_path``."""


class FixedParameters(Optimizer):
    """No search: keep the parameters from the configuration."""

    def optimize(
        self,
        model: PipelineClassifier,
        space: SearchSpace,
        X: np.ndarray,
        y: np.ndarray,
        trials_path: Path,
    ) -> OptimizationResult:
        """Return the configured parameters and no trials."""
        return OptimizationResult(dict(model.params), pd.DataFrame())


class SearchOptimizer(Optimizer, ABC):
    """Shared settings of the two searching methods."""

    def __init__(
        self,
        score: CompositeScore,
        n_trials: int,
        folds: int,
        jobs: int,
        seed: int,
    ) -> None:
        self.score = score
        self.n_trials = n_trials
        self.folds = folds
        self.jobs = jobs
        self.seed = seed

    def _folds(self) -> StratifiedKFold:
        return StratifiedKFold(self.folds, shuffle=True, random_state=self.seed)

    @staticmethod
    def _pipeline(model: PipelineClassifier) -> Pipeline:
        """An untrained copy; the network records no history while searching."""
        if "history_fraction" in model.params:
            model = model.with_params({"history_fraction": 0.0})
        return clone(model.pipeline)


def save_trials(trials: pd.DataFrame, path: Path) -> None:
    """Write the trials file; a file locked by Excel must not stop a search."""
    try:
        trials.to_csv(path, index=False)
    except PermissionError:
        logger.warning("Cannot write %s; close it to get the trials saved", path)


def create_optimizer(
    method: str, score: CompositeScore, model_cfg: ModelConfig, seed: int
) -> Optimizer:
    """Build the optimizer named in the configuration."""
    from fluoride.optimization.optuna_search import OptunaOptimizer
    from fluoride.optimization.random_search import RandomSearchOptimizer

    if method == "none":
        return FixedParameters()
    cls = {"random": RandomSearchOptimizer, "optuna": OptunaOptimizer}[method]
    return cls(score, model_cfg.trials, model_cfg.cv_folds, model_cfg.search_jobs, seed)
