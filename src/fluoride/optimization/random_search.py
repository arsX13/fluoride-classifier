"""Random search with cross-validation."""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV

from fluoride.models.base import PipelineClassifier
from fluoride.optimization.base import (
    SCORING,
    OptimizationResult,
    SearchOptimizer,
    save_trials,
)
from fluoride.optimization.search_space import SearchSpace

logger = logging.getLogger(__name__)


class RandomSearchOptimizer(SearchOptimizer):
    """Scores random parameter sets and keeps the best combined score."""

    def optimize(
        self,
        model: PipelineClassifier,
        space: SearchSpace,
        X: np.ndarray,
        y: np.ndarray,
        trials_path: Path,
    ) -> OptimizationResult:
        """Run the search; the trials are written when it finishes."""
        logger.info(
            "Random search for %s: %d trials; they are saved only at the end "
            "(optuna saves after every trial)",
            model.name,
            self.n_trials,
        )
        distributions = {
            model.param_path(name): values
            for name, values in space.distributions().items()
        }
        search = RandomizedSearchCV(
            self._pipeline(model),
            distributions,
            n_iter=self.n_trials,
            scoring=SCORING,
            refit=False,
            cv=self._folds(),
            random_state=self.seed,
            n_jobs=self.jobs,
            error_score="raise",
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The SAMME.R algorithm", FutureWarning)
            search.fit(X, y)
        results = search.cv_results_
        candidates, rows = [], []
        for index, sampled in enumerate(results["params"]):
            params = {name: sampled[model.param_path(name)] for name in space.names}
            scores = {key: float(results[f"mean_test_{key}"][index]) for key in SCORING}
            candidates.append(params)
            rows.append(params | scores | {"score": self.score(**scores)})
        trials = pd.DataFrame(rows)
        save_trials(trials, trials_path)
        best = candidates[int(trials["score"].idxmax())]
        return OptimizationResult({**model.params, **best}, trials)
