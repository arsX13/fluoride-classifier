"""Search with Optuna's TPE sampler."""

import logging
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_validate

from fluoride.models.base import PipelineClassifier
from fluoride.optimization.base import (
    SCORING,
    OptimizationResult,
    SearchOptimizer,
    save_trials,
)
from fluoride.optimization.search_space import SearchSpace

logger = logging.getLogger(__name__)


class OptunaOptimizer(SearchOptimizer):
    """Learns from earlier trials which parameters to try next."""

    def optimize(
        self,
        model: PipelineClassifier,
        space: SearchSpace,
        X: np.ndarray,
        y: np.ndarray,
        trials_path: Path,
    ) -> OptimizationResult:
        """Run the study; the trials file is rewritten after every trial."""
        pipeline = self._pipeline(model)
        folds = self._folds()
        rows: list[dict] = []
        candidates: list[dict] = []

        def objective(trial: optuna.Trial) -> float:
            params = space.suggest(trial)
            estimator = clone(pipeline).set_params(
                **{model.param_path(name): value for name, value in params.items()}
            )
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", "The SAMME.R algorithm", FutureWarning
                )
                results = cross_validate(
                    estimator,
                    X,
                    y,
                    cv=folds,
                    scoring=SCORING,
                    n_jobs=self.jobs,
                    error_score="raise",
                )
            scores = {key: float(results[f"test_{key}"].mean()) for key in SCORING}
            score = self.score(**scores)
            candidates.append(params)
            rows.append(params | scores | {"score": score})
            save_trials(pd.DataFrame(rows), trials_path)
            logger.info(
                "%s trial %d/%d: score %.4f %s",
                model.name,
                len(rows),
                self.n_trials,
                score,
                params,
            )
            return score

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.seed),
        )
        study.optimize(objective, n_trials=self.n_trials)
        trials = pd.DataFrame(rows)
        best = candidates[int(trials["score"].idxmax())]
        return OptimizationResult({**model.params, **best}, trials)
