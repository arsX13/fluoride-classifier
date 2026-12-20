"""Figures of one trained model."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, learning_curve

from fluoride.artifacts import ArtifactStore
from fluoride.data.splitting import DataSplit
from fluoride.models.base import PipelineClassifier
from fluoride.optimization.objective import CompositeScore
from fluoride.plots.base import BLUE, EDGE, GREY, ORANGE, Plotter

logger = logging.getLogger(__name__)

LEARNING_SIZES = np.linspace(0.2, 1.0, 5)
LEARNING_FOLDS = 3


class ModelResultPlotter(Plotter):
    """ROC, confusion matrix, learning curves and per-state scores."""

    group = "models"

    def __init__(self, store: ArtifactStore, score: CompositeScore) -> None:
        super().__init__(store)
        self.score = score

    def plot(
        self,
        model: PipelineClassifier,
        split: DataSplit,
        state_scores: pd.DataFrame,
        boundaries: Any,
    ) -> list[Path]:
        """Draw every figure of ``model``."""
        paths = [
            self._roc(model, split),
            self._confusion(model, split),
            self._learning_curve(model, split),
            self._states(model.name, state_scores, boundaries),
        ]
        history = getattr(model, "history", None)
        if history:
            paths.append(self._history(model.name, history))
        return paths

    def _roc(self, model: PipelineClassifier, split: DataSplit) -> Path:
        probability = model.predict_proba(split.X_test)
        false_rate, true_rate, _ = roc_curve(split.y_test, probability)
        auc = roc_auc_score(split.y_test, probability)
        figure, axis = self.subplots(figsize=(5, 4.5))
        axis.plot(false_rate, true_rate, color=BLUE, linewidth=2)
        axis.plot([0, 1], [0, 1], color=EDGE, linewidth=1, linestyle="--")
        axis.set_title(f"{model.name}: ROC on the test set (AUC {auc:.3f})")
        axis.set_xlabel("False positive rate")
        axis.set_ylabel("True positive rate")
        axis.grid(True)
        return self.save(figure, f"{model.name}_roc")

    def _confusion(self, model: PipelineClassifier, split: DataSplit) -> Path:
        figure, axis = self.subplots(figsize=(5, 4.5))
        ConfusionMatrixDisplay.from_predictions(
            split.y_test,
            model.predict(split.X_test),
            labels=[0, 1],
            display_labels=["≤ 1.5 mg/L", "> 1.5 mg/L"],
            cmap="Blues",
            values_format="d",
            colorbar=False,
            ax=axis,
        )
        axis.set_title(f"{model.name}: test set")
        return self.save(figure, f"{model.name}_confusion")

    def _combined(self, estimator: Any, X: np.ndarray, y: np.ndarray) -> float:
        predicted = estimator.predict(X)
        return self.score(
            recall_score(y, predicted, zero_division=0),
            accuracy_score(y, predicted),
            roc_auc_score(y, estimator.predict_proba(X)[:, 1]),
        )

    def _learning_curve(self, model: PipelineClassifier, split: DataSplit) -> Path:
        logger.info("Learning curve of %s (trains it many times)", model.name)
        if "history_fraction" in model.params:
            model = model.with_params({"history_fraction": 0.0})
        sizes, train, validation = learning_curve(
            clone(model.pipeline),
            split.X_train,
            split.y_train,
            train_sizes=LEARNING_SIZES,
            cv=StratifiedKFold(LEARNING_FOLDS, shuffle=True, random_state=model.seed),
            scoring=self._combined,
            shuffle=True,
            random_state=model.seed,
            error_score="raise",
        )
        figure, axis = self.subplots(figsize=(6, 4))
        for scores, color, marker, label in (
            (train, BLUE, "o", "Training"),
            (validation, ORANGE, "s", "Cross-validation"),
        ):
            axis.plot(
                sizes, scores.mean(axis=1), color=color, marker=marker, label=label
            )
        axis.set_title(f"{model.name}: learning curve")
        axis.set_xlabel("Training rows")
        axis.set_ylabel("Combined score")
        axis.grid(True)
        axis.legend()
        return self.save(figure, f"{model.name}_learning_curve")

    def _history(self, name: str, history: dict[str, list[float]]) -> Path:
        figure, axes = self.subplots(1, 2, figsize=(10, 4))
        for axis, metric in zip(axes, ("loss", "accuracy"), strict=True):
            for key, color, label in (
                (metric, BLUE, "Training"),
                (f"val_{metric}", ORANGE, "Held-out training rows"),
            ):
                if key in history:
                    axis.plot(history[key], color=color, linewidth=2, label=label)
            axis.set_xlabel("Epoch")
            axis.set_ylabel(metric.capitalize())
            axis.grid(True)
            axis.legend()
        figure.suptitle(f"{name}: training history")
        return self.save(figure, f"{name}_history")

    def _states(self, name: str, scores: pd.DataFrame, boundaries: Any) -> Path:
        shapes = boundaries.states.join(scores, on="State_Name")
        figure, axes = self.subplots(1, 2, figsize=(12, 6.5))
        for axis, metric in zip(axes, ("accuracy", "recall"), strict=True):
            boundaries.states.plot(ax=axis, color=GREY, edgecolor=EDGE, linewidth=0.3)
            known = shapes.dropna(subset=[metric])
            if not known.empty:
                known.plot(
                    ax=axis,
                    column=metric,
                    cmap="Blues",
                    vmin=0,
                    vmax=1,
                    edgecolor=EDGE,
                    linewidth=0.3,
                    legend=True,
                    legend_kwds={"shrink": 0.6},
                )
            axis.set_title(metric.capitalize())
            axis.set_axis_off()
        figure.suptitle(
            f"{name}: by state (all rows, including training; grey = no value)"
        )
        return self.save(figure, f"{name}_states")
