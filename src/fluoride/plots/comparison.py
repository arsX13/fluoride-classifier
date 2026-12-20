"""The best model of each type side by side, and the ensemble."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from fluoride.evaluation.evaluator import EvaluationResult
from fluoride.plots.base import SERIES, Plotter

METRICS = {
    "recall": "Recall",
    "accuracy": "Accuracy",
    "auc": "AUC",
    "score": "Combined",
}
_WIDTH = 0.2


class ComparisonPlotter(Plotter):
    """Grouped bars of the test scores."""

    group = "comparison"

    def plot(
        self,
        results: Sequence[EvaluationResult],
        ensemble: EvaluationResult | None,
    ) -> list[Path]:
        """Save the comparison figure."""
        return [self.save(self.figure(results, ensemble), "model_comparison")]

    def figure(
        self,
        results: Sequence[EvaluationResult],
        ensemble: EvaluationResult | None,
    ) -> Figure:
        """Models ordered by combined score; the ensemble in a panel of its own."""
        ordered = sorted(results, key=lambda result: result.score or 0.0, reverse=True)
        groups = [ordered] + ([[ensemble]] if ensemble is not None else [])
        figure, axes = self.subplots(
            1,
            len(groups),
            figsize=(2.6 * sum(len(group) for group in groups) + 0.5, 4.8),
            sharey=True,
            squeeze=False,
            width_ratios=[len(group) for group in groups],
        )
        for axis, group in zip(axes[0], groups, strict=True):
            self._bars(axis, group)
        axes[0][0].set_ylim(0, 1.05)
        axes[0][0].set_ylabel("Score on the test set")
        axes[0][0].set_title("Best model of each type")
        if ensemble is not None:
            axes[0][1].set_title("Ensemble")
        figure.legend(
            *axes[0][0].get_legend_handles_labels(), loc="outside lower center", ncols=4
        )
        return figure

    @staticmethod
    def _bars(axis: Axes, results: Sequence[EvaluationResult]) -> None:
        positions = np.arange(len(results))
        for offset, ((key, label), color) in enumerate(
            zip(METRICS.items(), SERIES, strict=True)
        ):
            values = [getattr(result, key) for result in results]
            bars = axis.bar(
                positions + (offset - 1.5) * _WIDTH,
                values,
                width=_WIDTH * 0.92,
                color=color,
                label=label,
            )
            axis.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
        axis.set_xticks(positions, [result.name for result in results])
        axis.grid(True, axis="y")
