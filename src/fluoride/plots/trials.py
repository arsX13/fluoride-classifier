"""How each searched parameter affected the scores."""

import logging
from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from fluoride.plots.base import MARKERS, SERIES, Plotter

logger = logging.getLogger(__name__)

METRICS = {
    "recall": "Recall",
    "accuracy": "Accuracy",
    "auc": "AUC",
    "score": "Combined",
}
_LOG_SPAN = 50


class TrialPlotter(Plotter):
    """One panel per parameter, showing every trial."""

    group = "trials"

    def plot(self, name: str, trials: pd.DataFrame) -> list[Path]:
        """Draw the trials of one model; nothing if there was no search."""
        if trials.empty:
            logger.info(
                "No parameter figure for %s: it needs a search "
                "(--optimize random or optuna)",
                name,
            )
            return []
        return [self.save(self.figure(name, trials), f"{name}_parameters")]

    def figure(self, name: str, trials: pd.DataFrame) -> Figure:
        """Build the figure without saving it."""
        parameters = [column for column in trials if column not in METRICS]
        figure, axes = self.grid(len(parameters), 3, 12, 3.4)
        for axis, parameter in zip(axes, parameters, strict=True):
            self._panel(axis, trials, parameter)
        figure.legend(
            *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4
        )
        figure.suptitle(f"{name}: cross-validation scores of every trial")
        return figure

    @staticmethod
    def _panel(axis: Axes, trials: pd.DataFrame, parameter: str) -> None:
        values = trials[parameter]
        numeric = pd.api.types.is_numeric_dtype(values)
        positions = values
        if not numeric:
            labels = sorted(values.astype(str).unique())
            positions = values.astype(str).map(labels.index)
            axis.set_xticks(range(len(labels)), labels)
        for (metric, label), color, marker in zip(
            METRICS.items(), SERIES, MARKERS, strict=True
        ):
            axis.scatter(
                positions,
                trials[metric],
                color=color,
                marker=marker,
                s=18,
                label=label,
            )
        if numeric and values.min() > 0 and values.max() / values.min() > _LOG_SPAN:
            axis.set_xscale("log")
        axis.set_xlabel(parameter)
        axis.set_ylabel("Score")
        axis.grid(True)
