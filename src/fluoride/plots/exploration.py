"""Figures that describe the data."""

import warnings
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from fluoride.data.features import SECONDARY_TARGET, TARGET
from fluoride.plots.base import BLUE, ORANGE, RED, STYLE, Plotter

# Visible range of each parameter, hiding extreme outliers (from the report).
AXIS_LIMITS = {
    "PH": (3, 11),
    "EC": (-50, 10000),
    "TH": (-50, 2500),
    "TOT_ALKALINITY": (-50, 1000),
    "CA": (-10, 400),
    "MG": (-10, 400),
    "NA": (-10, 1000),
    "K": (-10, 100),
    "FE": (-1, 4),
    "CARBONATE": (-10, 200),
    "BICARBONATE": (-1, 1500),
    "CHLORIDE": (-10, 2000),
    "SULPHATE": (-10, 1000),
    "NITRATE": (-10, 600),
    "FLUORIDE": (0, 20),
    "SAR": (-1, 40),
    "RSC": (-40, 25),
    "AVG_PRECIPITATION_LAST_YEAR": (-10, 700),
    "CALCISOLS_PROBABILITY": (-10, 40),
}
FLUORIDE_LIMIT = 1.5
PAIR_PLOT_ROWS = 5000
# Names too long to sit side by side under the small pair-plot panels.
_SHORT_NAMES = {
    "AVG_PRECIPITATION_LAST_YEAR": "PRECIPITATION\n(last year)",
    "CALCISOLS_PROBABILITY": "CALCISOLS\n(%)",
}
_NOT_PARAMETERS = {"FLUORIDE", TARGET, SECONDARY_TARGET, "year"}


def _panel_title(name: str, values: pd.Series) -> str:
    """The name, noting why its box is flat when most values are zero."""
    low, high = values.quantile([0.25, 0.75])
    if low == high == 0:
        return f"{name} ({(values.dropna() == 0).mean():.0%} are 0)"
    return name


class ExplorationPlotter(Plotter):
    """Distributions, correlations and the principal components."""

    group = "exploration"

    def plot(self, features: pd.DataFrame, columns: Sequence[str]) -> list[Path]:
        """Draw every exploration figure."""
        parameters = [
            name
            for name in features.select_dtypes("number").columns
            if name in AXIS_LIMITS and name not in _NOT_PARAMETERS
        ]
        with warnings.catch_warnings():
            # seaborn still passes an argument matplotlib now calls deprecated
            warnings.filterwarnings("ignore", "vert: bool was deprecated")
            return [
                self._top_correlations(features, parameters),
                self._against_fluoride(features, parameters, "all_parameters"),
                self._boxes(features, parameters),
                self._boxes_by_year(features, parameters),
                self._fluoride_by_state(features),
                self._pair_plot(features, list(columns)),
                self._pca_variance(features, list(columns)),
            ]

    def _top_correlations(self, features: pd.DataFrame, names: list[str]) -> Path:
        correlation = features[names].corrwith(features["FLUORIDE"])
        top = correlation.abs().sort_values(ascending=False).index[:10]
        return self._against_fluoride(
            features, list(top), "top_correlations", correlation
        )

    def _against_fluoride(
        self,
        features: pd.DataFrame,
        names: list[str],
        figure_name: str,
        correlation: pd.Series | None = None,
    ) -> Path:
        figure, axes = self.grid(len(names), 4, 12, 2.6)
        for axis, name in zip(axes, names, strict=True):
            axis.scatter(
                features[name],
                features["FLUORIDE"],
                s=2,
                alpha=0.2,
                color=BLUE,
                rasterized=True,
            )
            axis.axhline(FLUORIDE_LIMIT, color=RED, linewidth=1)
            axis.set_xlim(AXIS_LIMITS[name])
            axis.set_ylim(AXIS_LIMITS["FLUORIDE"])
            axis.set_xlabel(name)
            axis.set_ylabel("Fluoride (mg/L)")
            if correlation is not None:
                axis.set_title(f"Pearson r = {correlation[name]:.2f}")
        return self.save(figure, figure_name)

    def _boxes(self, features: pd.DataFrame, names: list[str]) -> Path:
        figure, axes = self.grid(len(names), 5, 12, 2.4)
        for axis, name in zip(axes, names, strict=True):
            sns.boxplot(y=features[name], ax=axis, showfliers=False, color=BLUE)
            axis.set_ylabel("")
            axis.set_title(_panel_title(name, features[name]), fontsize=8)
        return self.save(figure, "box_parameters")

    def _boxes_by_year(self, features: pd.DataFrame, names: list[str]) -> Path:
        names = [*names, "FLUORIDE"]
        figure, axes = self.grid(len(names), 2, 12, 2.4)
        for axis, name in zip(axes, names, strict=True):
            sns.boxplot(
                data=features, x="year", y=name, ax=axis, showfliers=False, color=BLUE
            )
            axis.tick_params(axis="x", labelrotation=90, labelsize=7)
            axis.set_xlabel("")
            axis.set_ylabel("")
            axis.set_title(_panel_title(name, features[name]), fontsize=8)
        return self.save(figure, "box_by_year")

    def _fluoride_by_state(self, features: pd.DataFrame) -> Path:
        order = sorted(features["STATE_NAME"].dropna().unique())
        figure, axis = self.subplots(figsize=(8, max(4, 0.3 * len(order))))
        sns.boxplot(
            data=features,
            y="STATE_NAME",
            x="FLUORIDE",
            order=order,
            orient="h",
            color=BLUE,
            fliersize=1,
            ax=axis,
        )
        axis.set_xscale("symlog")
        axis.set_xlim(left=-0.1)
        axis.axvline(FLUORIDE_LIMIT, color=RED, linewidth=1)
        axis.set_xlabel("Fluoride (mg/L)")
        axis.set_ylabel("")
        return self.save(figure, "box_by_state")

    def _pair_plot(self, features: pd.DataFrame, columns: list[str]) -> Path:
        sample = features[[*columns, TARGET]].astype(float)
        if len(sample) > PAIR_PLOT_ROWS:
            sample = sample.sample(PAIR_PLOT_ROWS, random_state=42)
        classes = {0.0: "≤ 1.5 mg/L", 1.0: "> 1.5 mg/L"}
        sample["Fluoride"] = sample.pop(TARGET).map(classes)
        limits = {
            _SHORT_NAMES.get(name, name): value for name, value in AXIS_LIMITS.items()
        }
        sample = sample.rename(columns=_SHORT_NAMES)
        with plt.rc_context(STYLE):
            grid = sns.pairplot(
                sample,
                hue="Fluoride",
                hue_order=list(classes.values()),
                palette=[BLUE, ORANGE],
                height=1.6,
                corner=True,
                plot_kws={"s": 4, "alpha": 0.3, "rasterized": True},
            )
        for axis in grid.figure.axes:
            if axis.get_xlabel() in limits:
                axis.set_xlim(limits[axis.get_xlabel()])
            if axis.get_ylabel() in limits:
                axis.set_ylim(limits[axis.get_ylabel()])
        return self.save(grid.figure, "pair_plot")

    def _pca_variance(self, features: pd.DataFrame, columns: list[str]) -> Path:
        pca = PCA().fit(StandardScaler().fit_transform(features[columns]))
        ratio = pca.explained_variance_ratio_
        positions = np.arange(1, len(ratio) + 1)
        figure, axis = self.subplots(figsize=(6, 4))
        bars = axis.bar(positions, ratio, color=BLUE, width=0.7)
        axis.bar_label(bars, fmt="%.2f", fontsize=8)
        axis.set_xlabel("Principal component")
        axis.set_ylabel("Share of variance explained")
        return self.save(figure, "pca_variance")
