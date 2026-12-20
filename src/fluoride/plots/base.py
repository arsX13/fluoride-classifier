"""Shared look and saving of every figure."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # draw to files only; no window is ever opened

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from fluoride.artifacts import ArtifactStore  # noqa: E402

# Colour-blind-safe series colours, always used in this order.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RED = "#ec4647"
SERIES = (BLUE, ORANGE, AQUA, YELLOW)
MARKERS = ("o", "s", "^", "D")
GREY = "#e7e7e7"
EDGE = "#8a8a8a"

STYLE: dict[Any, Any] = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#c2c2c2",
    "axes.axisbelow": True,
    "grid.color": GREY,
    "font.size": 9,
    "legend.frameon": False,
}


class Plotter(ABC):
    """Base class of the figure groups."""

    group: str

    def __init__(self, store: ArtifactStore) -> None:
        self.store = store

    @abstractmethod
    def plot(self, *args: Any, **kwargs: Any) -> list[Path]:
        """Draw this group's figures and return their files."""

    def subplots(self, rows: int = 1, columns: int = 1, **kwargs: Any) -> Any:
        """``plt.subplots`` in the shared style."""
        kwargs.setdefault("layout", "constrained")
        with plt.rc_context(STYLE):
            return plt.subplots(rows, columns, **kwargs)

    def grid(self, count: int, columns: int, width: float, height: float) -> Any:
        """A figure with ``count`` panels; unused cells are hidden."""
        rows = -(-count // columns)
        figure, axes = self.subplots(
            rows, columns, figsize=(width, height * rows), squeeze=False
        )
        flat = list(axes.flat)
        for axis in flat[count:]:
            axis.set_visible(False)
        return figure, flat[:count]

    def save(self, figure: Figure, name: str) -> Path:
        """Write the figure as a PNG and close it."""
        path = self.store.figure(self.group, name)
        try:
            figure.savefig(path, dpi=300)
        finally:
            plt.close(figure)
        return path
