import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from conftest import FEATURES
from fluoride.artifacts import ArtifactStore
from fluoride.data.splitting import DataSplit
from fluoride.evaluation.evaluator import EvaluationResult
from fluoride.models.factory import ModelFactory
from fluoride.optimization.objective import CompositeScore
from fluoride.plots.comparison import ComparisonPlotter
from fluoride.plots.model_results import ModelResultPlotter
from fluoride.plots.trials import TrialPlotter


def result(name, score):
    return EvaluationResult(name, 0.8, 0.3, 0.7, 0.4, 0.85, [[5, 2], [1, 3]], score)


THREE = [
    result("random_forest", 0.7),
    result("adaboost", 0.6),
    result("neural_network", 0.8),
]


@pytest.fixture
def store(tmp_path):
    return ArtifactStore(tmp_path)


def test_comparison_panels(store):
    one = ComparisonPlotter(store).figure(THREE, None)
    two = ComparisonPlotter(store).figure(THREE, result("ensemble", 0.9))
    assert (len(one.axes), len(two.axes)) == (1, 2)
    assert two.axes[0].get_ylim() == two.axes[1].get_ylim()
    labels = [tick.get_text() for tick in one.axes[0].get_xticklabels()]
    assert labels == ["neural_network", "random_forest", "adaboost"]
    plt.close("all")


def test_comparison_file(store):
    paths = ComparisonPlotter(store).plot(THREE, None)
    assert [path.stem for path in paths] == ["model_comparison"]
    assert not plt.get_fignums()


TRIALS = pd.DataFrame(
    {
        "learning_rate": [0.001, 0.01, 0.2],
        "criterion": ["gini", "entropy", "gini"],
        "recall": [0.7, 0.72, 0.74],
        "accuracy": [0.8, 0.8, 0.79],
        "auc": [0.83, 0.84, 0.85],
        "score": [0.76, 0.77, 0.78],
    }
)


def test_trial_panels(store):
    plotter = TrialPlotter(store)
    figure = plotter.figure("random_forest", TRIALS)
    panels = [axis for axis in figure.axes if axis.get_visible()]
    assert [axis.get_xlabel() for axis in panels] == ["learning_rate", "criterion"]
    assert panels[0].get_xscale() == "log" and len(panels[0].collections) == 4
    plt.close(figure)
    paths = plotter.plot("random_forest", TRIALS)
    assert [path.stem for path in paths] == ["random_forest_parameters"]


def test_no_trials_no_figure(store, caplog):
    caplog.set_level("INFO")
    assert TrialPlotter(store).plot("adaboost", pd.DataFrame()) == []
    assert "search" in caplog.text


class Boundaries:
    states = gpd.GeoDataFrame(
        {"State_Name": ["A", "B"]},
        geometry=[box(70, 20, 71, 22), box(71, 20, 72, 22)],
        crs="EPSG:4326",
    )


@pytest.mark.parametrize(
    "name, params, history",
    [
        (
            "random_forest",
            {"n_estimators": 10, "min_samples_leaf": 2, "criterion": "gini"},
            False,
        ),
        (
            "neural_network",
            {
                "neurons": 8,
                "layers": 1,
                "growth": 1.0,
                "dropout": 0.1,
                "learning_rate": 0.01,
                "batch_size": 128,
                "epochs": 2,
                "history_fraction": 0.1,
            },
            True,
        ),
    ],
)
def test_model_figures(store, toy, name, params, history):
    X, y = toy
    split = DataSplit(
        X[:300], X[300:], y[:300], y[300:], pd.RangeIndex(100), tuple(FEATURES)
    )
    model = ModelFactory.create(name, params, 7, 42).fit(X[:300], y[:300], FEATURES)
    states = pd.DataFrame(
        {"accuracy": [0.9], "recall": [np.nan], "samples": [3]}, index=["A"]
    )
    paths = ModelResultPlotter(store, CompositeScore()).plot(
        model, split, states, Boundaries()
    )
    expected = {f"{name}_{s}" for s in ("roc", "confusion", "learning_curve", "states")}
    if history:
        expected.add(f"{name}_history")
    assert {path.stem for path in paths} == expected
    assert not plt.get_fignums()
