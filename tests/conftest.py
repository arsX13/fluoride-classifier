from pathlib import Path

import numpy as np
import pytest
import yaml

from fluoride.config import ProjectConfig
from fluoride.models.base import PipelineClassifier
from fluoride.models.builder import build_model

DEFAULT_CONFIG = Path(__file__).parents[1] / "config" / "default.yaml"


@pytest.fixture
def cfg_dict():
    return yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))


@pytest.fixture
def load(tmp_path):
    def _load(data):
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return ProjectConfig.load(path)

    return _load


FEATURES = ["a", "b", "c", "d", "e", "f", "g"]
FOREST = {
    "_target_": "sklearn.ensemble.RandomForestClassifier",
    "n_estimators": 20,
    "min_samples_leaf": 2,
    "class_weight": "balanced",
    "random_state": 42,
}
BOOST = {
    "_target_": "sklearn.ensemble.AdaBoostClassifier",
    "n_estimators": 20,
    "learning_rate": 0.1,
    "algorithm": "SAMME.R",
    "random_state": 42,
    "estimator": {
        "_target_": "sklearn.tree.DecisionTreeClassifier",
        "max_depth": 2,
        "class_weight": "balanced",
    },
}
NETWORK = {
    "_target_": "fluoride.models.keras_classifier.KerasMlpClassifier",
    "neurons": 16,
    "layers": 1,
    "growth": 1.0,
    "dropout": 0.1,
    "learning_rate": 0.01,
    "batch_size": 64,
    "epochs": 3,
    "history_fraction": 0.1,
    "seed": 42,
}


def make_model(name: str, spec: dict, **changes: object) -> PipelineClassifier:
    """An untrained model of the toy data."""
    return build_model(name, spec | changes, pca_components=7, seed=42)


@pytest.fixture
def toy():
    """400 separable rows, 7 features, about 10% positive."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 7)).astype("float32")
    y = (X[:, 0] + X[:, 1] > 1.8).astype(int)
    return X, y


@pytest.fixture
def tiny_config(tmp_path, cfg_dict):
    """A whole miniature project: workbooks, shapes, maps and a fast config."""
    from tiny_project import build

    return build(tmp_path, cfg_dict)
