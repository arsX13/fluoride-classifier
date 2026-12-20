import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score

from conftest import FEATURES
from fluoride.models.base import FluorideClassifier
from fluoride.models.factory import ModelFactory
from fluoride.models.keras_classifier import KerasMlpClassifier

SMALL = {
    "neurons": 16,
    "layers": 1,
    "growth": 1.0,
    "dropout": 0.1,
    "learning_rate": 0.01,
    "batch_size": 64,
    "epochs": 3,
    "history_fraction": 0.1,
}


def test_layer_sizes():
    assert KerasMlpClassifier().layer_sizes() == [32, 64, 96]


def test_learns_and_reports_history(toy):
    model = KerasMlpClassifier(
        neurons=32,
        layers=1,
        growth=1.0,
        epochs=100,
        batch_size=64,
        learning_rate=0.01,
        history_fraction=0.1,
    )
    model.fit(*toy)
    assert model.predict_proba(toy[0]).shape == (400, 2)
    assert balanced_accuracy_score(toy[1], model.predict(toy[0])) > 0.9
    assert len(model.history_["val_loss"]) == 100


def test_clone_and_save(tmp_path, toy):
    model = ModelFactory.create("neural_network", SMALL, 7, 42).fit(*toy, FEATURES)
    clone(model.pipeline)
    assert len(model.history["loss"]) == 3
    model.save(tmp_path / "n.joblib")
    loaded = FluorideClassifier.load(tmp_path / "n.joblib", FEATURES)
    assert np.allclose(
        loaded.predict_proba(toy[0]), model.predict_proba(toy[0]), atol=1e-6
    )


def test_same_seed_same_model(toy):
    probabilities = [
        ModelFactory.create("neural_network", SMALL, 7, 42)
        .fit(*toy, FEATURES)
        .predict_proba(toy[0])
        for _ in range(2)
    ]
    assert probabilities[0] == pytest.approx(probabilities[1], abs=1e-6)
