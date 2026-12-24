import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score

from conftest import FEATURES, NETWORK, make_model
from fluoride.exceptions import ConfigError
from fluoride.models.base import FluorideClassifier
from fluoride.models.keras_classifier import KerasMlpClassifier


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
    model = make_model("neural_network", NETWORK).fit(*toy, FEATURES)
    clone(model.pipeline)
    assert len(model.history["loss"]) == 3
    model.save(tmp_path / "n.joblib")
    loaded = FluorideClassifier.load(tmp_path / "n.joblib", FEATURES)
    assert np.allclose(
        loaded.predict_proba(toy[0]), model.predict_proba(toy[0]), atol=1e-6
    )


def test_same_seed_same_model(toy):
    probabilities = [
        make_model("neural_network", NETWORK).fit(*toy, FEATURES).predict_proba(toy[0])
        for _ in range(2)
    ]
    assert probabilities[0] == pytest.approx(probabilities[1], abs=1e-6)


def test_without_history_trains_on_every_row():
    model = make_model("neural_network", NETWORK)
    assert model.without_history().params["history_fraction"] == 0.0
    assert model.params["history_fraction"] == 0.1


@pytest.mark.parametrize("schedule, last", [("constant", 0.01), ("cosine", 0.0)])
def test_learning_rate_schedule(toy, schedule, last):
    spec = NETWORK | {"learning_rate_schedule": schedule}
    model = make_model("neural_network", spec).fit(*toy, FEATURES)
    optimizer = model.pipeline["model"].model_.optimizer
    assert float(optimizer.learning_rate) == pytest.approx(last, abs=1e-6)


def test_unknown_schedule_is_found_before_training(toy):
    with pytest.raises(ConfigError, match="cosin"):
        make_model("neural_network", NETWORK | {"learning_rate_schedule": "cosin"})
    searched = make_model("neural_network", NETWORK)
    with pytest.raises(ValueError, match="cosin"):
        searched.with_params({"learning_rate_schedule": "cosin"}).fit(*toy, FEATURES)


def test_networks_saved_before_schedules_still_load():
    state = KerasMlpClassifier().__getstate__()
    del state["learning_rate_schedule"]
    old = KerasMlpClassifier.__new__(KerasMlpClassifier)
    old.__setstate__(state)
    assert old.get_params()["learning_rate_schedule"] == "constant"
