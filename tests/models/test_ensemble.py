import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from conftest import BOOST, FEATURES, FOREST, make_model
from fluoride.config import EnsembleConfig
from fluoride.exceptions import ConfigError
from fluoride.models.base import FluorideClassifier
from fluoride.models.ensemble import (
    SoftVotingEnsemble,
    StackingEnsemble,
    create_ensemble,
)


class Stub:
    feature_names = tuple(FEATURES)

    def __init__(self, name, probability):
        self.name = name
        self.probability = probability

    def predict_proba(self, X):
        return np.full(len(X), self.probability)


def stubs():
    return [Stub("a", 0.2), Stub("b", 0.8)]


def tree_models(toy):
    specs = {"random_forest": FOREST, "adaboost": BOOST}
    return [make_model(name, spec).fit(*toy, FEATURES) for name, spec in specs.items()]


def test_soft_voting_is_weighted_mean(toy):
    ensemble = SoftVotingEnsemble(stubs(), {"a": 3, "b": 1}, 42).fit(*toy, FEATURES)
    assert ensemble.predict_proba(toy[0])[0] == pytest.approx(0.35)
    assert ensemble.predict(toy[0])[0] == 0


def test_stacking_beats_chance_and_round_trips(tmp_path, toy):
    ensemble = StackingEnsemble(tree_models(toy), 3, 42).fit(*toy, FEATURES)
    assert roc_auc_score(toy[1], ensemble.predict_proba(toy[0])) > 0.9
    ensemble.save(tmp_path / "e.joblib")
    loaded = FluorideClassifier.load(tmp_path / "e.joblib", FEATURES)
    assert loaded.name == "ensemble"


@pytest.mark.parametrize("method", ["soft_voting", "stacking"])
def test_create_ensemble(method):
    cfg = EnsembleConfig(True, method, {"a": 1, "b": 1}, 3)
    assert create_ensemble(cfg, stubs(), 42).name == "ensemble"


def test_one_member_is_rejected():
    with pytest.raises(ConfigError, match="two"):
        SoftVotingEnsemble(stubs()[:1], {"a": 1}, 42)
