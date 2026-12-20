import numpy as np
import pytest

from conftest import FEATURES
from fluoride.evaluation.evaluator import ModelEvaluator
from fluoride.exceptions import ConfigError, MissingArtifactError
from fluoride.models.base import FluorideClassifier
from fluoride.models.factory import ModelFactory

RF = {"n_estimators": 20, "min_samples_leaf": 2, "criterion": "gini"}
ADA = {"n_estimators": 20, "max_depth": 2, "learning_rate": 0.1, "algorithm": "SAMME.R"}


@pytest.mark.parametrize("name, params", [("random_forest", RF), ("adaboost", ADA)])
def test_fit_save_load(tmp_path, toy, name, params):
    model = ModelFactory.create(name, params, 7, 42).fit(*toy, FEATURES)
    model.save(tmp_path / "m.joblib")
    loaded = FluorideClassifier.load(tmp_path / "m.joblib", FEATURES)
    probabilities = model.predict_proba(toy[0])
    assert probabilities.shape == (400,)
    assert np.allclose(loaded.predict_proba(toy[0]), probabilities)
    assert (model.predict(toy[0]) == toy[1]).mean() > 0.85


def test_load_refuses_other_features(tmp_path, toy):
    ModelFactory.create("random_forest", RF, 7, 42).fit(*toy, FEATURES).save(
        tmp_path / "m.joblib"
    )
    with pytest.raises(MissingArtifactError, match="train"):
        FluorideClassifier.load(tmp_path / "m.joblib", ["PH", "EC"])


@pytest.mark.parametrize("content", [None, b"not a model"])
def test_load_missing_or_damaged(tmp_path, content):
    path = tmp_path / "m.joblib"
    if content:
        path.write_bytes(content)
    with pytest.raises(MissingArtifactError, match="fluoride train"):
        FluorideClassifier.load(path, FEATURES)


def test_adaboost_depth_is_a_tree_parameter():
    model = ModelFactory.create("adaboost", ADA, 7, 42)
    assert model.param_path("max_depth") == "model__estimator__max_depth"
    assert model.param_path("learning_rate") == "model__learning_rate"
    assert model.with_params({"max_depth": 5}).params["max_depth"] == 5
    assert model.params["max_depth"] == 2


def test_unknown_model():
    with pytest.raises(ConfigError, match="svm"):
        ModelFactory.create("svm", {}, 7, 42)


class Stub:
    name = "stub"

    def predict_proba(self, X):
        return np.array([0.1, 0.9, 0.8, 0.2])

    def predict(self, X):
        return (self.predict_proba(X) > 0.5).astype(int)


def test_evaluate_confusion():
    result = ModelEvaluator(lambda r, a, u: r + a + u).evaluate(
        Stub(), np.zeros((4, 1)), np.array([0, 1, 0, 1])
    )
    assert result.name == "stub"
    assert result.confusion == [[1, 1], [1, 1]]
    assert result.recall == 0.5 and result.precision == 0.5
    assert result.score == pytest.approx(0.5 + 0.5 + result.auc)
    assert result.to_dict()["confusion"] == [[1, 1], [1, 1]]
