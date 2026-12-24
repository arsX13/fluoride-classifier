import numpy as np
import pytest

from conftest import BOOST, DEFAULT_CONFIG, FEATURES, FOREST, make_model
from fluoride.config import ProjectConfig
from fluoride.evaluation.evaluator import ModelEvaluator
from fluoride.exceptions import ConfigError, MissingArtifactError
from fluoride.models.base import FluorideClassifier
from fluoride.models.builder import build_model, check_models


@pytest.mark.parametrize("name, spec", [("random_forest", FOREST), ("adaboost", BOOST)])
def test_fit_save_load(tmp_path, toy, name, spec):
    model = make_model(name, spec).fit(*toy, FEATURES)
    model.save(tmp_path / "m.joblib")
    loaded = FluorideClassifier.load(tmp_path / "m.joblib", FEATURES)
    probabilities = model.predict_proba(toy[0])
    assert probabilities.shape == (400,)
    assert np.allclose(loaded.predict_proba(toy[0]), probabilities)
    assert (model.predict(toy[0]) == toy[1]).mean() > 0.85


def test_load_refuses_other_features(tmp_path, toy):
    make_model("random_forest", FOREST).fit(*toy, FEATURES).save(tmp_path / "m.joblib")
    with pytest.raises(MissingArtifactError, match="train"):
        FluorideClassifier.load(tmp_path / "m.joblib", ["PH", "EC"])


@pytest.mark.parametrize("content", [None, b"not a model"])
def test_load_missing_or_damaged(tmp_path, content):
    path = tmp_path / "m.joblib"
    if content:
        path.write_bytes(content)
    with pytest.raises(MissingArtifactError, match="fluoride train"):
        FluorideClassifier.load(path, FEATURES)


def test_params_reach_nested_objects():
    model = make_model("adaboost", BOOST)
    changed = model.with_params({"estimator__max_depth": 5})
    assert changed.params["estimator__max_depth"] == 5
    assert model.params["estimator__max_depth"] == 2
    assert "estimator" not in model.params  # only plain values


def test_any_scikit_learn_classifier_works(toy):
    spec = {"_target_": "sklearn.linear_model.LogisticRegression", "C": 10.0}
    model = make_model("logistic", spec).fit(*toy, FEATURES)
    assert model.name == "logistic" and model.params["C"] == 10.0
    assert (model.predict(toy[0]) == toy[1]).mean() > 0.85


@pytest.mark.parametrize(
    "spec, word",
    [
        (FOREST | {"_target_": "sklearn.ensemble.RandomFores"}, "RandomFores"),
        (FOREST | {"n_estimator": 5}, "n_estimator"),
        ({"_target_": "sklearn.linear_model.LinearRegression"}, "predict_proba"),
        ({"_target_": "builtins.dict"}, "scikit-learn"),
    ],
)
def test_bad_estimator_names_the_problem(spec, word):
    with pytest.raises(ConfigError, match=word) as error:
        make_model("mine", spec)
    assert "models.mine" in str(error.value) and "\n" not in str(error.value)


def test_quantile_scaling_ignores_the_shape_of_the_values(toy):
    X, y = toy
    spec = {"_target_": "sklearn.linear_model.LogisticRegression"}
    model = build_model("m", spec, pca_components=7, seed=42, scaling="quantile")
    model = model.with_params({"C": 10.0})  # copies keep the scaling
    normal = model.fit(X, y, FEATURES).predict_proba(X)
    skewed = model.with_params({}).fit(np.exp(X), y, FEATURES).predict_proba(np.exp(X))
    assert skewed == pytest.approx(normal, abs=0.01)


def test_check_models_finds_unknown_search_parameters():
    cfg = ProjectConfig.load(
        DEFAULT_CONFIG,
        ["+models.adaboost.search_space.max_depth={type: int, low: 1, high: 3}"],
    )
    with pytest.raises(ConfigError, match="adaboost.search_space.max_depth"):
        check_models(cfg)


@pytest.mark.parametrize("path", sorted(DEFAULT_CONFIG.parent.glob("*.yaml")))
def test_shipped_configs_are_valid(path):
    check_models(ProjectConfig.load(path))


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
