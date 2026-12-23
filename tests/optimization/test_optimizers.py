import dataclasses

import pandas as pd
import pytest

from conftest import BOOST, DEFAULT_CONFIG, FOREST, NETWORK, make_model
from fluoride.config import ProjectConfig
from fluoride.optimization import optuna_search
from fluoride.optimization.base import FixedParameters, create_optimizer
from fluoride.optimization.objective import CompositeScore
from fluoride.optimization.search_space import LogInt, SearchSpace

SPEC = {
    "n_estimators": {"type": "int", "low": 5, "high": 20, "log": True},
    "min_samples_leaf": {"type": "int", "low": 1, "high": 30},
    "criterion": {"type": "categorical", "choices": ["gini", "entropy"]},
}


def rf_model():
    return make_model("random_forest", FOREST, n_estimators=10)


def settings():
    cfg = ProjectConfig.load(DEFAULT_CONFIG).models["random_forest"]
    return dataclasses.replace(cfg, trials=3, cv_folds=3, search_jobs=1)


def optimizer(method):
    return create_optimizer(method, CompositeScore(), settings(), 42)


def test_score():
    assert CompositeScore()(0.5, 1.0, 1.0) == pytest.approx((0.8 + 2.0) / 3.6)


def test_log_int_stays_in_range():
    values = LogInt(5, 20).rvs(random_state=0, size=500)
    assert values.min() == 5 and values.max() == 20


@pytest.mark.parametrize("method", ["random", "optuna"])
def test_search(tmp_path, toy, method):
    result = optimizer(method).optimize(
        rf_model(), SearchSpace.from_config(SPEC), *toy, tmp_path / "t.csv"
    )
    assert len(result.trials) == 3
    columns = [*SPEC, "recall", "accuracy", "auc", "score"]
    assert result.trials.columns.tolist() == columns
    best = result.trials.loc[result.trials.score.idxmax()]
    assert result.best_params["n_estimators"] == best.n_estimators
    assert result.best_params["criterion"] == best.criterion
    assert len(pd.read_csv(tmp_path / "t.csv")) == 3


def test_search_keeps_fixed_network_params(tmp_path, toy):
    model = make_model("neural_network", NETWORK, epochs=2, batch_size=128)
    space = SearchSpace.from_config({"dropout": {"type": "float", "low": 0, "high": 1}})
    result = optimizer("optuna").optimize(model, space, *toy, tmp_path / "t.csv")
    assert list(result.best_params) == ["dropout"]
    final = model.with_params(result.best_params).params
    assert final["history_fraction"] == 0.1 and final["epochs"] == 2


@pytest.mark.parametrize("method", ["random", "optuna"])
def test_search_reaches_nested_parameters(tmp_path, toy, method):
    spec = {"estimator__max_depth": {"type": "int", "low": 1, "high": 3}}
    result = optimizer(method).optimize(
        make_model("adaboost", BOOST, n_estimators=5),
        SearchSpace.from_config(spec),
        *toy,
        tmp_path / "t.csv",
    )
    assert result.best_params["estimator__max_depth"] in (1, 2, 3)


def test_none_keeps_config_params(tmp_path, toy):
    result = FixedParameters().optimize(
        rf_model(), SearchSpace.from_config(SPEC), *toy, tmp_path / "t.csv"
    )
    assert result.best_params == {} and result.trials.empty
    assert not (tmp_path / "t.csv").exists()


def test_interrupted_optuna_keeps_finished_trials(tmp_path, toy, monkeypatch):
    original = optuna_search.cross_validate
    calls = []

    def fail_on_third(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(optuna_search, "cross_validate", fail_on_third)
    with pytest.raises(KeyboardInterrupt):
        optimizer("optuna").optimize(
            rf_model(), SearchSpace.from_config(SPEC), *toy, tmp_path / "t.csv"
        )
    assert len(pd.read_csv(tmp_path / "t.csv")) == 2


@pytest.mark.parametrize("method", ["random", "optuna"])
def test_locked_trials_file_does_not_stop_the_search(
    tmp_path, toy, monkeypatch, caplog, method
):
    def locked(*args, **kwargs):
        raise PermissionError("open in Excel")

    monkeypatch.setattr(pd.DataFrame, "to_csv", locked)
    result = optimizer(method).optimize(
        rf_model(), SearchSpace.from_config(SPEC), *toy, tmp_path / "t.csv"
    )
    assert len(result.trials) == 3
    assert "close it" in caplog.text
