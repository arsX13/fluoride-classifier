"""The refactored code must reproduce the report's scores on the report's data."""

import pandas as pd
import pytest

from conftest import DEFAULT_CONFIG
from fluoride.config import ProjectConfig
from fluoride.data.splitting import DatasetSplitter
from fluoride.evaluation.evaluator import ModelEvaluator
from fluoride.models.factory import ModelFactory


@pytest.fixture(scope="module")
def cfg():
    return ProjectConfig.load(DEFAULT_CONFIG)


@pytest.fixture(scope="module")
def legacy_split(cfg):
    frame = pd.read_csv(cfg.paths.legacy_csv, low_memory=False).rename(
        columns={
            "AVG_PERCIPITATION_LAST_YEAR": "AVG_PRECIPITATION_LAST_YEAR",
            "CALCISOLS_CONCENTRATION": "CALCISOLS_PROBABILITY",
        }
    )
    splitter = DatasetSplitter(
        cfg.features.columns, cfg.split.test_size, cfg.split.seed
    )
    return splitter.split(frame)


@pytest.mark.slow
@pytest.mark.parametrize(
    "name, accuracy, recall",
    [("random_forest", 0.795, 0.733), ("adaboost", 0.800, 0.726)],
)
def test_matches_report(cfg, legacy_split, name, accuracy, recall):
    model = ModelFactory.create(
        name, cfg.models[name].params, cfg.split.pca_components, cfg.split.seed
    )
    split = legacy_split
    model.fit(split.X_train, split.y_train, split.feature_names)
    result = ModelEvaluator().evaluate(model, split.X_test, split.y_test)
    assert result.accuracy == pytest.approx(accuracy, abs=0.01)
    assert result.recall == pytest.approx(recall, abs=0.01)
