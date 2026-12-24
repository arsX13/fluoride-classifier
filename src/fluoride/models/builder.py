"""Create models from the ``estimator`` sections of the configuration."""

from collections.abc import Mapping
from typing import Any

from hydra.errors import HydraException
from hydra.utils import instantiate
from sklearn.base import BaseEstimator

from fluoride.config import ProjectConfig
from fluoride.exceptions import ConfigError, one_line
from fluoride.models.base import PipelineClassifier


def build_model(
    name: str,
    spec: Mapping[str, Any],
    pca_components: int,
    seed: int,
    scaling: str = "standard",
) -> PipelineClassifier:
    """Build an untrained model.

    Args:
        name: The model's name in the configuration.
        spec: ``_target_``, the class to create, and its arguments.
        pca_components: Principal components given to the estimator.
        seed: Seed of the quantile scaling and of the learning curve's folds.
        scaling: ``standard`` or ``quantile``.

    Raises:
        ConfigError: If ``spec`` does not describe a usable classifier.
    """
    where = f"models.{name}.estimator"
    try:
        estimator = instantiate(dict(spec), _convert_="all")
    except HydraException as error:
        raise ConfigError(f"{where}: {one_line(error)}") from error
    if not isinstance(estimator, BaseEstimator):
        raise ConfigError(f"{where}: {spec['_target_']} is not a scikit-learn class")
    if not hasattr(estimator, "predict_proba"):
        raise ConfigError(f"{where}: {spec['_target_']} has no predict_proba")
    return PipelineClassifier(name, estimator, pca_components, seed, scaling)


def check_models(config: ProjectConfig) -> None:
    """Build every enabled model once, to find mistakes before any long work.

    Raises:
        ConfigError: Naming the first wrong setting.
    """
    for name in config.enabled_models:
        settings = config.models[name]
        split = config.split
        model = build_model(
            name,
            settings.estimator,
            split.pca_components,
            split.seed,
            settings.scaling,
        )
        for param in settings.search_space:
            if param not in model.params:
                raise ConfigError(
                    f"models.{name}.search_space.{param} is not a parameter of the "
                    f"estimator; choose from {', '.join(model.params)}"
                )
