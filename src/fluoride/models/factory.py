"""Create classifiers by the names used in the configuration."""

from collections.abc import Mapping
from typing import Any

from fluoride.exceptions import ConfigError
from fluoride.models.adaboost import AdaBoostModel
from fluoride.models.base import PipelineClassifier
from fluoride.models.neural_network import NeuralNetworkModel
from fluoride.models.random_forest import RandomForestModel


class ModelFactory:
    """Maps model names to classes."""

    _classes: dict[str, type[PipelineClassifier]] = {
        cls.name: cls for cls in (RandomForestModel, AdaBoostModel, NeuralNetworkModel)
    }

    @classmethod
    def create(
        cls, name: str, params: Mapping[str, Any], pca_components: int, seed: int
    ) -> PipelineClassifier:
        """Build an untrained model.

        Raises:
            ConfigError: If there is no model of that name.
        """
        if name not in cls._classes:
            raise ConfigError(
                f"Unknown model '{name}'; choose from {', '.join(cls._classes)}"
            )
        return cls._classes[name](params, pca_components, seed)
