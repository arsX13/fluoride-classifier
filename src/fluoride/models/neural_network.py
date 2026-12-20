"""Neural network classifier."""

from fluoride.models.base import PipelineClassifier
from fluoride.models.keras_classifier import KerasMlpClassifier


class NeuralNetworkModel(PipelineClassifier):
    """The Keras network behind the common interface."""

    name = "neural_network"

    def build_estimator(self) -> KerasMlpClassifier:
        """Create the untrained network."""
        return KerasMlpClassifier(**self.params, seed=self.seed)

    @property
    def history(self) -> dict[str, list[float]]:
        """Loss and accuracy of every training epoch."""
        return self.pipeline.named_steps["model"].history_
