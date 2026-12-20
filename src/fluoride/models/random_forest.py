"""Random Forest classifier."""

from sklearn.ensemble import RandomForestClassifier

from fluoride.models.base import PipelineClassifier


class RandomForestModel(PipelineClassifier):
    """A forest with balanced class weights."""

    name = "random_forest"

    def build_estimator(self) -> RandomForestClassifier:
        """Create the untrained forest."""
        return RandomForestClassifier(
            **self.params,
            class_weight="balanced",
            n_jobs=-1,
            random_state=self.seed,
        )
