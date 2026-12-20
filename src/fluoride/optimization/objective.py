"""The score that ranks parameter sets and models."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CompositeScore:
    """Weighted mean of recall, accuracy and ROC AUC."""

    recall: float = 1.6
    accuracy: float = 1.0
    auc: float = 1.0

    def __call__(self, recall: float, accuracy: float, auc: float) -> float:
        """Combine the three scores."""
        total = self.recall + self.accuracy + self.auc
        return (
            self.recall * recall + self.accuracy * accuracy + self.auc * auc
        ) / total
