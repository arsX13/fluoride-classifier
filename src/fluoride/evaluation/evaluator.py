"""Test-set scores of one model."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fluoride.models.base import FluorideClassifier


@dataclass(frozen=True)
class EvaluationResult:
    """Scores at a 0.5 threshold; ``confusion`` is [[TN, FP], [FN, TP]]."""

    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc: float
    confusion: list[list[int]]
    score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Plain values, ready to save as JSON."""
        return asdict(self)


class ModelEvaluator:
    """Scores a trained model."""

    def __init__(
        self, score: Callable[[float, float, float], float] | None = None
    ) -> None:
        self.score = score

    def evaluate(
        self, model: FluorideClassifier, X: np.ndarray, y: np.ndarray
    ) -> EvaluationResult:
        """Compare the model's predictions with the true classes."""
        probability = model.predict_proba(X)
        predicted = model.predict(X)
        accuracy = float(accuracy_score(y, predicted))
        recall = float(recall_score(y, predicted, zero_division=0))
        auc = float(roc_auc_score(y, probability))
        return EvaluationResult(
            name=model.name,
            accuracy=accuracy,
            precision=float(precision_score(y, predicted, zero_division=0)),
            recall=recall,
            f1=float(f1_score(y, predicted, zero_division=0)),
            auc=auc,
            confusion=confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
            score=self.score(recall, accuracy, auc) if self.score else None,
        )
