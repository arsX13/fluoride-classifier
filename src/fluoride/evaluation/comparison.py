"""Put the new scores beside those of the original report."""

from collections.abc import Mapping, Sequence

import pandas as pd

from fluoride.evaluation.evaluator import EvaluationResult

NEW_ROWS_NOTE = "different rows from the report"


def _baseline(
    name: str,
    accuracy: float,
    precision: float,
    recall: float,
    auc: float,
    confusion: list[list[int]],
) -> EvaluationResult:
    f1 = 2 * precision * recall / (precision + recall)
    return EvaluationResult(name, accuracy, precision, recall, f1, auc, confusion)


# Recomputed from the saved models of the report on its test set of 27,585 rows.
LEGACY_BASELINE: dict[str, EvaluationResult] = {
    result.name: result
    for result in (
        _baseline(
            "random_forest", 0.795, 0.260, 0.733, 0.839, [[20173, 5011], [641, 1760]]
        ),
        _baseline("adaboost", 0.800, 0.264, 0.726, 0.841, [[20324, 4860], [659, 1742]]),
        _baseline(
            "neural_network", 0.785, 0.257, 0.773, 0.853, [[19803, 5381], [544, 1857]]
        ),
    )
}


class BaselineComparison:
    """Builds the table of old against new scores."""

    def __init__(
        self, baseline: Mapping[str, EvaluationResult] = LEGACY_BASELINE
    ) -> None:
        self.baseline = baseline

    def table(self, results: Sequence[EvaluationResult]) -> pd.DataFrame:
        """Report and new rows side by side, grouped by model."""
        rows = []
        for result in results:
            if result.name in self.baseline:
                rows.append(self._row(self.baseline[result.name], "report", ""))
            rows.append(self._row(result, "new", NEW_ROWS_NOTE))
        return pd.DataFrame(rows)

    @staticmethod
    def _row(result: EvaluationResult, run: str, note: str) -> dict:
        return {
            "model": result.name,
            "run": run,
            "accuracy": result.accuracy,
            "precision": result.precision,
            "recall": result.recall,
            "auc": result.auc,
            "false_positives": result.confusion[0][1],
            "false_negatives": result.confusion[1][0],
            "note": note,
        }
