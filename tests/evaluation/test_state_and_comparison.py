import pandas as pd
import pytest

from fluoride.evaluation.comparison import LEGACY_BASELINE, BaselineComparison
from fluoride.evaluation.evaluator import EvaluationResult
from fluoride.evaluation.state_scorer import StateScorer


def test_state_without_positives_has_no_recall():
    states = pd.Series(["A", "A", "B", None])
    table = StateScorer().score(states, [0, 0, 1, 1], [0, 1, 1, 1])
    assert table.index.tolist() == ["A", "B"]
    assert table.loc["A", "accuracy"] == 0.5 and pd.isna(table.loc["A", "recall"])
    assert table.loc["B", "recall"] == 1.0
    assert table.loc["A", "samples"] == 2


@pytest.mark.parametrize("name", ["random_forest", "adaboost", "neural_network"])
def test_baseline_counts_agree_with_its_scores(name):
    result = LEGACY_BASELINE[name]
    (tn, fp), (fn, tp) = result.confusion
    assert tn + fp + fn + tp == 27585
    assert (tn + tp) / 27585 == pytest.approx(result.accuracy, abs=0.001)
    assert tp / (tp + fn) == pytest.approx(result.recall, abs=0.001)
    assert tp / (tp + fp) == pytest.approx(result.precision, abs=0.001)


def test_comparison_has_both_runs():
    new = EvaluationResult("random_forest", 0.8, 0.3, 0.7, 0.4, 0.85, [[5, 2], [1, 3]])
    ensemble = EvaluationResult("ensemble", 0.8, 0.3, 0.7, 0.4, 0.85, [[5, 2], [1, 3]])
    table = BaselineComparison().table([new, ensemble])
    forest = table[table.model == "random_forest"]
    assert forest.run.tolist() == ["report", "new"]
    assert forest.false_positives.tolist() == [5011, 2]
    assert forest.false_negatives.tolist() == [641, 1]
    assert forest.note.tolist() == ["", "different rows from the report"]
    assert table[table.model == "ensemble"].run.tolist() == ["new"]
    assert "adaboost" not in table.model.tolist()
