"""Scores of a model in each state."""

from collections.abc import Sequence

import numpy as np
import pandas as pd


class StateScorer:
    """Accuracy and recall per state."""

    def score(
        self, states: pd.Series, y_true: Sequence[int], y_pred: Sequence[int]
    ) -> pd.DataFrame:
        """One row per state; recall is NaN where no sample is above the limit."""
        frame = pd.DataFrame(
            {
                "state": np.asarray(states),
                "true": np.asarray(y_true),
                "pred": np.asarray(y_pred),
            }
        ).dropna(subset=["state"])
        frame["correct"] = frame["true"] == frame["pred"]
        positives = frame[frame["true"] == 1]
        grouped = frame.groupby("state")
        return pd.DataFrame(
            {
                "accuracy": grouped["correct"].mean(),
                "recall": positives.groupby("state")["correct"].mean(),
                "samples": grouped.size(),
            }
        )
