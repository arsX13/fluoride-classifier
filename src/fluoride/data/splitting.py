"""Divide the features into a training and a test set."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from fluoride.data.features import TARGET
from fluoride.exceptions import DataFormatError


@dataclass(frozen=True)
class DataSplit:
    """Arrays of one split; ``test_index`` points back into the features table."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    test_index: pd.Index
    feature_names: tuple[str, ...]


class DatasetSplitter:
    """Makes the same random split every time for the same seed."""

    def __init__(self, columns: Sequence[str], test_size: float, seed: int) -> None:
        self.columns = tuple(columns)
        self.test_size = test_size
        self.seed = seed

    def split(self, frame: pd.DataFrame) -> DataSplit:
        """Split the rows of ``frame``.

        Raises:
            DataFormatError: If a feature or the target column is absent.
        """
        missing = [c for c in (*self.columns, TARGET) if c not in frame]
        if missing:
            raise DataFormatError(f"Features lack column(s): {', '.join(missing)}")
        X = frame[list(self.columns)].to_numpy(dtype="float32")
        y = frame[TARGET].to_numpy(dtype=int)
        X_train, X_test, y_train, y_test, _, test_index = train_test_split(
            X, y, frame.index, test_size=self.test_size, random_state=self.seed
        )
        return DataSplit(X_train, X_test, y_train, y_test, test_index, self.columns)
