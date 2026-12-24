"""A Keras multi-layer network that behaves like a scikit-learn estimator."""

import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

SCHEDULES = ("constant", "cosine")


def _check_schedule(schedule: str) -> None:
    if schedule not in SCHEDULES:
        raise ValueError(
            f"learning_rate_schedule '{schedule}' is not one of {SCHEDULES}"
        )


class KerasMlpClassifier(ClassifierMixin, BaseEstimator):
    """Binary classifier with batch normalisation and dropout.

    Layer ``i`` has ``int(neurons * (i + 1) * growth)`` units. When
    ``history_fraction`` is above 0, that share of the training rows is held out
    to record a validation curve. With the ``cosine`` schedule the learning rate
    falls smoothly to 0 over the epochs, which allows a higher rate and fewer epochs.
    """

    def __init__(
        self,
        neurons: int = 128,
        layers: int = 3,
        growth: float = 0.25,
        dropout: float = 0.1,
        learning_rate: float = 1e-4,
        batch_size: int = 512,
        epochs: int = 300,
        history_fraction: float = 0.0,
        seed: int = 42,
        learning_rate_schedule: str = "constant",
    ) -> None:
        _check_schedule(learning_rate_schedule)  # before any long search starts
        self.neurons = neurons
        self.layers = layers
        self.growth = growth
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.history_fraction = history_fraction
        self.seed = seed
        self.learning_rate_schedule = learning_rate_schedule

    def layer_sizes(self) -> list[int]:
        """Units of each hidden layer."""
        return [
            max(1, int(self.neurons * (i + 1) * self.growth))
            for i in range(self.layers)
        ]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KerasMlpClassifier":
        """Train the network with class weights balanced on ``y``."""
        import keras  # imported here because TensorFlow is slow to load

        _check_schedule(self.learning_rate_schedule)  # a search may have changed it
        keras.utils.set_random_seed(self.seed)
        self.classes_ = np.unique(y)
        targets = (y == self.classes_[-1]).astype("float32")
        weights = compute_class_weight("balanced", classes=self.classes_, y=y)
        validation = None
        if self.history_fraction > 0:
            X, X_val, targets, y_val = train_test_split(
                X,
                targets,
                test_size=self.history_fraction,
                stratify=targets,
                random_state=self.seed,
            )
            validation = (X_val, y_val)
        self.model_ = self._build(X.shape[1], rows=len(X))
        history = self.model_.fit(
            X,
            targets,
            batch_size=int(self.batch_size),
            epochs=int(self.epochs),
            validation_data=validation,
            class_weight=dict(enumerate(weights)),
            verbose=0,
        )
        self.history_ = {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        }
        return self

    def _build(self, inputs: int, rows: int) -> Any:
        import keras

        rate: Any = self.learning_rate
        if self.learning_rate_schedule == "cosine":
            steps = int(self.epochs) * math.ceil(rows / int(self.batch_size))
            rate = keras.optimizers.schedules.CosineDecay(rate, steps)

        model = keras.Sequential([keras.Input(shape=(inputs,))])
        for units in self.layer_sizes():
            initializer = keras.initializers.GlorotNormal(seed=self.seed)
            model.add(
                keras.layers.Dense(
                    units, activation="relu", kernel_initializer=initializer
                )
            )
            model.add(keras.layers.BatchNormalization())
            model.add(keras.layers.Dropout(self.dropout))
        model.add(
            keras.layers.Dense(
                1, activation="sigmoid", kernel_initializer="random_uniform"
            )
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=rate),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probabilities of both classes."""
        positive = self.model_.predict(X, batch_size=4096, verbose=0).ravel()
        return np.column_stack([1 - positive, positive])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """The more probable class."""
        return self.classes_[(self.predict_proba(X)[:, 1] > 0.5).astype(int)]

    def __getstate__(self) -> dict[str, Any]:
        state = dict(super().__getstate__())
        if "model_" in state:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.keras"
                state.pop("model_").save(path)
                state["keras_bytes"] = path.read_bytes()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        data = state.pop("keras_bytes", None)
        # Networks saved before this was a setting had a constant rate.
        state.setdefault("learning_rate_schedule", "constant")
        super().__setstate__(state)
        if data is not None:
            import keras

            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.keras"
                path.write_bytes(data)
                self.model_ = keras.models.load_model(path)
