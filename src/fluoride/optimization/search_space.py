"""Parameter ranges, usable by both search methods."""

from typing import Any

import numpy as np
import optuna
from scipy import stats


class LogInt:
    """Integers from ``low`` to ``high``, uniform on a log scale."""

    def __init__(self, low: int, high: int) -> None:
        self.low = low
        self.high = high

    def rvs(self, random_state: Any = None, size: Any = None) -> Any:
        """Draw values, in the way ``RandomizedSearchCV`` asks for them."""
        draw = stats.loguniform(self.low, self.high + 1).rvs(
            size=size, random_state=random_state
        )
        values = np.clip(np.floor(draw), self.low, self.high).astype(int)
        return int(values) if size is None else values


class SearchSpace:
    """The ranges of one model, as written in the configuration."""

    def __init__(self, spec: dict[str, dict[str, Any]]) -> None:
        self.spec = spec

    @classmethod
    def from_config(cls, spec: dict[str, dict[str, Any]]) -> "SearchSpace":
        """Build from a ``search_space`` section."""
        return cls(spec)

    @property
    def names(self) -> list[str]:
        """Searched parameter names."""
        return list(self.spec)

    def suggest(self, trial: optuna.Trial) -> dict[str, Any]:
        """Let an Optuna trial pick a value for every parameter."""
        values = {}
        for name, rule in self.spec.items():
            if rule["type"] == "categorical":
                values[name] = trial.suggest_categorical(name, rule["choices"])
                continue
            suggest = (
                trial.suggest_int if rule["type"] == "int" else trial.suggest_float
            )
            values[name] = suggest(
                name, rule["low"], rule["high"], log=rule.get("log", False)
            )
        return values

    def distributions(self) -> dict[str, Any]:
        """The same ranges for ``RandomizedSearchCV``."""
        result: dict[str, Any] = {}
        for name, rule in self.spec.items():
            if rule["type"] == "categorical":
                result[name] = list(rule["choices"])
                continue
            low, high, log = rule["low"], rule["high"], rule.get("log", False)
            if rule["type"] == "int":
                result[name] = (
                    LogInt(low, high) if log else stats.randint(low, high + 1)
                )
            elif log:
                result[name] = stats.loguniform(low, high)
            else:
                result[name] = stats.uniform(low, high - low)
        return result
