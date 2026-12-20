"""Typed, validated access to the YAML configuration file."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, TypeVar

import yaml

from fluoride.exceptions import ConfigError

OPTIMIZATION_METHODS = ("optuna", "random", "none")
ENSEMBLE_METHODS = ("soft_voting", "stacking")
FIGURE_GROUPS = ("exploration", "maps", "models", "trials", "comparison")
MODEL_PARAMS = {
    "random_forest": {"n_estimators", "min_samples_leaf", "criterion"},
    "adaboost": {"n_estimators", "max_depth", "learning_rate", "algorithm"},
    "neural_network": {
        "neurons",
        "layers",
        "growth",
        "dropout",
        "learning_rate",
        "batch_size",
        "epochs",
        "history_fraction",
    },
}

Section = TypeVar("Section")


@dataclass(frozen=True)
class PathsConfig:
    """Input and output locations, already resolved."""

    raw_files: tuple[Path, ...]
    country_shape: Path
    state_shape: Path
    legacy_csv: Path
    artifacts: Path
    rainfall_url: str
    rainfall_dir: Path | None
    calcisols_url: str


@dataclass(frozen=True)
class CleaningConfig:
    """Rules applied to the raw measurements."""

    drop_columns: tuple[str, ...]
    rename_columns: dict[str, str]
    zero_tokens: tuple[str, ...]
    latitude_range: tuple[float, float]
    longitude_range: tuple[float, float]
    ph_max: float
    fluoride_range: tuple[float, float]
    excluded_site_types: tuple[str, ...]


@dataclass(frozen=True)
class FeaturesConfig:
    """Model inputs and targets."""

    columns: tuple[str, ...]
    target_threshold: float
    secondary_threshold: float
    first_year: int
    nearest_cells: int


@dataclass(frozen=True)
class SplitConfig:
    """Train/test split and dimensionality reduction."""

    test_size: float
    seed: int
    pca_components: int


@dataclass(frozen=True)
class ModelConfig:
    """Settings of one base model."""

    enabled: bool
    cv_folds: int
    trials: int
    search_jobs: int
    params: dict[str, Any]
    search_space: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class ScoreWeights:
    """Weights of the combined score."""

    recall: float
    accuracy: float
    auc: float


@dataclass(frozen=True)
class OptimizationConfig:
    """How model parameters are chosen."""

    method: str
    weights: ScoreWeights


@dataclass(frozen=True)
class EnsembleConfig:
    """How the base models are combined."""

    enabled: bool
    method: str
    weights: dict[str, float]
    stacking_folds: int


@dataclass(frozen=True)
class FiguresConfig:
    """Which figure groups to draw."""

    groups: tuple[str, ...]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _check_keys(data: Any, expected: set[str], context: str) -> None:
    _require(isinstance(data, Mapping), f"'{context}' must be a mapping")
    unknown = sorted(set(data) - expected)
    missing = sorted(expected - set(data))
    _require(not unknown, f"Unknown key(s) in '{context}': {', '.join(unknown)}")
    _require(not missing, f"Missing key(s) in '{context}': {', '.join(missing)}")


def _build(cls: type[Section], data: Any, context: str) -> Section:
    """Create a section dataclass, rejecting unknown and missing keys."""
    _check_keys(data, {field.name for field in fields(cls)}, context)  # type: ignore[arg-type]
    values = {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in data.items()
    }
    return cls(**values)


@dataclass(frozen=True)
class ProjectConfig:
    """The whole configuration file."""

    paths: PathsConfig
    cleaning: CleaningConfig
    features: FeaturesConfig
    split: SplitConfig
    models: dict[str, ModelConfig]
    optimization: OptimizationConfig
    ensemble: EnsembleConfig
    figures: FiguresConfig

    @classmethod
    def load(cls, path: Path) -> "ProjectConfig":
        """Read and validate a configuration file.

        Args:
            path: The YAML file. Relative paths in it are resolved against its folder.

        Returns:
            The validated configuration.

        Raises:
            ConfigError: If the file is missing or any key or value is invalid.
        """
        try:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as error:
            raise ConfigError(f"Cannot read config file {path}: {error}") from error
        _check_keys(data, {field.name for field in fields(cls)}, "config")
        try:
            config = cls._parse(data, Path(path).resolve().parent)
            config.validate()
        except (TypeError, ValueError, KeyError) as error:
            raise ConfigError(f"Invalid value in {path}: {error}") from error
        return config

    @classmethod
    def _parse(cls, data: Mapping[str, Any], base: Path) -> "ProjectConfig":
        def resolve(value: str | Path) -> Path:
            return (base / value).resolve()

        paths = _build(PathsConfig, data["paths"], "paths")
        calcisols = paths.calcisols_url
        if not calcisols.startswith("http"):
            calcisols = str(resolve(calcisols))
        paths = replace(
            paths,
            raw_files=tuple(resolve(item) for item in paths.raw_files),
            country_shape=resolve(paths.country_shape),
            state_shape=resolve(paths.state_shape),
            legacy_csv=resolve(paths.legacy_csv),
            artifacts=resolve(paths.artifacts),
            rainfall_dir=(
                None if paths.rainfall_dir is None else resolve(paths.rainfall_dir)
            ),
            calcisols_url=calcisols,
        )
        _check_keys(data["models"], set(data["models"]) & set(MODEL_PARAMS), "models")
        optimization = data["optimization"]
        _check_keys(optimization, {"method", "weights"}, "optimization")
        return cls(
            paths=paths,
            cleaning=_build(CleaningConfig, data["cleaning"], "cleaning"),
            features=_build(FeaturesConfig, data["features"], "features"),
            split=_build(SplitConfig, data["split"], "split"),
            models={
                name: _build(ModelConfig, section, f"models.{name}")
                for name, section in data["models"].items()
            },
            optimization=OptimizationConfig(
                method=optimization["method"],
                weights=_build(
                    ScoreWeights, optimization["weights"], "optimization.weights"
                ),
            ),
            ensemble=_build(EnsembleConfig, data["ensemble"], "ensemble"),
            figures=_build(FiguresConfig, data["figures"], "figures"),
        )

    def with_overrides(
        self, method: str | None = None, ensemble: bool | None = None
    ) -> "ProjectConfig":
        """Return a copy with command-line choices applied and validated."""
        config = self
        if method is not None:
            config = replace(
                config, optimization=replace(config.optimization, method=method)
            )
        if ensemble is not None:
            config = replace(
                config, ensemble=replace(config.ensemble, enabled=ensemble)
            )
        config.validate()
        return config

    @property
    def enabled_models(self) -> list[str]:
        """Names of the base models that are switched on."""
        return [name for name, model in self.models.items() if model.enabled]

    def validate(self) -> None:
        """Check every value that can be checked before any work starts.

        Raises:
            ConfigError: Naming the first invalid setting.
        """
        _require(bool(self.paths.raw_files), "paths.raw_files is empty")
        for name in ("latitude_range", "longitude_range", "fluoride_range"):
            low, high = getattr(self.cleaning, name)
            _require(low < high, f"cleaning.{name}: low must be below high")
        _require(bool(self.features.columns), "features.columns is empty")
        _require(self.features.nearest_cells >= 0, "features.nearest_cells is negative")
        _require(
            0 < self.split.test_size < 1, "split.test_size must be between 0 and 1"
        )
        _require(
            1 <= self.split.pca_components <= len(self.features.columns),
            "split.pca_components must be between 1 and the number of feature columns",
        )
        for name, model in self.models.items():
            self._validate_model(name, model)
        _require(bool(self.enabled_models), "No model is enabled")
        self._validate_optimization()
        self._validate_ensemble()
        unknown = sorted(set(self.figures.groups) - set(FIGURE_GROUPS))
        _require(not unknown, f"Unknown figures.groups: {', '.join(unknown)}")

    def _validate_optimization(self) -> None:
        method = self.optimization.method
        _require(
            method in OPTIMIZATION_METHODS,
            f"optimization.method '{method}' is not one of {OPTIMIZATION_METHODS}",
        )
        weights = self.optimization.weights
        values = (weights.recall, weights.accuracy, weights.auc)
        _require(
            min(values) >= 0 and sum(values) > 0,
            "optimization.weights must be non-negative and not all zero",
        )

    def _validate_ensemble(self) -> None:
        ensemble = self.ensemble
        _require(
            ensemble.method in ENSEMBLE_METHODS,
            f"ensemble.method '{ensemble.method}' is not one of {ENSEMBLE_METHODS}",
        )
        _require(ensemble.stacking_folds >= 2, "ensemble.stacking_folds is below 2")
        if not ensemble.enabled:
            return
        _require(
            len(self.enabled_models) >= 2, "ensemble needs at least two enabled models"
        )
        weights = [ensemble.weights.get(name, -1.0) for name in self.enabled_models]
        _require(
            min(weights) >= 0 and sum(weights) > 0,
            "ensemble.weights needs a non-negative weight for every enabled model",
        )

    def _validate_model(self, name: str, model: ModelConfig) -> None:
        context = f"models.{name}"
        _require(model.trials >= 1, f"{context}.trials must be at least 1")
        _require(model.cv_folds >= 2, f"{context}.cv_folds must be at least 2")
        _require(model.search_jobs != 0, f"{context}.search_jobs cannot be 0")
        _check_keys(model.params, MODEL_PARAMS[name], f"{context}.params")
        for param, spec in model.search_space.items():
            where = f"{context}.search_space.{param}"
            _require(
                param in MODEL_PARAMS[name], f"{where} is not a parameter of {name}"
            )
            kind = spec.get("type")
            if kind == "categorical":
                _require(bool(spec.get("choices")), f"{where}.choices is empty")
            elif kind in ("int", "float"):
                _require(spec["low"] < spec["high"], f"{where}: low must be below high")
                _require(
                    not spec.get("log") or spec["low"] > 0,
                    f"{where}: low must be positive on a log scale",
                )
            else:
                raise ConfigError(f"{where}.type must be int, float or categorical")
