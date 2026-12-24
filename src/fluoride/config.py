"""Typed, validated access to the YAML configuration file."""

import re
from collections.abc import Mapping, Sequence, Set
from dataclasses import MISSING, dataclass, fields, replace
from pathlib import Path
from typing import Any, TypeVar

from hydra import compose, initialize_config_dir
from hydra.errors import HydraException
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from yaml import YAMLError

from fluoride.exceptions import ConfigError, one_line

OPTIMIZATION_METHODS = ("optuna", "random", "none")
SCALING_METHODS = ("standard", "quantile")
ENSEMBLE_METHODS = ("soft_voting", "stacking")
FIGURE_GROUPS = ("exploration", "maps", "models", "trials", "comparison")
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
    estimator: dict[str, Any]
    search_space: dict[str, dict[str, Any]]
    scaling: str = "standard"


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


@dataclass(frozen=True)
class TrackingConfig:
    """Where runs are recorded with MLflow."""

    enabled: bool
    experiment: str
    folder: Path


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _check_keys(
    data: Any, expected: set[str], context: str, optional: Set[str] = frozenset()
) -> None:
    _require(isinstance(data, Mapping), f"'{context}' must be a mapping")
    unknown = sorted(set(data) - expected)
    missing = sorted(expected - optional - set(data))
    _require(not unknown, f"Unknown key(s) in '{context}': {', '.join(unknown)}")
    _require(not missing, f"Missing key(s) in '{context}': {', '.join(missing)}")


def _build(cls: type[Section], data: Any, context: str) -> Section:
    """Create a section dataclass, rejecting unknown and missing keys."""
    settings = fields(cls)  # type: ignore[arg-type]
    optional = {field.name for field in settings if field.default is not MISSING}
    _check_keys(data, {field.name for field in settings}, context, optional)
    values = {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in data.items()
    }
    return cls(**values)


def _compose(path: Path, overrides: Sequence[str]) -> Any:
    """Let Hydra read the file, its ``defaults`` and the overrides."""
    if not path.is_file() or path.suffix != ".yaml":
        raise ConfigError(f"Config file {path} is missing or is not a .yaml file")
    try:
        with initialize_config_dir(config_dir=str(path.parent), version_base="1.3"):
            config = compose(config_name=path.stem, overrides=list(overrides))
        return OmegaConf.to_container(config, resolve=True)
    except (HydraException, OmegaConfBaseException, YAMLError, OSError) as error:
        raise ConfigError(f"Cannot read config {path}: {one_line(error)}") from error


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
    tracking: TrackingConfig

    @classmethod
    def load(cls, path: Path, overrides: Sequence[str] = ()) -> "ProjectConfig":
        """Read and validate a configuration file.

        Args:
            path: The YAML file. Relative paths in it are resolved against its folder.
            overrides: Changes in Hydra's notation, such as ``split.seed=7``.

        Returns:
            The validated configuration.

        Raises:
            ConfigError: If the file is missing or any key or value is invalid.
        """
        data = _compose(Path(path).resolve(), overrides)
        _check_keys(data, {field.name for field in fields(cls)}, "config")
        try:
            config = cls._parse(data, Path(path).resolve().parent)
            config.validate()
        except (AttributeError, TypeError, ValueError, KeyError) as error:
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
        tracking = _build(TrackingConfig, data["tracking"], "tracking")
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
            tracking=replace(tracking, folder=resolve(tracking.folder)),
        )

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
        _require(bool(self.tracking.experiment), "tracking.experiment is empty")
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
        _require(
            model.scaling in SCALING_METHODS,
            f"{context}.scaling '{model.scaling}' is not one of {SCALING_METHODS}",
        )
        _require(
            re.fullmatch(r"\w+", name) is not None and name != "ensemble",
            f"models: '{name}' cannot be a model name; use letters, digits and _, "
            "but not 'ensemble'",
        )
        _require(
            isinstance(model.estimator, dict) and "_target_" in model.estimator,
            f"{context}.estimator needs a _target_, the class to create",
        )
        for param, spec in model.search_space.items():
            where = f"{context}.search_space.{param}"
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
