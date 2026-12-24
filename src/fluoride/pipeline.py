"""The stages of the program; each reads and writes files under ``artifacts``."""

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import asdict

import pandas as pd

from fluoride.artifacts import ArtifactStore
from fluoride.config import ProjectConfig
from fluoride.data.cleaning import DataCleaner
from fluoride.data.features import TARGET, FeatureBuilder
from fluoride.data.loader import GroundwaterLoader
from fluoride.data.splitting import DatasetSplitter, DataSplit
from fluoride.evaluation.comparison import BaselineComparison
from fluoride.evaluation.evaluator import EvaluationResult, ModelEvaluator
from fluoride.evaluation.state_scorer import StateScorer
from fluoride.exceptions import ConfigError, MissingArtifactError
from fluoride.geo.boundaries import IndiaBoundaries
from fluoride.geo.calcisols import CalcisolsMap
from fluoride.geo.download import Downloader
from fluoride.geo.rainfall import RainfallMaps
from fluoride.geo.raster import RasterMap
from fluoride.models.base import FluorideClassifier, PipelineClassifier
from fluoride.models.builder import build_model
from fluoride.models.ensemble import create_ensemble
from fluoride.optimization.base import create_optimizer
from fluoride.optimization.objective import CompositeScore
from fluoride.optimization.search_space import SearchSpace
from fluoride.plots.comparison import ComparisonPlotter
from fluoride.plots.exploration import ExplorationPlotter
from fluoride.plots.maps import MapPlotter
from fluoride.plots.model_results import ModelResultPlotter
from fluoride.plots.trials import TrialPlotter
from fluoride.tracking import RunRecorder

logger = logging.getLogger(__name__)

LAST_RAINFALL_YEAR = 2018
ENSEMBLE = "ensemble"


class Stage(ABC):
    """One step of the program."""

    def __init__(self, config: ProjectConfig, store: ArtifactStore) -> None:
        self.config = config
        self.store = store

    @abstractmethod
    def run(self) -> None:
        """Do the work of this stage."""

    def _features(self) -> pd.DataFrame:
        return pd.read_parquet(self.store.require(self.store.features, "features"))


class ModelStage(Stage, ABC):
    """A stage that works on the enabled models, or on only one of them."""

    def __init__(
        self, config: ProjectConfig, store: ArtifactStore, only: str | None = None
    ) -> None:
        super().__init__(config, store)
        if only is not None and only not in config.enabled_models:
            raise ConfigError(
                f"Model '{only}' is not enabled; "
                f"choose from {', '.join(config.enabled_models)}"
            )
        self.only = only
        self.recorder = RunRecorder(config.tracking, store.mlflow_runs)

    @property
    def names(self) -> list[str]:
        """The models this run is about."""
        return [self.only] if self.only else self.config.enabled_models

    @property
    def score(self) -> CompositeScore:
        """The combined score with the configured weights."""
        weights = self.config.optimization.weights
        return CompositeScore(weights.recall, weights.accuracy, weights.auc)

    def _split(self, features: pd.DataFrame) -> DataSplit:
        split = self.config.split
        return DatasetSplitter(
            self.config.features.columns, split.test_size, split.seed
        ).split(features)

    def _fingerprint(self, name: str, split: DataSplit) -> str:
        """Identifies the training rows and the model class or ensemble settings."""
        digest = hashlib.sha256(split.X_train.tobytes() + split.y_train.tobytes())
        if name == ENSEMBLE:
            ensemble = self.config.ensemble
            members = self.config.enabled_models
            settings: list[object] = [ensemble.method, members]
            if ensemble.method == "stacking":
                settings.append(ensemble.stacking_folds)
            else:
                settings.append([ensemble.weights[member] for member in members])
            digest.update(json.dumps(settings).encode())
        else:
            model = self.config.models[name]
            digest.update(model.estimator["_target_"].encode())
            if model.scaling != "standard":  # keeps older saved models valid
                digest.update(model.scaling.encode())
        return digest.hexdigest()

    def _load(self, name: str, split: DataSplit) -> FluorideClassifier:
        model = FluorideClassifier.load(
            self.store.model(name), self.config.features.columns
        )
        if model.fingerprint != self._fingerprint(name, split):
            raise MissingArtifactError(
                f"The data, split or settings changed since '{name}' was trained; "
                "run 'fluoride train' again"
            )
        return model


class CleanStage(Stage):
    """Raw workbooks to clean measurements."""

    def run(self) -> None:
        """Write the clean table and the row counts."""
        cleaning = self.config.cleaning
        raw = GroundwaterLoader(
            self.config.paths.raw_files,
            cleaning.rename_columns,
            cleaning.drop_columns,
        ).load()
        clean, report = DataCleaner.from_config(cleaning).clean(raw)
        clean.to_parquet(self.store.clean_data)
        report.to_frame().to_csv(self.store.cleaning_report, index=False)


class MapStage(Stage):
    """Precipitation and Calcisols maps."""

    def run(self) -> None:
        """Build every map that does not exist yet."""
        paths = self.config.paths
        years = range(self.config.features.first_year - 1, LAST_RAINFALL_YEAR + 1)
        yearly = RainfallMaps(
            paths.rainfall_url, paths.rainfall_dir, self.store, Downloader()
        ).build(years)
        RasterMap.mean([RasterMap.read(path) for path in yearly.values()]).write(
            self.store.map("rainfall_average")
        )
        CalcisolsMap(paths.calcisols_url, self.store).build()


class FeatureStage(Stage):
    """Clean measurements plus map values."""

    def run(self) -> None:
        """Write the model-ready table and the dropped-row counts."""
        clean = pd.read_parquet(self.store.require(self.store.clean_data, "clean"))
        first = self.config.features.first_year
        needed = {
            int(year) - 1
            for year in clean["year"].unique()
            if first <= year <= LAST_RAINFALL_YEAR + 1
        }
        rainfall = {
            year: self.store.require(self.store.map(f"precipitation_{year}"), "maps")
            for year in sorted(needed)
        }
        calcisols = self.store.require(self.store.map("calcisols"), "maps")
        builder = FeatureBuilder(self.config.features, rainfall, calcisols)
        features, dropped = builder.build(clean)
        features.to_parquet(self.store.features)
        report = {**dropped, "kept": len(features)}
        pd.DataFrame(report.items(), columns=["reason", "rows"]).to_csv(
            self.store.feature_report, index=False
        )
        logger.info("Features: %s", report)


class TrainStage(ModelStage):
    """Choose parameters, fit the models and build the ensemble."""

    def run(self) -> None:
        """Train using the training rows only."""
        split = self._split(self._features())
        # Whatever was built from the old models is out of date from here on.
        self.store.model(ENSEMBLE).unlink(missing_ok=True)
        self.store.result(ENSEMBLE).unlink(missing_ok=True)
        self.store.comparison.unlink(missing_ok=True)
        sizes = {"train_rows": len(split.y_train), "test_rows": len(split.y_test)}
        with self.recorder.training(
            asdict(self.config), [*self.names, ENSEMBLE], self._settings() | sizes
        ):
            reports = [self.store.cleaning_report, self.store.feature_report]
            self.recorder.files(None, reports, "data")
            for name in self.names:
                with self.recorder.model(name):
                    self._train(name, split)
            if self.config.ensemble.enabled:
                self._build_ensemble(split)

    def _settings(self) -> dict[str, object]:
        """The settings that are worth comparing between runs."""
        return {
            "features": ", ".join(self.config.features.columns),
            "optimization": self.config.optimization.method,
            **asdict(self.config.split),
            **{
                f"weight_{key}": value
                for key, value in asdict(self.config.optimization.weights).items()
            },
        }

    def _train(self, name: str, split: DataSplit) -> None:
        settings = self.config.models[name]
        method = self.config.optimization.method
        seed = self.config.split.seed
        self.store.trials(name).unlink(missing_ok=True)
        self.store.result(name).unlink(missing_ok=True)
        model = build_model(
            name,
            settings.estimator,
            self.config.split.pca_components,
            seed,
            settings.scaling,
        )
        optimizer = create_optimizer(method, self.score, settings, seed)
        result = optimizer.optimize(
            model,
            SearchSpace.from_config(settings.search_space),
            split.X_train,
            split.y_train,
            self.store.trials(name),
        )
        logger.info("%s parameters: %s", name, result.best_params or "as configured")
        final = model.with_params(result.best_params)
        final.fit(split.X_train, split.y_train, split.feature_names)
        final.fingerprint = self._fingerprint(name, split)
        final.save(self.store.model(name))
        self.recorder.params(name, final.params | {"scaling": final.scaling})
        self.recorder.trials(name, result.trials)
        self.recorder.history(name, final.history or {})
        self.recorder.files(name, [self.store.trials(name)], "trials")
        self.recorder.files(name, [self.store.model(name)], "model")

    def _build_ensemble(self, split: DataSplit) -> None:
        members = []
        for name in self.config.enabled_models:
            try:
                member = self._load(name, split)
            except MissingArtifactError as error:
                logger.warning("Ensemble not built: %s", error)
                return
            assert isinstance(member, PipelineClassifier)
            members.append(member)
        settings = self.config.ensemble
        with self.recorder.model(ENSEMBLE):
            ensemble = create_ensemble(settings, members, self.config.split.seed)
            ensemble.fit(split.X_train, split.y_train, split.feature_names)
            ensemble.fingerprint = self._fingerprint(ENSEMBLE, split)
            ensemble.save(self.store.model(ENSEMBLE))
            self.recorder.params(ENSEMBLE, asdict(settings))
            self.recorder.files(ENSEMBLE, [self.store.model(ENSEMBLE)], "model")


class EvaluateStage(ModelStage):
    """Score the saved models on the test rows."""

    def run(self) -> None:
        """Write one JSON per model and the comparison table."""
        split = self._split(self._features())
        names = list(self.names)
        if self.only is None:
            if self.config.ensemble.enabled:
                names.append(ENSEMBLE)
            else:
                self.store.result(ENSEMBLE).unlink(missing_ok=True)
        evaluator = ModelEvaluator(self.score)
        results = []
        for name in names:
            result = evaluator.evaluate(
                self._load(name, split), split.X_test, split.y_test
            )
            self.store.result(name).write_text(
                json.dumps(result.to_dict(), indent=2), encoding="utf-8"
            )
            logger.info(
                "%s: recall %.3f accuracy %.3f AUC %.3f combined %.3f",
                name,
                result.recall,
                result.accuracy,
                result.auc,
                result.score,
            )
            results.append(result)
            (true_neg, false_pos), (false_neg, true_pos) = result.confusion
            counts = {
                "true_negatives": true_neg,
                "false_positives": false_pos,
                "false_negatives": false_neg,
                "true_positives": true_pos,
            }
            self.recorder.scores(name, result.to_dict() | counts)
            self.recorder.files(name, [self.store.result(name)], "scores")
        if self.only is None:
            BaselineComparison().table(results).to_csv(
                self.store.comparison, index=False
            )
            self.recorder.files(None, [self.store.comparison])


class PlotStage(ModelStage):
    """Draw the figure groups."""

    def __init__(
        self,
        config: ProjectConfig,
        store: ArtifactStore,
        group: str | None = None,
        only: str | None = None,
    ) -> None:
        super().__init__(config, store, only)
        self.groups = [group] if group else list(config.figures.groups)

    def run(self) -> None:
        """Draw every requested group."""
        features = self._features()
        draw = {
            "exploration": self._exploration,
            "maps": self._maps,
            "models": self._models,
            "trials": self._trials,
            "comparison": self._comparison,
        }
        for group in self.groups:
            logger.info("Drawing %s figures", group)
            draw[group](features)

    def _boundaries(self) -> IndiaBoundaries:
        paths = self.config.paths
        return IndiaBoundaries(paths.country_shape, paths.state_shape)

    def _exploration(self, features: pd.DataFrame) -> None:
        paths = ExplorationPlotter(self.store).plot(
            features, self.config.features.columns
        )
        self.recorder.files(None, paths, "figures/exploration")

    def _maps(self, features: pd.DataFrame) -> None:
        paths = MapPlotter(
            self.store,
            self._boundaries(),
            self.store.require(self.store.map("rainfall_average"), "maps"),
            self.store.require(self.store.map("calcisols"), "maps"),
        ).plot(features)
        self.recorder.files(None, paths, "figures/maps")

    def _models(self, features: pd.DataFrame) -> None:
        split = self._split(features)
        boundaries = self._boundaries()
        states = boundaries.assign_states(features)
        everything = features[list(split.feature_names)].to_numpy(dtype="float32")
        plotter = ModelResultPlotter(self.store, self.score)
        for name in self.names:
            model = self._load(name, split)
            assert isinstance(model, PipelineClassifier)
            scores = StateScorer().score(
                states, features[TARGET], model.predict(everything)
            )
            paths = plotter.plot(model, split, scores, boundaries)
            self.recorder.files(name, paths, "figures")

    def _trials(self, features: pd.DataFrame) -> None:
        plotter = TrialPlotter(self.store)
        for name in self.names:
            path = self.store.trials(name)
            trials = pd.read_csv(path) if path.exists() else pd.DataFrame()
            self.recorder.files(name, plotter.plot(name, trials), "figures")

    def _result(self, name: str) -> EvaluationResult:
        path = self.store.require(self.store.result(name), "evaluate")
        return EvaluationResult(**json.loads(path.read_text(encoding="utf-8")))

    def _comparison(self, features: pd.DataFrame) -> None:
        results = [self._result(name) for name in self.names]
        with_ensemble = self.config.ensemble.enabled and self.only is None
        ensemble = self._result(ENSEMBLE) if with_ensemble else None
        paths = ComparisonPlotter(self.store).plot(results, ensemble)
        self.recorder.files(None, paths, "figures/comparison")
