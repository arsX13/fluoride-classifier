"""Record trainings, scores and figures in a local MLflow database.

The files under ``artifacts`` stay the ones the program works with. A problem with
MLflow is logged once and never stops a command.
"""

import json
import logging
import os
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from fluoride.config import TrackingConfig
from fluoride.exceptions import MissingArtifactError

if TYPE_CHECKING:
    from mlflow import MlflowClient

logger = logging.getLogger(__name__)

NO_TELEMETRY = {"MLFLOW_DISABLE_TELEMETRY": "true"}
_PARENT_TAG = "mlflow.parentRunId"
_BATCH = 1000  # the most values MLflow accepts in one call
_TRIAL_SCORES = ("recall", "accuracy", "auc", "score")


def database_path(folder: Path) -> Path:
    """The SQLite file inside the tracking folder."""
    return folder / "mlflow.db"


def database_uri(folder: Path) -> str:
    """The database as MLflow wants it written."""
    return f"sqlite:///{database_path(folder).as_posix()}"


def runs_page(cfg: TrackingConfig, port: int) -> str:
    """The address of the experiment's list of runs on the local web page.

    Raises:
        MissingArtifactError: If nothing has been recorded.
    """
    from mlflow import MlflowClient

    experiment = None
    if database_path(cfg.folder).exists():
        client = MlflowClient(database_uri(cfg.folder))
        experiment = client.get_experiment_by_name(cfg.experiment)
    if experiment is None:
        raise MissingArtifactError(
            f"No runs of '{cfg.experiment}' are recorded in {cfg.folder}; "
            "run 'fluoride train' first"
        )
    # Without the workflow type, MLflow opens its page for chatbots.
    return (
        f"http://127.0.0.1:{port}/#/experiments/{experiment.experiment_id}"
        "/runs?workflowType=machine_learning"
    )


def _optional(method: Callable[..., None]) -> Callable[..., None]:
    """Skip the call when recording is off; switch it off when the call fails."""

    @wraps(method)
    def guarded(self: "RunRecorder", *args: Any) -> None:
        if not self.active:
            return
        try:
            method(self, *args)
        except Exception as error:  # MLflow's failures have no common base class
            self.active = False
            logger.warning("Not recording in MLflow any more: %s", error)

    return guarded


class RunRecorder:
    """Writes to one main run and one child run per model.

    The run ids are kept in ``index``, so later commands add to the same runs. A
    model of ``None`` means the main run.
    """

    def __init__(self, cfg: TrackingConfig, index: Path) -> None:
        self.cfg = cfg
        self.index = index
        self.active = cfg.enabled
        self._client: MlflowClient | None = None
        self._runs = self._read_index()

    @contextmanager
    def training(
        self,
        settings: Mapping[str, Any],
        names: Iterable[str],
        params: Mapping[str, Any],
    ) -> Iterator[None]:
        """Open a main run while the models in ``names`` are replaced."""
        # Even when recording is off: scores of the new models must not be added
        # to the runs of the old ones.
        self._runs["main"] = None
        for name in names:
            self._runs["models"].pop(name, None)
        self._save_index()
        self._start(None, time.strftime("train %Y-%m-%d %H:%M:%S"))
        self._log_settings(settings)
        self.params(None, params)
        with self._closing(None):
            yield

    @contextmanager
    def model(self, name: str) -> Iterator[None]:
        """Open the child run of one model."""
        self._start(name, name)
        with self._closing(name):
            yield

    @_optional
    def params(self, name: str | None, params: Mapping[str, Any]) -> None:
        """Record settings."""
        if run := self._run(name):
            for key, value in params.items():
                self._mlflow().log_param(run, key, value)

    @_optional
    def trials(self, name: str, trials: pd.DataFrame) -> None:
        """Record the scores of every search trial, as curves over the trials."""
        if trials.empty:
            return
        curves = {
            f"trial_{key}": trials[key].tolist()
            for key in _TRIAL_SCORES
            if key in trials
        }
        self._log_curves(name, curves)
        self._log_curves(name, {"best_trial_score": [trials["score"].max()]})

    @_optional
    def history(self, name: str, history: Mapping[str, Sequence[float]]) -> None:
        """Record a training history, as curves over the epochs."""
        self._log_curves(name, {f"epoch_{key}": v for key, v in history.items()})

    @_optional
    def scores(self, name: str, scores: Mapping[str, Any]) -> None:
        """Record the test scores; anything that is not a number is left out."""
        numbers = {k: [v] for k, v in scores.items() if isinstance(v, int | float)}
        self._log_curves(name, numbers)

    @_optional
    def files(self, name: str | None, paths: Iterable[Path], folder: str = "") -> None:
        """Copy the files that exist into the run."""
        if run := self._run(name):
            for path in paths:
                if path.exists():
                    self._mlflow().log_artifact(run, str(path), folder or None)

    @_optional
    def _log_settings(self, settings: Mapping[str, Any]) -> None:
        plain = json.loads(json.dumps(settings, default=str))
        self._mlflow().log_dict(self._runs["main"], plain, "config.yaml")

    @_optional
    def _start(self, name: str | None, title: str) -> None:
        client = self._mlflow()
        experiment = client.get_experiment_by_name(self.cfg.experiment)
        experiment_id = (
            experiment.experiment_id
            if experiment
            else client.create_experiment(
                self.cfg.experiment, (self.cfg.folder / "files").as_uri()
            )
        )
        tags = {} if name is None else {_PARENT_TAG: self._runs["main"]}
        run = client.create_run(experiment_id, tags=tags, run_name=title).info.run_id
        if name is None:
            self._runs["main"] = run
        else:
            self._runs["models"][name] = run
        self._save_index()

    @contextmanager
    def _closing(self, name: str | None) -> Iterator[None]:
        status = "FAILED"
        try:
            yield
            status = "FINISHED"
        except KeyboardInterrupt:
            status = "KILLED"
            raise
        finally:
            self._end(name, status)

    @_optional
    def _end(self, name: str | None, status: str) -> None:
        if run := self._run(name):
            self._mlflow().set_terminated(run, status)

    def _log_curves(self, name: str, curves: Mapping[str, Sequence[float]]) -> None:
        from mlflow.entities import Metric

        run = self._run(name)
        if not run:
            return
        now = int(time.time() * 1000)
        points = [
            Metric(key, float(value), now, step)
            for key, values in curves.items()
            for step, value in enumerate(values, start=1)
        ]
        for start in range(0, len(points), _BATCH):
            self._mlflow().log_batch(run, metrics=points[start : start + _BATCH])

    def _run(self, name: str | None) -> str | None:
        """The run to add to, or None if the training was not recorded."""
        return self._runs["main"] if name is None else self._runs["models"].get(name)

    def _read_index(self) -> dict[str, Any]:
        try:
            runs = json.loads(self.index.read_text(encoding="utf-8"))
            return {"main": runs["main"], "models": dict(runs["models"])}
        except (OSError, ValueError, KeyError, TypeError):  # absent or damaged
            return {"main": None, "models": {}}

    def _save_index(self) -> None:
        self.index.write_text(json.dumps(self._runs, indent=2), encoding="utf-8")

    def _mlflow(self) -> "MlflowClient":
        if self._client is None:
            os.environ.update(NO_TELEMETRY)
            # Creating the database reports every table; only problems matter here.
            for name in ("mlflow", "alembic"):
                logging.getLogger(name).setLevel(logging.WARNING)
            from mlflow import MlflowClient  # imported here because it is slow

            self.cfg.folder.mkdir(parents=True, exist_ok=True)
            self._client = MlflowClient(database_uri(self.cfg.folder))
        return self._client
