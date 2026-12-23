import json

import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient

from conftest import DEFAULT_CONFIG
from fluoride import cli
from fluoride.artifacts import ArtifactStore
from fluoride.cli import main
from fluoride.config import ProjectConfig, TrackingConfig
from fluoride.tracking import RunRecorder, database_uri

TRIALS = pd.DataFrame({"depth": [1, 2], "recall": [0.5, 0.6], "score": [0.7, 0.8]})
SETTINGS = {"split": {"seed": 42}}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """One database for all tests, as creating it takes seconds."""
    return tmp_path_factory.mktemp("with space") / "tracking"


@pytest.fixture
def cfg(folder, request):
    return TrackingConfig(True, request.node.name, folder)


def runs(cfg):
    client = MlflowClient(database_uri(cfg.folder))
    experiment = client.get_experiment_by_name(cfg.experiment)
    found = client.search_runs([experiment.experiment_id]) if experiment else []
    return client, {run.info.run_name: run for run in found}


def test_records_a_training(cfg, tmp_path):
    index = tmp_path / "runs.json"
    recorder = RunRecorder(cfg, index)
    with recorder.training(SETTINGS, ["forest"], {"train_rows": 5}):
        with recorder.model("forest"):
            recorder.params("forest", {"depth": 2, "text": None})
            recorder.trials("forest", TRIALS)
            recorder.history("forest", {"loss": [0.1] * 1500})
    # A later command adds to the same run.
    later = RunRecorder(cfg, index)
    later.scores("forest", {"recall": 0.7, "name": "forest", "score": None})
    note = tmp_path / "note.txt"
    note.write_text("x")
    later.files("forest", [note, tmp_path / "absent"], "figures")
    later.files(None, [note])

    client, found = runs(cfg)
    child = found.pop("forest")
    (parent,) = found.values()
    assert child.data.tags["mlflow.parentRunId"] == parent.info.run_id
    assert {child.info.status, parent.info.status} == {"FINISHED"}
    assert child.data.params["depth"] == "2"
    assert child.data.metrics["recall"] == 0.7
    assert child.data.metrics["best_trial_score"] == 0.8
    history = client.get_metric_history(child.info.run_id, "trial_recall")
    assert [(m.step, m.value) for m in history] == [(1, 0.5), (2, 0.6)]
    assert len(client.get_metric_history(child.info.run_id, "epoch_loss")) == 1500
    assert parent.data.params["train_rows"] == "5"
    files = {f.path for f in client.list_artifacts(parent.info.run_id)}
    assert files == {"config.yaml", "note.txt"}
    figures = client.list_artifacts(child.info.run_id, "figures")
    assert [f.path for f in figures] == ["figures/note.txt"]


@pytest.mark.parametrize(
    "error, status", [(ValueError, "FAILED"), (KeyboardInterrupt, "KILLED")]
)
def test_stopped_training_is_marked(cfg, tmp_path, error, status):
    recorder = RunRecorder(cfg, tmp_path / "runs.json")
    with pytest.raises(error):
        with recorder.training(SETTINGS, ["forest"], {}), recorder.model("forest"):
            raise error
    assert {run.info.status for run in runs(cfg)[1].values()} == {status}


@pytest.mark.parametrize("enabled", [False, True])
def test_scores_never_go_to_the_run_of_an_older_model(
    cfg, tmp_path, monkeypatch, caplog, enabled
):
    index = tmp_path / "runs.json"
    old = {"main": "old", "models": {"forest": "old", "boost": "kept"}}
    index.write_text(json.dumps(old))

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(MlflowClient, "create_run", broken)
    recorder = RunRecorder(TrackingConfig(enabled, "broken", cfg.folder), index)
    with recorder.training(SETTINGS, ["forest"], {}), recorder.model("forest"):
        recorder.params("forest", {"depth": 2})
    recorder.scores("forest", {"recall": 1.0})
    assert json.loads(index.read_text()) == {"main": None, "models": {"boost": "kept"}}
    # One warning, however many calls follow; none when switched off.
    warnings = [r for r in caplog.records if "disk full" in r.getMessage()]
    assert len(warnings) == int(enabled)


def test_disabled_writes_nothing(tmp_path):
    recorder = RunRecorder(
        TrackingConfig(False, "x", tmp_path / "t"), tmp_path / "runs.json"
    )
    with recorder.training(SETTINGS, ["forest"], {}), recorder.model("forest"):
        recorder.trials("forest", TRIALS)
    assert not (tmp_path / "t").exists()


def test_default_config():
    tracking = ProjectConfig.load(DEFAULT_CONFIG).tracking
    assert tracking.enabled
    assert tracking.folder == DEFAULT_CONFIG.parents[1] / "tracking"


def test_pipeline_records_every_stage(tiny_config):
    common = ["tracking.enabled=true", "--config", str(tiny_config)]
    fast = ["models.neural_network.enabled=false", *common]
    for command in ("clean", "maps", "features", "train"):
        assert main([command, *fast]) == 0
    assert main(["evaluate", *fast]) == 0
    for group in ("comparison", "trials"):
        assert main(["plot", "--group", group, *fast]) == 0
    cfg = ProjectConfig.load(tiny_config).tracking
    client, found = runs(cfg)
    assert len(found) == 4
    for name in ("random_forest", "adaboost", "ensemble"):
        scores = json.loads(
            ArtifactStore(tiny_config.parent / "artifacts").result(name).read_text()
        )
        run = found.pop(name)
        assert run.data.metrics["recall"] == pytest.approx(scores["recall"])
        assert run.data.metrics["false_negatives"] == scores["confusion"][1][0]
        files = {f.path for f in client.list_artifacts(run.info.run_id)}
        assert {"model", "scores"} <= files
        assert ("figures" in files) == (name != "ensemble")
    assert found
    (parent,) = found.values()
    files = {f.path for f in client.list_artifacts(parent.info.run_id)}
    assert files == {"config.yaml", "comparison.csv", "data", "figures"}
    assert mlflow.active_run() is None


def test_ui_command(tiny_config, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        cli.subprocess, "call", lambda args, **kw: calls.append((args, kw)) or 0
    )
    config = ["--config", str(tiny_config)]
    assert main(["ui", *config]) == 1  # nothing recorded yet
    assert "fluoride train" in capsys.readouterr().err
    folder = tiny_config.parent / "tracking"
    recorder = RunRecorder(
        TrackingConfig(True, "fluoride", folder), tiny_config.parent / "runs.json"
    )
    with recorder.training(SETTINGS, [], {}):
        pass
    assert main(["ui", "--port", "5055", *config]) == 0
    ((args, options),) = calls
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("--port") + 1] == "5055"
    assert args[args.index("--backend-store-uri") + 1] == database_uri(folder)
    assert options["env"]["MLFLOW_DISABLE_TELEMETRY"] == "true"
    # MLflow's start page is about chatbots; the link must lead to the runs.
    page = "http://127.0.0.1:5055/#/experiments/1/runs?workflowType=machine_learning"
    assert page in capsys.readouterr().out
    assert main(["ui", "tracking.experiment=other", *config]) == 1


@pytest.mark.parametrize("content", ["", "{", "[]", '{"main": null}'])
def test_damaged_index_is_ignored(cfg, tmp_path, content):
    index = tmp_path / "runs.json"
    index.write_text(content)
    recorder = RunRecorder(cfg, index)
    recorder.scores("forest", {"recall": 1.0})
    with recorder.training(SETTINGS, ["forest"], {}), recorder.model("forest"):
        pass
    assert "forest" in json.loads(index.read_text())["models"]
