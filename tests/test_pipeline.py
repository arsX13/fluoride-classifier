import json

import pandas as pd
import pytest

from fluoride import pipeline
from fluoride.artifacts import ArtifactStore
from fluoride.cli import main


def artifacts(config):
    return config.parent / "artifacts"


def prepare(config):
    for command in ("clean", "maps", "features"):
        assert main([command, "--config", str(config)]) == 0


def test_full_run(tiny_config):
    assert main(["run", "--config", str(tiny_config)]) == 0
    art = artifacts(tiny_config)
    for expected in (
        "data/cleaning_report.csv",
        "data/feature_report.csv",
        "maps/rainfall_average.tif",
        "models/ensemble/model.joblib",
        "results/comparison.csv",
        "results/random_forest_trials.csv",
        "figures/comparison/model_comparison.png",
        "figures/trials/random_forest_parameters.png",
        "figures/models/neural_network_history.png",
        "figures/maps/high_fluoride_by_year.png",
        "figures/exploration/pair_plot.png",
    ):
        assert (art / expected).exists(), expected
    table = pd.read_csv(art / "results/comparison.csv")
    assert "ensemble" in table.model.tolist()


def test_search_sees_only_training_rows(tiny_config, monkeypatch):
    prepare(tiny_config)
    seen = []
    original = pipeline.create_optimizer

    def spy(*args):
        optimizer = original(*args)
        optimize = optimizer.optimize

        def record(model, space, X, y, path):
            seen.append(len(X))
            return optimize(model, space, X, y, path)

        optimizer.optimize = record
        return optimizer

    monkeypatch.setattr(pipeline, "create_optimizer", spy)
    assert main(["train", "--optimize", "none", "--config", str(tiny_config)]) == 0
    rows = len(pd.read_parquet(artifacts(tiny_config) / "data/features.parquet"))
    assert seen and all(count == int(rows * 0.7) for count in seen)


def test_none_and_no_ensemble(tiny_config):
    prepare(tiny_config)
    stale = ArtifactStore(artifacts(tiny_config))
    stale.model("ensemble").write_bytes(b"old")
    stale.trials("adaboost").write_text("old")
    flags = ["--optimize", "none", "--no-ensemble", "--config", str(tiny_config)]
    assert main(["train", *flags]) == 0
    assert not stale.model("ensemble").exists()
    assert not stale.trials("adaboost").exists()
    assert main(["evaluate", "--no-ensemble", "--config", str(tiny_config)]) == 0
    assert not stale.result("ensemble").exists()


def test_retraining_one_model_rebuilds_the_ensemble(tiny_config):
    prepare(tiny_config)
    common = ["--optimize", "none", "--config", str(tiny_config)]
    assert main(["train", *common]) == 0
    assert main(["evaluate", "--config", str(tiny_config)]) == 0
    assert main(["train", "--model", "adaboost", *common]) == 0
    store = ArtifactStore(artifacts(tiny_config))
    assert store.model("ensemble").exists()
    assert not store.result("adaboost").exists()  # stale scores are removed
    one = ["evaluate", "--model", "adaboost", "--config", str(tiny_config)]
    assert main(one) == 0
    assert json.loads(store.result("adaboost").read_text())["name"] == "adaboost"


@pytest.mark.parametrize(
    "command, wanted",
    [
        ("features", "fluoride clean"),
        ("train", "fluoride features"),
        ("evaluate", "fluoride features"),
    ],
)
def test_missing_stage_is_one_line(tiny_config, capsys, command, wanted):
    assert main([command, "--config", str(tiny_config)]) == 1
    err = capsys.readouterr().err
    assert wanted in err and "Traceback" not in err


def test_bad_config_is_one_line(tmp_path, capsys):
    assert main(["clean", "--config", str(tmp_path / "no.yaml")]) == 1
    assert "no.yaml" in capsys.readouterr().err


def test_locked_output_is_one_line(tiny_config, capsys, monkeypatch):
    def locked(self):
        raise PermissionError(13, "locked", "clean.parquet")

    monkeypatch.setattr(pipeline.CleanStage, "run", locked)
    assert main(["clean", "--config", str(tiny_config)]) == 1
    assert "clean.parquet" in capsys.readouterr().err


FAST = ["--optimize", "none"]


def train(config, *extra):
    assert main(["train", *FAST, *extra, "--config", str(config)]) == 0


def test_changed_features_are_refused(tiny_config, capsys):
    prepare(tiny_config)
    train(tiny_config)
    path = artifacts(tiny_config) / "data/features.parquet"
    pd.read_parquet(path).iloc[1:].to_parquet(path)
    assert main(["evaluate", "--config", str(tiny_config)]) == 1
    assert "fluoride train" in capsys.readouterr().err


def test_changed_ensemble_settings_are_refused(tiny_config, capsys):
    prepare(tiny_config)
    train(tiny_config)
    text = tiny_config.read_text(encoding="utf-8")
    tiny_config.write_text(text.replace("soft_voting", "stacking"), encoding="utf-8")
    assert main(["evaluate", "--config", str(tiny_config)]) == 1
    assert "fluoride train" in capsys.readouterr().err


def test_ensemble_is_not_built_from_outdated_members(tiny_config):
    prepare(tiny_config)
    train(tiny_config)
    path = artifacts(tiny_config) / "data/features.parquet"
    pd.read_parquet(path).iloc[1:].to_parquet(path)
    train(tiny_config, "--model", "adaboost")
    assert not ArtifactStore(artifacts(tiny_config)).model("ensemble").exists()


def test_training_removes_the_old_comparison(tiny_config):
    prepare(tiny_config)
    store = ArtifactStore(artifacts(tiny_config))
    store.comparison.write_text("old")
    train(tiny_config)
    assert not store.comparison.exists()


def test_overrides_on_the_command_line(tiny_config, capsys):
    config = ["--config", str(tiny_config)]
    assert main(["clean", "cleaning.ph_max=5", *config]) == 0
    clean = pd.read_parquet(artifacts(tiny_config) / "data/clean.parquet")
    assert clean["PH"].max() <= 5
    # A flag wins over the file; overrides may stand before or after the flags.
    assert main(["train", *config, "--optimize", "none", "split.sed=1"]) == 1
    assert "sed" in capsys.readouterr().err


def test_unknown_flag_is_refused(capsys):
    with pytest.raises(SystemExit):
        main(["clean", "--confg", "x"])
    assert "--confg" in capsys.readouterr().err


def test_bad_model_stops_every_command_early(tiny_config, capsys):
    bad = "models.adaboost.estimator._target_=sklearn.ensemble.AdaBoost"
    assert main(["clean", bad, "--config", str(tiny_config)]) == 1
    assert "models.adaboost" in capsys.readouterr().err
    assert not (artifacts(tiny_config) / "data").exists()


def test_model_of_another_class_is_refused(tiny_config, capsys):
    prepare(tiny_config)
    train(tiny_config, "--model", "random_forest")
    other = (
        "models.random_forest.estimator._target_=sklearn.ensemble.ExtraTreesClassifier"
    )
    only = ["--model", "random_forest", "--config", str(tiny_config)]
    assert main(["evaluate", *only]) == 0
    assert main(["evaluate", other, *only]) == 1
    assert "fluoride train" in capsys.readouterr().err


def test_model_with_another_scaling_is_refused(tiny_config, capsys):
    prepare(tiny_config)
    train(tiny_config, "--model", "random_forest")
    other = "models.random_forest.scaling=quantile"
    only = ["--model", "random_forest", "--config", str(tiny_config)]
    assert main(["evaluate", *only]) == 0
    assert main(["evaluate", other, *only]) == 1
    assert "fluoride train" in capsys.readouterr().err
