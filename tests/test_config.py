import pytest

from conftest import DEFAULT_CONFIG
from fluoride.artifacts import ArtifactStore
from fluoride.config import ProjectConfig
from fluoride.exceptions import ConfigError, MissingArtifactError


def test_default_loads():
    cfg = ProjectConfig.load(DEFAULT_CONFIG)
    assert cfg.optimization.method == "optuna"
    assert cfg.optimization.weights.recall == 1.6
    assert cfg.paths.raw_files[0].name == "GWQ_2000-2009 coord corrected.xlsx"
    assert cfg.paths.raw_files[0].exists()


@pytest.mark.parametrize(
    "mutate, word",
    [
        (lambda d: d["optimization"].update(metod="x"), "metod"),
        (lambda d: d["optimization"].update(method="grid"), "grid"),
        (lambda d: d["split"].update(test_size=1.5), "test_size"),
        (lambda d: d["split"].update(pca_components=9), "pca_components"),
        (lambda d: d["features"].update(columns=[]), "columns"),
        (lambda d: d["models"]["adaboost"].update(trials=0), "trials"),
        (lambda d: d["models"]["adaboost"]["estimator"].pop("_target_"), "_target_"),
        (lambda d: d["models"].update(ensemble=d["models"]["adaboost"]), "ensemble"),
        (lambda d: d["models"].update({"a/b": d["models"]["adaboost"]}), "a/b"),
        (lambda d: d["models"]["adaboost"].update(scaling="log"), "adaboost.scaling"),
        (lambda d: d["cleaning"].pop("ph_max"), "ph_max"),
        (lambda d: d["ensemble"].update(method="bagging"), "bagging"),
        (lambda d: d["tracking"].update(experiment=""), "experiment"),
        (lambda d: d["figures"].update(groups=["pies"]), "pies"),
        (
            lambda d: d["models"]["random_forest"]["search_space"][
                "n_estimators"
            ].update(low=9999),
            "low",
        ),
        (
            lambda d: (
                d["models"]["adaboost"].update(enabled=False),
                d["models"]["neural_network"].update(enabled=False),
            ),
            "ensemble",
        ),
    ],
)
def test_bad_config_names_the_problem(load, cfg_dict, mutate, word):
    mutate(cfg_dict)
    with pytest.raises(ConfigError, match=word):
        load(cfg_dict)


def test_scaling_is_standard_unless_set(load, cfg_dict):
    cfg_dict["models"]["adaboost"].pop("scaling", None)
    cfg_dict["models"]["neural_network"]["scaling"] = "quantile"
    models = load(cfg_dict).models
    assert models["adaboost"].scaling == "standard"
    assert models["neural_network"].scaling == "quantile"


def test_missing_config_file(tmp_path):
    with pytest.raises(ConfigError, match="nope.yaml"):
        ProjectConfig.load(tmp_path / "nope.yaml")


def test_overrides():
    cfg = ProjectConfig.load(
        DEFAULT_CONFIG,
        ["optimization.method=random", "ensemble.enabled=false", "split.seed=7"],
    )
    assert (cfg.optimization.method, cfg.ensemble.enabled) == ("random", False)
    # Settings that refer to the seed follow it.
    assert cfg.models["random_forest"].estimator["random_state"] == 7
    assert cfg.models["neural_network"].estimator["seed"] == 7


@pytest.mark.parametrize(
    "override, word",
    [
        ("optimization.method=grid", "grid"),
        ("split.sed=1", "sed"),
        ("+split.sed=1", "sed"),
        ("split.seed=[1", r"\[1"),
    ],
)
def test_bad_override_names_the_problem(override, word):
    with pytest.raises(ConfigError, match=word) as error:
        ProjectConfig.load(DEFAULT_CONFIG, [override])
    assert "\n" not in str(error.value)


def test_config_can_extend_another(tmp_path):
    (tmp_path / "base.yaml").write_text(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    path = tmp_path / "quick.yaml"
    path.write_text("defaults: [base, _self_]\noptimization: {method: none}\n")
    cfg = ProjectConfig.load(path)
    assert cfg.optimization.method == "none" and cfg.split.seed == 42


def test_require_names_the_command(tmp_path):
    with pytest.raises(MissingArtifactError, match="fluoride clean"):
        ArtifactStore(tmp_path).require(tmp_path / "x", "clean")


def test_store_creates_parents(tmp_path):
    path = ArtifactStore(tmp_path).model("adaboost")
    assert path.parent.is_dir() and path.name == "model.joblib"
