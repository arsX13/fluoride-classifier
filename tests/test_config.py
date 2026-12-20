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
        (lambda d: d["models"]["adaboost"]["params"].update(depth=1), "depth"),
        (lambda d: d["models"].update(svm=d["models"]["adaboost"]), "svm"),
        (lambda d: d["cleaning"].pop("ph_max"), "ph_max"),
        (lambda d: d["ensemble"].update(method="bagging"), "bagging"),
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


def test_missing_config_file(tmp_path):
    with pytest.raises(ConfigError, match="nope.yaml"):
        ProjectConfig.load(tmp_path / "nope.yaml")


def test_overrides(load, cfg_dict):
    cfg = load(cfg_dict).with_overrides(method="random", ensemble=False)
    assert (cfg.optimization.method, cfg.ensemble.enabled) == ("random", False)


def test_override_is_validated(load, cfg_dict):
    with pytest.raises(ConfigError, match="grid"):
        load(cfg_dict).with_overrides(method="grid")


def test_require_names_the_command(tmp_path):
    with pytest.raises(MissingArtifactError, match="fluoride clean"):
        ArtifactStore(tmp_path).require(tmp_path / "x", "clean")


def test_store_creates_parents(tmp_path):
    path = ArtifactStore(tmp_path).model("adaboost")
    assert path.parent.is_dir() and path.name == "model.joblib"
