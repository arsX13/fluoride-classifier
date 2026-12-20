from pathlib import Path

import numpy as np
import pytest
import yaml

from fluoride.config import ProjectConfig

DEFAULT_CONFIG = Path(__file__).parents[1] / "config" / "default.yaml"


@pytest.fixture
def cfg_dict():
    return yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))


@pytest.fixture
def load(tmp_path):
    def _load(data):
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return ProjectConfig.load(path)

    return _load


FEATURES = ["a", "b", "c", "d", "e", "f", "g"]


@pytest.fixture
def toy():
    """400 separable rows, 7 features, about 10% positive."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 7)).astype("float32")
    y = (X[:, 0] + X[:, 1] > 1.8).astype(int)
    return X, y


@pytest.fixture
def tiny_config(tmp_path, cfg_dict):
    """A whole miniature project: workbooks, shapes, maps and a fast config."""
    from tiny_project import build

    return build(tmp_path, cfg_dict)
