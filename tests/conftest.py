from pathlib import Path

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
