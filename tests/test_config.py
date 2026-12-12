from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from canary_mhw.config import ExperimentConfig, load_config

from .conftest import CONFIG_DIR


@pytest.mark.parametrize(
    "name", ["smoke.yaml", "smoke_aurora.yaml", "canary.yaml", "canary_aurora.yaml"]
)
def test_shipped_configs_validate(name: str) -> None:
    load_config(CONFIG_DIR / name)


def test_baseline_outside_train_years_is_rejected() -> None:
    raw = yaml.safe_load((CONFIG_DIR / "canary.yaml").read_text(encoding="utf-8"))
    raw["forecast"]["splits"]["train"] = {"first": 1995, "last": 2020}
    with pytest.raises(ValidationError, match="train years"):
        ExperimentConfig.model_validate(raw)


def test_missing_config_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="config file not found"):
        load_config(tmp_path / "absent.yaml")
