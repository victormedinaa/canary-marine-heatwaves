from __future__ import annotations

from pathlib import Path

import pytest

from canary_mhw.config import DetectionConfig, ExperimentConfig, load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def smoke_config() -> ExperimentConfig:
    return load_config(CONFIG_DIR / "smoke.yaml")


def detection(first: int, last: int, **overrides: object) -> DetectionConfig:
    return DetectionConfig.model_validate({"baseline": {"first": first, "last": last}} | overrides)
