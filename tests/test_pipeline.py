from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from canary_mhw.cli import main
from canary_mhw.config import load_config

from .conftest import CONFIG_DIR


def tiny_config(tmp_path: Path) -> Path:
    raw = yaml.safe_load((CONFIG_DIR / "smoke.yaml").read_text(encoding="utf-8"))
    raw["synthetic"] |= {"n_lat": 12, "n_lon": 12}
    raw["data"] |= {
        "raw_dir": str(tmp_path / "raw"),
        "store": str(tmp_path / "sst.zarr"),
        "coarse_store": str(tmp_path / "coarse.zarr"),
        "spatial_chunk": 6,
    }
    raw["regions"] = raw["regions"][:2]
    raw["forecast"] |= {"models": ["persistence", "damped_persistence", "climatology"]}
    raw["trends"] |= {"bootstrap_samples": 20}
    raw["forecast"] |= {"bootstrap_samples": 20}
    raw["output_dir"] = str(tmp_path / "out")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_missing_raw_data_exits_with_status_two(tmp_path: Path) -> None:
    assert main(["prepare", "--config", str(tiny_config(tmp_path))]) == 2


def test_synthetic_pipeline_end_to_end(tmp_path: Path) -> None:
    path = tiny_config(tmp_path)
    for command in ("synthesize", "prepare", "detect", "trends", "case-study", "forecast"):
        assert main([command, "--config", str(path)]) == 0
    out = load_config(path).output_dir
    events = pd.read_csv(out / "mhw_events_canary_box.csv", comment="#")
    assert (events["duration_days"] >= 5).all()
    daily = pd.read_csv(out / "mhw_daily_canary_box.csv", comment="#", parse_dates=["date"])
    assert daily["in_event"].sum() == events["duration_days"].sum()
    skill = pd.read_csv(out / "forecast_skill.csv", comment="#")
    persistence = skill[skill["model"] == "persistence"]
    np.testing.assert_allclose(persistence["skill_vs_persistence"], 0.0, atol=1e-12)
    assert set(skill["regime"]) == {"heatwave", "normal"}
    first = (out / "mhw_events_canary_box.csv").read_text(encoding="utf-8")
    assert main(["detect", "--config", str(path)]) == 0
    assert (out / "mhw_events_canary_box.csv").read_text(encoding="utf-8") == first
