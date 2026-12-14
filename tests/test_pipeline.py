from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from matplotlib.figure import Figure

from canary_mhw import figures
from canary_mhw.cli import main
from canary_mhw.config import load_config
from canary_mhw.provenance import write_csv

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
    raw["regions"] = [raw["regions"][0], raw["regions"][1] | {"exclude": []}]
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


def with_models(path: Path, models: list[str]) -> Path:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["forecast"]["models"] = models
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize("command", ["headline", "forecast"])
def test_headline_commands_refuse_aurora(tmp_path: Path, command: str) -> None:
    path = with_models(tiny_config(tmp_path), ["persistence", "aurora"])
    assert main([command, "--config", str(path)]) == 2
    assert not load_config(path).output_dir.exists()


def test_aurora_experiment_needs_aurora_in_the_config(tmp_path: Path) -> None:
    path = tiny_config(tmp_path)
    assert main(["aurora-experiment", "--config", str(path)]) == 2
    assert not load_config(path).output_dir.exists()


def skill_rows(models: list[str]) -> pd.DataFrame:
    rows = [
        {
            "region": "canary_box",
            "model": model,
            "regime": regime,
            "lead_days": lead,
            "rmse_c": 0.5,
            "rmse_c_ci_low": 0.4,
            "rmse_c_ci_high": 0.6,
        }
        for model in models
        for regime in ("heatwave", "normal")
        for lead in (1, 2)
    ]
    return pd.DataFrame(rows)


def legend_labels(
    monkeypatch: pytest.MonkeyPatch, draw: Callable[[], Path]
) -> tuple[list[str], str]:
    captured: list[Figure] = []
    monkeypatch.setattr(figures, "_save", lambda figure, directory, name: captured.append(figure))
    draw()
    figure = captured[0]
    legend = figure.axes[-1].get_legend()
    title = figure.texts[0].get_text()
    return [text.get_text() for text in legend.get_texts()], title


def test_headline_skill_figure_leaves_out_aurora(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(tiny_config(tmp_path))
    write_csv(
        skill_rows(["persistence", "aurora_experimental"]),
        config.output_dir / "forecast_skill.csv",
        config,
    )
    headline, _ = legend_labels(monkeypatch, lambda: figures.skill_figure(config, tmp_path))
    assert headline == ["persistence, heatwave", "persistence, normal"]
    labels, title = legend_labels(
        monkeypatch, lambda: figures.experimental_skill_figure(config, tmp_path)
    )
    assert "aurora_experimental, heatwave" in labels
    assert title.startswith("Experimental, not part of the headline")
    assert "zero atmospheric placeholder" in title


def test_experimental_figure_needs_experimental_rows(tmp_path: Path) -> None:
    config = load_config(tiny_config(tmp_path))
    write_csv(skill_rows(["persistence"]), config.output_dir / "forecast_skill.csv", config)
    with pytest.raises(ValueError, match="no experimental rows"):
        figures.experimental_skill_figure(config, tmp_path)
