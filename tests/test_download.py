from __future__ import annotations

from pathlib import Path

import pytest

from canary_mhw.config import DataConfig
from canary_mhw.download import (
    PASSWORD_VARIABLE,
    USERNAME_VARIABLE,
    Credentials,
    MissingCredentialsError,
    all_requests,
    run_requests,
)


def data_config(tmp_path: Path) -> DataConfig:
    return DataConfig.model_validate(
        {
            "bbox": {"lon_min": -20.97, "lon_max": -5.975, "lat_min": 19.55, "lat_max": 34.525},
            "period": {"first": 1982, "last": 1983},
            "raw_dir": tmp_path / "raw",
            "store": tmp_path / "sst.zarr",
            "coarse_store": tmp_path / "coarse.zarr",
        }
    )


def test_missing_credentials_name_the_variables() -> None:
    with pytest.raises(MissingCredentialsError, match=PASSWORD_VARIABLE):
        Credentials.from_environment({USERNAME_VARIABLE: "user"})


def test_credentials_are_hidden_in_repr() -> None:
    credentials = Credentials.from_environment(
        {USERNAME_VARIABLE: "user", PASSWORD_VARIABLE: "secret"}
    )
    assert "secret" not in repr(credentials)


def test_subset_calls_carry_env_credentials_and_dry_run(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    def fake_subset(**kwargs: object) -> object:
        calls.append(kwargs)
        return {"status": "dry run"}

    credentials = Credentials.from_environment(
        {USERNAME_VARIABLE: "user", PASSWORD_VARIABLE: "secret"}
    )
    requests = all_requests(data_config(tmp_path))
    run_requests(requests, fake_subset, credentials, dry_run=True)
    assert len(calls) == 3
    assert all(c["username"] == "user" and c["password"] == "secret" for c in calls)
    assert all(c["dry_run"] is True for c in calls)
    assert calls[0]["variables"] == ["mask"]
    assert calls[1]["variables"] == ["analysed_sst"]
    assert calls[1]["dataset_id"] == "ESACCI-GLO-SST-L4-REP-OBS-SST"
    assert calls[1]["start_datetime"] == "1982-01-01T00:00:00"
    assert calls[2]["end_datetime"] == "1983-12-31T23:59:59"


def test_existing_years_are_skipped(tmp_path: Path) -> None:
    config = data_config(tmp_path)
    requests = all_requests(config)
    (Path(requests[1].output_directory) / requests[1].output_filename).mkdir(parents=True)
    calls: list[dict[str, object]] = []
    credentials = Credentials("user", "secret")
    run_requests(requests, lambda **kw: calls.append(kw), credentials, dry_run=False)
    assert [c["output_filename"] for c in calls] == [
        requests[0].output_filename,
        requests[2].output_filename,
    ]
