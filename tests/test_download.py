from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from canary_mhw.config import DataConfig
from canary_mhw.download import (
    PASSWORD_VARIABLE,
    USERNAME_VARIABLE,
    Credentials,
    IncompleteDownloadError,
    MissingCredentialsError,
    SubsetRequest,
    all_requests,
    request_target,
    requested_days,
    run_requests,
)

CREDENTIALS = Credentials("user", "secret")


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
    run_requests(requests, fake_subset, lambda: credentials, dry_run=True)
    assert len(calls) == 3
    assert all(c["username"] == "user" and c["password"] == "secret" for c in calls)
    assert all(c["dry_run"] is True for c in calls)
    assert calls[0]["variables"] == ["mask"]
    assert calls[1]["variables"] == ["analysed_sst"]
    assert calls[1]["dataset_id"] == "ESACCI-GLO-SST-L4-REP-OBS-SST"
    assert calls[1]["start_datetime"] == "1982-01-01T00:00:00"
    assert calls[2]["end_datetime"] == "1983-12-31T23:59:59"


class FakeToolbox:
    """Records ``subset`` calls and writes a store covering ``days_kept`` of each request."""

    def __init__(self, days_kept: slice = slice(None)) -> None:
        self.calls: list[dict[str, object]] = []
        self.days_kept = days_kept

    def __call__(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        request = SubsetRequest(
            **{k: v for k, v in kwargs.items() if k not in {"username", "password", "dry_run"}}
        )
        write_store(request, requested_days(request)[self.days_kept])
        return {"status": "ok"}


def write_store(request: SubsetRequest, days: pd.DatetimeIndex) -> None:
    values = np.zeros((days.size, 2, 2), dtype=np.float32)
    field = xr.DataArray(values, dims=("time", "latitude", "longitude"), coords={"time": days})
    field.to_dataset(name=request.variables[0]).to_zarr(
        request_target(request), mode="w", consolidated=False
    )


def test_complete_store_is_skipped_and_others_fetched(tmp_path: Path) -> None:
    requests = all_requests(data_config(tmp_path))
    write_store(requests[1], requested_days(requests[1]))
    toolbox = FakeToolbox()
    run_requests(requests, toolbox, lambda: CREDENTIALS, dry_run=False)
    assert [c["output_filename"] for c in toolbox.calls] == [
        requests[0].output_filename,
        requests[2].output_filename,
    ]
    assert all(request_target(r).exists() for r in requests)


def test_rerun_after_complete_download_makes_no_requests(tmp_path: Path) -> None:
    requests = all_requests(data_config(tmp_path))
    run_requests(requests, FakeToolbox(), lambda: CREDENTIALS, dry_run=False)
    rerun = FakeToolbox()
    requested_credentials: list[bool] = []

    def tracked_credentials() -> Credentials:
        requested_credentials.append(True)
        return CREDENTIALS

    run_requests(requests, rerun, tracked_credentials, dry_run=False)
    dry_rerun = FakeToolbox()
    run_requests(requests, dry_rerun, lambda: CREDENTIALS, dry_run=True)
    assert rerun.calls == []
    assert not requested_credentials
    assert dry_rerun.calls == []
    assert not (request_target(requests[0]).parent / ".partial").exists()


def test_truncated_store_is_refetched(tmp_path: Path) -> None:
    requests = all_requests(data_config(tmp_path))
    year = requests[1]
    write_store(year, requested_days(year)[:100])
    toolbox = FakeToolbox()
    run_requests(requests, toolbox, lambda: CREDENTIALS, dry_run=False)
    assert year.output_filename in [c["output_filename"] for c in toolbox.calls]
    with xr.open_zarr(request_target(year), consolidated=False) as store:
        assert store.sizes["time"] == 365


@pytest.mark.parametrize("corrupt", ["empty_directory", "garbage_metadata", "wrong_variable"])
def test_corrupt_store_is_refetched(tmp_path: Path, corrupt: str) -> None:
    requests = all_requests(data_config(tmp_path))
    year = requests[2]
    target = request_target(year)
    if corrupt == "wrong_variable":
        write_store(requests[0], requested_days(year))
        request_target(requests[0]).rename(target)
    else:
        target.mkdir(parents=True)
    if corrupt == "garbage_metadata":
        (target / "zarr.json").write_text("{not json", encoding="utf-8")
    toolbox = FakeToolbox()
    run_requests(requests, toolbox, lambda: CREDENTIALS, dry_run=False)
    assert year.output_filename in [c["output_filename"] for c in toolbox.calls]
    with xr.open_zarr(target, consolidated=False) as store:
        assert "analysed_sst" in store.data_vars


def test_incomplete_toolbox_output_never_reaches_final_path(tmp_path: Path) -> None:
    requests = all_requests(data_config(tmp_path))
    with pytest.raises(IncompleteDownloadError):
        run_requests(requests[1:], FakeToolbox(slice(0, 10)), lambda: CREDENTIALS, dry_run=False)
    assert not request_target(requests[1]).exists()
