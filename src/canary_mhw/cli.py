"""Command-line entry point: ``canary-mhw <command> --config <file>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from canary_mhw.config import ExperimentConfig, load_config

logger = logging.getLogger("canary_mhw")

DEFAULT_CONFIG = Path("configs/smoke.yaml")
MISSING_INPUT_EXIT = 2
GIGABYTE = 1e9


def _download(config: ExperimentConfig, args: argparse.Namespace) -> None:
    import copernicusmarine  # noqa: PLC0415

    from canary_mhw.download import (  # noqa: PLC0415
        all_requests,
        credentials_from_os,
        download_record,
        estimated_bytes,
        run_requests,
    )

    if config.source != "copernicus":
        raise ValueError("this config uses synthetic data; run `canary-mhw synthesize` instead")
    requests = all_requests(config.data)
    logger.info(
        "%d requests, at most %.1f GB as uncompressed float32",
        len(requests),
        estimated_bytes(config.data) / GIGABYTE,
    )
    responses = run_requests(
        requests, copernicusmarine.subset, credentials_from_os, dry_run=args.dry_run
    )
    manifest = config.data.raw_dir / "download_manifest.json"
    if not responses and manifest.exists():
        logger.info("every store is complete; %s left unchanged", manifest)
        return
    if args.dry_run:
        for response in responses:
            logger.info("dry run: %s", response)
        return
    record = download_record(config.data, requests)
    manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote %s", manifest)


def _synthesize(config: ExperimentConfig, args: argparse.Namespace) -> None:
    from canary_mhw.synthetic import write_synthetic_raw  # noqa: PLC0415

    if config.synthetic is None:
        raise ValueError("this config has no 'synthetic' section")
    write_synthetic_raw(config.data, config.synthetic)


def _stage(name: str) -> Callable[[ExperimentConfig, argparse.Namespace], None]:
    def run(config: ExperimentConfig, args: argparse.Namespace) -> None:
        from canary_mhw import pipeline  # noqa: PLC0415
        from canary_mhw.forecast import experiment  # noqa: PLC0415

        stages: dict[str, Callable[[ExperimentConfig], None]] = {
            "prepare": pipeline.run_prepare,
            "detect": pipeline.run_detection,
            "trends": pipeline.run_trends,
            "case-study": pipeline.run_case_study,
            "forecast": experiment.run_forecast,
            "acc-demo": experiment.run_acc_demo,
        }
        stages[name](config)

    return run


def _figures(config: ExperimentConfig, args: argparse.Namespace) -> None:
    from canary_mhw.figures import run_figures  # noqa: PLC0415

    run_figures(config, args.figures_dir or config.output_dir / "figures")


HEADLINE = ("detect", "trends", "case-study", "forecast", "acc-demo")


def _headline(config: ExperimentConfig, args: argparse.Namespace) -> None:
    for name in HEADLINE:
        started = time.perf_counter()
        _stage(name)(config, args)
        logger.info("stage %s finished in %.1f s", name, time.perf_counter() - started)
    _figures(config, args)


COMMANDS: dict[str, tuple[Callable[[ExperimentConfig, argparse.Namespace], None], str]] = {
    "download": (_download, "Fetch the SST and mask subsets from Copernicus Marine."),
    "synthesize": (_synthesize, "Write synthetic raw files with the product schema."),
    "prepare": (_stage("prepare"), "Build the native and coarse analysis stores."),
    "detect": (_stage("detect"), "Region catalogues and per-cell heatwave summaries."),
    "trends": (_stage("trends"), "Per-decade statistics and Theil-Sen trends."),
    "case-study": (_stage("case-study"), "Summary of the event-year heatwave per region."),
    "forecast": (_stage("forecast"), "Train and score forecasts on heatwave and normal days."),
    "acc-demo": (_stage("acc-demo"), "Persistence under the pooled-mean and anomaly ACC."),
    "figures": (_figures, "Draw the headline figures from the result files."),
    "headline": (_headline, "Run detect, trends, case-study, forecast, acc-demo, figures."),
}


def build_parser() -> argparse.ArgumentParser:
    """Parser with one sub-command per pipeline stage."""
    parser = argparse.ArgumentParser(prog="canary-mhw", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        command = commands.add_parser(name, help=help_text, description=help_text)
        command.add_argument(
            "--config",
            type=Path,
            default=DEFAULT_CONFIG,
            help=f"experiment YAML file (default: {DEFAULT_CONFIG})",
        )
        command.add_argument(
            "--log-level",
            default="INFO",
            choices=["DEBUG", "INFO", "WARNING", "ERROR"],
            help="logging verbosity (default: INFO)",
        )
        if name == "download":
            command.add_argument(
                "--dry-run",
                action="store_true",
                help="ask the toolbox what each request would download, without downloading",
            )
        if name in {"figures", "headline"}:
            command.add_argument(
                "--figures-dir",
                type=Path,
                default=None,
                help="where figures go (default: <output_dir>/figures)",
            )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; missing inputs and credentials exit with status 2."""
    from canary_mhw.download import MissingCredentialsError  # noqa: PLC0415

    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        config = load_config(args.config)
        COMMANDS[args.command][0](config, args)
    except (FileNotFoundError, MissingCredentialsError) as error:
        logger.error("%s", error)
        return MISSING_INPUT_EXIT
    return 0


if __name__ == "__main__":
    sys.exit(main())
