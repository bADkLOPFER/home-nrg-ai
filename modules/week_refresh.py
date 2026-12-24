"""Refresh one calendar week and rebuild its daily and weekly analyses."""

import argparse
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta
import logging
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

from config.settings import settings
from modules.weekly_aggregation.aggregation import calendar_week_bounds

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUALITY_INSUFFICIENT_EXIT = 3


def local_today() -> date:
    return datetime.now(ZoneInfo(os.getenv("TIMEZONE", "Europe/Berlin"))).date()


class WeekRefreshError(RuntimeError):
    """A week-refresh step failed or an existing archive is incomplete."""


def week_refresh_range(
    week_of: date, today: date | None = None
) -> tuple[date, date]:
    """Return the Monday through the last available day for a past/current week."""
    current_date = today or local_today()
    if week_of > current_date:
        raise ValueError("A future date cannot be refreshed.")

    week_start, week_end = calendar_week_bounds(week_of)
    current_week_start, _ = calendar_week_bounds(current_date)
    if week_start > current_week_start:
        raise ValueError("Only past and current calendar weeks can be refreshed.")
    return week_start, min(week_end, current_date)


def _absolute_path(path: str | Path) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else PROJECT_ROOT / resolved


def _run_step(
    command: list[str],
    description: str,
    *,
    allow_insufficient: bool = False,
) -> int:
    result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    allowed_codes = {0, QUALITY_INSUFFICIENT_EXIT} if allow_insufficient else {0}
    if result.returncode not in allowed_codes:
        raise WeekRefreshError(
            f"{description} failed with exit code {result.returncode}."
        )
    return result.returncode


def run_week_refresh(
    week_of: date,
    *,
    today: date | None = None,
    data_root: str | Path = settings.data_dir,
    reports_root: str | Path = settings.reports_dir,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[date, date]:
    week_start, last_day = week_refresh_range(week_of, today)
    data_path = _absolute_path(data_root)
    reports_path = _absolute_path(reports_root)
    python = sys.executable

    def progress(message: str) -> None:
        if on_progress is None:
            logger.info("%s", message)
        else:
            on_progress(message)

    days = [
        week_start + timedelta(days=offset)
        for offset in range((last_day - week_start).days + 1)
    ]
    for day in days:
        day_data = data_path / day.isoformat()
        raw_archive = day_data / "raw_day.parquet"
        if raw_archive.is_file():
            pull_args = ["--refresh-from-influx"]
            action = "Refreshing archived data"
        elif day_data.exists():
            raise WeekRefreshError(
                f"Cannot refresh {day}: existing archive has no raw_day.parquet."
            )
        else:
            pull_args = []
            action = "Fetching day"

        progress(f"{action}: {day.isoformat()}")
        _run_step(
            [
                python,
                "-m",
                "modules.pull_data",
                "--day",
                day.isoformat(),
                *pull_args,
            ],
            f"Data refresh for {day.isoformat()}",
        )
        progress(f"Rebuilding daily features: {day.isoformat()}")
        _run_step(
            [
                python,
                "-m",
                "modules.mathematics",
                "--day",
                day.isoformat(),
                "--data-root",
                str(data_path),
                "--reports-root",
                str(reports_path),
            ],
            f"Daily feature calculation for {day.isoformat()}",
        )

    progress(f"Rebuilding weekly features: {week_start.isoformat()}")
    _run_step(
        [
            python,
            "-m",
            "modules.weekly_aggregation.aggregation",
            "--end-date",
            last_day.isoformat(),
            "--features-root",
            str(reports_path),
            "--normalized-root",
            str(data_path),
            "--quality-root",
            str(reports_path),
        ],
        "Weekly feature calculation",
    )

    for day in days:
        progress(f"Checking data quality: {day.isoformat()}")
        quality_status = _run_step(
            [
                python,
                "-m",
                "modules.visualization.quality_gate",
                "--day",
                day.isoformat(),
                "--reports-root",
                str(reports_path),
            ],
            f"Quality check for {day.isoformat()}",
            allow_insufficient=True,
        )
        if quality_status == QUALITY_INSUFFICIENT_EXIT:
            progress(f"Skipping AI analyses for low-quality day: {day.isoformat()}")
            continue

        daily_features = reports_path / day.isoformat() / "daily_features.json"
        for analysis_mode, label in (
            ("--daily-features", "daily interpretation"),
            ("--room-response-features", "room-response interpretation"),
        ):
            progress(f"Generating {label}: {day.isoformat()}")
            _run_step(
                [
                    python,
                    "-m",
                    "modules.interpretation.interpretation",
                    analysis_mode,
                    str(daily_features),
                ],
                f"{label.title()} for {day.isoformat()}",
            )

    progress("Generating weekly interpretation")
    weekly_features = reports_path / calendar_week_bounds(week_of)[1].isoformat()
    _run_step(
        [
            python,
            "-m",
            "modules.interpretation.interpretation",
            "--weekly-features",
            str(weekly_features / "weekly_features.json"),
        ],
        "Weekly interpretation",
    )
    return week_start, last_day


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week-of", required=True, type=date.fromisoformat)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        start, end = run_week_refresh(args.week_of)
    except (OSError, ValueError, WeekRefreshError) as error:
        logger.error("Week refresh failed (%s): %s", type(error).__name__, error)
        return 1
    logger.info("Refreshed calendar week %s through %s", start, end)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
