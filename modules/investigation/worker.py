"""Chronological, restartable daily investigation worker."""

import argparse
from datetime import date, datetime, timedelta
import fcntl
import logging
from pathlib import Path
import subprocess
import sys
from threading import Thread
import time as time_module
from zoneinfo import ZoneInfo

from config.settings import settings
from modules.investigation.data_tools import DailyEvidenceUnavailable
from modules.investigation.service import DailyInvestigationService
from modules.investigation.store import InvestigationStore

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_TRANSITION_WAIT_SECONDS = 90
DEFAULT_DAILY_QUESTION = (
    "Welche belegbaren Auffälligkeiten und prüfbaren Hypothesen ergeben sich "
    "aus den Tagesdaten?"
)


class DailyIngestionError(RuntimeError):
    """A daily archive could not be safely prepared."""


def _absolute_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


class DailyInvestigationWorker:
    def __init__(
        self,
        data_root: str | Path = settings.data_dir,
        reports_root: str | Path = settings.reports_dir,
        *,
        poll_seconds: float = 30,
        timezone_name: str = settings.timezone,
        service: DailyInvestigationService | None = None,
        store: InvestigationStore | None = None,
        run_step=subprocess.run,
    ) -> None:
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be positive")
        self.data_root = _absolute_path(data_root)
        self.reports_root = _absolute_path(reports_root)
        self.poll_seconds = poll_seconds
        self.timezone = ZoneInfo(timezone_name)
        self.store = store or InvestigationStore(
            self.data_root / "investigations.sqlite3"
        )
        self.service = service or DailyInvestigationService(
            self.data_root, self.reports_root, self.store
        )
        self._run_step = run_step
        self._last_blocked_job: str | None = None
        self._model_transition_deadline = 0.0

    def _run_command(self, command: list[str], description: str) -> None:
        try:
            result = self._run_step(
                command,
                cwd=PROJECT_ROOT,
                check=False,
                capture_output=True,
                text=True,
                timeout=600,
            )
        except subprocess.TimeoutExpired as error:
            raise DailyIngestionError(
                f"{description} timed out after 600 seconds."
            ) from error
        if result.returncode != 0:
            raise DailyIngestionError(
                f"{description} failed with exit code {result.returncode}."
            )

    def ensure_day_artifacts(self, target_date: date) -> None:
        day = target_date.isoformat()
        data_day = self.data_root / day
        reports_day = self.reports_root / day
        raw_path = data_day / "raw_day.parquet"
        normalized_path = data_day / "normalized_day.parquet"
        quality_path = reports_day / "data_quality_report.json"
        features_path = reports_day / "daily_features.json"

        if raw_path.is_file() and normalized_path.is_file() and quality_path.is_file():
            if not features_path.is_file():
                self._run_command(
                    [
                        sys.executable,
                        "-m",
                        "modules.mathematics",
                        "--day",
                        day,
                        "--data-root",
                        str(self.data_root),
                        "--reports-root",
                        str(self.reports_root),
                    ],
                    f"Daily feature calculation for {day}",
                )
            if not features_path.is_file():
                raise DailyIngestionError(
                    f"Daily features were not created for {day}."
                )
            return

        if data_day.exists() or reports_day.exists():
            raise DailyIngestionError(
                f"Refusing to overwrite incomplete daily artifacts for {day}."
            )

        self._run_command(
            [
                sys.executable,
                "-m",
                "modules.pull_data",
                "--day",
                day,
                "--timezone",
                self.timezone.key,
            ],
            f"Data ingestion for {day}",
        )
        self._run_command(
            [
                sys.executable,
                "-m",
                "modules.mathematics",
                "--day",
                day,
                "--data-root",
                str(self.data_root),
                "--reports-root",
                str(self.reports_root),
            ],
            f"Daily feature calculation for {day}",
        )
        if not (
            raw_path.is_file()
            and normalized_path.is_file()
            and quality_path.is_file()
            and features_path.is_file()
        ):
            raise DailyIngestionError(
                f"Daily ingestion did not create all required artifacts for {day}."
            )

    def enqueue_day(self, target_date: date) -> dict[str, object] | None:
        self.ensure_day_artifacts(target_date)
        try:
            job = self.service.enqueue(target_date, DEFAULT_DAILY_QUESTION)
        except DailyEvidenceUnavailable as error:
            logger.warning(
                "Daily evidence is not eligible for %s: %s", target_date, error
            )
            return None
        logger.info(
            "Daily investigation queued: date=%s id=%s status=%s",
            target_date,
            job["id"],
            job["status"],
        )
        return job

    def enqueue_range(self, start_date: date, end_date: date) -> int:
        if start_date > end_date:
            raise ValueError("start_date must be on or before end_date")
        queued = 0
        target_date = start_date
        while target_date <= end_date:
            if self.enqueue_day(target_date) is not None:
                queued += 1
            target_date += timedelta(days=1)
        return queued

    def process_one_stage(self) -> str:
        job = self.store.next_pipeline()
        if job is None:
            self._last_blocked_job = None
            return "idle"
        if job["status"] == "failed":
            job_id = str(job["id"])
            if self._last_blocked_job != job_id:
                logger.error(
                    "Chronological pipeline paused at failed date %s "
                    "(id=%s): %s",
                    job["target_date"],
                    job_id,
                    job["error"],
                )
                self._last_blocked_job = job_id
            return "blocked"

        self._last_blocked_job = None
        remaining = self._model_transition_deadline - time_module.monotonic()
        if remaining > 0:
            logger.info("Waiting %.1f seconds before the next model stage.", remaining)
            time_module.sleep(remaining)
        self._model_transition_deadline = 0.0
        result = self.service.process_pipeline_stage(str(job["id"]))
        if result in {"review_open", "completed"}:
            self._model_transition_deadline = (
                time_module.monotonic() + MODEL_TRANSITION_WAIT_SECONDS
            )
        logger.info(
            "Pipeline stage updated: date=%s id=%s result=%s",
            job["target_date"],
            job["id"],
            result,
        )
        return result

    def run_until_idle(self) -> int:
        while True:
            result = self.process_one_stage()
            if result == "idle":
                return 0
            if result == "blocked":
                return 2
            if result == "waiting_vram":
                time_module.sleep(self.poll_seconds)

    def _next_refresh(self, now: datetime) -> datetime:
        candidate = now.replace(hour=1, minute=30, second=0, microsecond=0)
        if candidate <= now:
            candidate += timedelta(days=1)
        return candidate

    def _latest_archived_day(self) -> date | None:
        if not self.data_root.is_dir():
            return None
        archived_days = []
        for day_dir in self.data_root.iterdir():
            if not day_dir.is_dir():
                continue
            try:
                archived_day = date.fromisoformat(day_dir.name)
            except ValueError:
                continue
            if (
                (day_dir / "raw_day.parquet").is_file()
                and (day_dir / "normalized_day.parquet").is_file()
            ):
                archived_days.append(archived_day)
        return max(archived_days) if archived_days else None

    def run_forever(self) -> None:
        Thread(
            target=self._run_daily_ingestion_schedule,
            name="daily-data-ingestion",
            daemon=True,
        ).start()
        while True:
            result = self.process_one_stage()
            if result == "waiting_vram":
                logger.info("Waiting before the next VRAM availability check.")
            if result == "blocked":
                logger.warning(
                    "Later investigation dates remain queued until the failed "
                    "chronological stage is retried."
                )
            time_module.sleep(self.poll_seconds)

    def _run_daily_ingestion_schedule(self) -> None:
        last_completed_day = datetime.now(self.timezone).date() - timedelta(days=1)
        latest_archived_day = self._latest_archived_day()
        first_missing_day = (
            latest_archived_day + timedelta(days=1)
            if latest_archived_day is not None
            else last_completed_day
        )
        target_date = first_missing_day
        while target_date <= last_completed_day:
            while True:
                try:
                    self.enqueue_day(target_date)
                except DailyIngestionError as error:
                    logger.error(
                        "Daily ingestion failed for %s; retrying in five minutes: %s",
                        target_date,
                        error,
                    )
                    time_module.sleep(300)
                    continue
                break
            target_date += timedelta(days=1)

        refresh_due = self._next_refresh(datetime.now(self.timezone))
        while True:
            delay = max(
                0,
                (refresh_due - datetime.now(self.timezone)).total_seconds(),
            )
            time_module.sleep(delay)
            target_date = refresh_due.date() - timedelta(days=1)
            while True:
                try:
                    self.enqueue_day(target_date)
                except DailyIngestionError as error:
                    logger.error(
                        "Daily ingestion failed for %s; retrying in five minutes: %s",
                        target_date,
                        error,
                    )
                    time_module.sleep(300)
                    continue
                break
            refresh_due = self._next_refresh(datetime.now(self.timezone))


def _acquire_worker_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        handle.close()
        raise RuntimeError("Another investigation worker already holds the lock.") from error
    return handle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-date", type=date.fromisoformat)
    parser.add_argument("--through-date", type=date.fromisoformat)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--daemon", action="store_true")
    parser.add_argument("--enqueue-only", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--database", type=Path)
    args = parser.parse_args(argv)
    if args.enqueue_only:
        if args.once or args.daemon:
            parser.error("--enqueue-only cannot be combined with --once or --daemon.")
        if args.from_date is None or args.through_date is None:
            parser.error("--enqueue-only requires both date range options.")
    elif args.once == args.daemon:
        parser.error("Choose exactly one of --once or --daemon.")
    if (args.from_date is None) != (args.through_date is None):
        parser.error("--from-date and --through-date must be provided together.")

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    store = InvestigationStore(_absolute_path(args.database)) if args.database else None
    worker = DailyInvestigationWorker(poll_seconds=args.poll_seconds, store=store)
    try:
        lock_handle = _acquire_worker_lock(
            worker.data_root / ".investigation-worker.lock"
        )
    except RuntimeError as error:
        logger.error("%s", error)
        return 2

    try:
        worker.store.recover_interrupted_pipeline()
        if args.retry_failed:
            logger.info(
                "Reset %s failed pipeline job(s).",
                worker.store.retry_failed_pipeline(),
            )
        if args.from_date is not None and args.through_date is not None:
            logger.info(
                "Queued %s ready day(s) in the requested date range.",
                worker.enqueue_range(args.from_date, args.through_date),
            )
        if args.enqueue_only:
            return 0
        if args.daemon:
            worker.run_forever()
        return worker.run_until_idle()
    except KeyboardInterrupt:
        logger.info("Investigation worker stopped.")
        return 130
    finally:
        lock_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
