from datetime import date, datetime
from pathlib import Path
import subprocess
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest

from modules.investigation import worker as worker_module
from modules.investigation.worker import DailyIngestionError, DailyInvestigationWorker


DAY = date(2026, 12, 21)


def _worker(tmp_path: Path, run_step=subprocess.run) -> DailyInvestigationWorker:
    return DailyInvestigationWorker(
        tmp_path / "data",
        tmp_path / "reports",
        service=object(),
        store=object(),
        run_step=run_step,
    )


def test_worker_preserves_complete_daily_artifacts(tmp_path) -> None:
    worker = _worker(
        tmp_path,
        run_step=lambda *_args, **_kwargs: pytest.fail(
            "complete artifacts must not trigger a write command"
        ),
    )
    day = DAY.isoformat()
    data_day = tmp_path / "data" / day
    reports_day = tmp_path / "reports" / day
    data_day.mkdir(parents=True)
    reports_day.mkdir(parents=True)
    for path in (
        data_day / "raw_day.parquet",
        data_day / "normalized_day.parquet",
        reports_day / "data_quality_report.json",
        reports_day / "daily_features.json",
    ):
        path.touch()

    worker.ensure_day_artifacts(DAY)


def test_worker_refuses_to_overwrite_partial_daily_artifacts(tmp_path) -> None:
    worker = _worker(tmp_path)
    (tmp_path / "data" / DAY.isoformat()).mkdir(parents=True)

    with pytest.raises(DailyIngestionError, match="Refusing to overwrite"):
        worker.ensure_day_artifacts(DAY)


def test_worker_finds_latest_complete_archive_and_local_refresh_time(tmp_path) -> None:
    worker = _worker(tmp_path)
    complete = tmp_path / "data" / "2026-12-20"
    partial = tmp_path / "data" / "2026-12-21"
    complete.mkdir(parents=True)
    partial.mkdir(parents=True)
    (complete / "raw_day.parquet").touch()
    (complete / "normalized_day.parquet").touch()
    (partial / "raw_day.parquet").touch()

    before_refresh = datetime(
        2026, 12, 22, 1, 29, tzinfo=ZoneInfo("Europe/Berlin")
    )
    after_refresh = datetime(
        2026, 12, 22, 1, 31, tzinfo=ZoneInfo("Europe/Berlin")
    )

    assert worker._latest_archived_day() == date(2026, 12, 20)
    assert worker._next_refresh(before_refresh) == before_refresh.replace(
        minute=30
    )
    assert worker._next_refresh(after_refresh).date() == date(2026, 12, 23)


def test_worker_cli_uses_separate_database(tmp_path, monkeypatch) -> None:
    database = tmp_path / "test-investigations.sqlite3"
    workers = []

    def create_worker(*, poll_seconds, store):
        worker = DailyInvestigationWorker(
            tmp_path / "data",
            tmp_path / "reports",
            poll_seconds=poll_seconds,
            store=store,
        )
        workers.append(worker)
        return worker

    monkeypatch.setattr(worker_module, "DailyInvestigationWorker", create_worker)
    monkeypatch.setattr(
        DailyInvestigationWorker, "enqueue_range", lambda self, start, end: 0
    )

    result = worker_module.main(
        [
            "--database",
            str(database),
            "--from-date",
            DAY.isoformat(),
            "--through-date",
            DAY.isoformat(),
            "--enqueue-only",
        ]
    )

    assert result == 0
    assert workers[0].store.path == database
    assert database.is_file()
    assert not (tmp_path / "data" / "investigations.sqlite3").exists()


def test_worker_waits_between_model_stages_and_days(tmp_path, monkeypatch) -> None:
    worker = _worker(tmp_path)
    worker.store = Mock()
    worker.store.next_pipeline.side_effect = [
        {"id": "first", "target_date": DAY.isoformat(), "status": "open"},
        {"id": "first", "target_date": DAY.isoformat(), "status": "open"},
        {"id": "second", "target_date": "2026-12-22", "status": "open"},
        None,
    ]
    worker.service = Mock()
    worker.service.process_pipeline_stage.side_effect = [
        "review_open", "completed", "review_open"
    ]
    clock = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(worker_module.time_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(worker_module.time_module, "sleep", sleep)

    assert worker.run_until_idle() == 0
    assert sleeps == [90, 90]
    assert worker.service.process_pipeline_stage.call_count == 3


def test_worker_wait_counts_elapsed_time_and_does_not_repeat_for_vram(
    tmp_path, monkeypatch
) -> None:
    worker = _worker(tmp_path)
    job = {"id": "first", "target_date": DAY.isoformat(), "status": "open"}
    worker.store = Mock()
    worker.store.next_pipeline.return_value = job
    worker.service = Mock()
    worker.service.process_pipeline_stage.side_effect = [
        "review_open", "waiting_vram", "completed"
    ]
    clock = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(worker_module.time_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(worker_module.time_module, "sleep", sleep)

    assert worker.process_one_stage() == "review_open"
    clock[0] += 30
    assert worker.process_one_stage() == "waiting_vram"
    assert worker.process_one_stage() == "completed"
    assert sleeps == [60]
