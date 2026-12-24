from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from modules import week_refresh


def test_week_refresh_range_covers_previous_calendar_week() -> None:
    start, end = week_refresh.week_refresh_range(
        date(2026, 11, 18), today=date(2026, 11, 29)
    )

    assert (start, end) == (date(2026, 11, 16), date(2026, 11, 22))


def test_current_week_refresh_stops_at_today_and_never_targets_future(
    tmp_path, monkeypatch
) -> None:
    calls = []

    def fake_run(command, *, cwd, check):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(week_refresh.subprocess, "run", fake_run)
    today = date(2026, 11, 26)

    start, end = week_refresh.run_week_refresh(
        date(2026, 11, 23),
        today=today,
        data_root=tmp_path / "data",
        reports_root=tmp_path / "reports",
    )

    assert (start, end) == (date(2026, 11, 23), today)
    pull_commands = [
        command for command in calls if command[2:4] == ["modules.pull_data", "--day"]
    ]
    assert [date.fromisoformat(command[4]) for command in pull_commands] == [
        today - timedelta(days=3),
        today - timedelta(days=2),
        today - timedelta(days=1),
        today,
    ]
    assert all("--refresh-from-influx" not in command for command in pull_commands)
    assert sum("modules.weekly_aggregation.aggregation" in command for command in calls) == 1
    assert sum("--weekly-features" in command for command in calls) == 1


def test_week_refresh_uses_refresh_mode_for_archived_days_and_rejects_future_week(
    tmp_path, monkeypatch
) -> None:
    data_root = tmp_path / "data"
    first_day = data_root / "2026-11-16"
    first_day.mkdir(parents=True)
    (first_day / "raw_day.parquet").touch()
    calls = []

    def fake_run(command, *, cwd, check):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(week_refresh.subprocess, "run", fake_run)
    week_refresh.run_week_refresh(
        date(2026, 11, 18),
        today=date(2026, 11, 29),
        data_root=data_root,
        reports_root=tmp_path / "reports",
    )

    first_pull = next(
        command
        for command in calls
        if command[2:4] == ["modules.pull_data", "--day"]
    )
    assert first_pull[4] == "2026-11-16"
    assert "--refresh-from-influx" in first_pull

    with pytest.raises(ValueError, match="future"):
        week_refresh.week_refresh_range(
            date(2026, 11, 30), today=date(2026, 11, 29)
        )


def test_week_refresh_refuses_an_incomplete_existing_archive(tmp_path) -> None:
    (tmp_path / "data" / "2026-11-16").mkdir(parents=True)

    with pytest.raises(week_refresh.WeekRefreshError, match="no raw_day.parquet"):
        week_refresh.run_week_refresh(
            date(2026, 11, 16),
            today=date(2026, 11, 22),
            data_root=tmp_path / "data",
            reports_root=tmp_path / "reports",
        )
