import asyncio
from datetime import date, timedelta
import json
import math

import pyarrow.parquet as pq
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient
import pytest

import modules.visualization.app as visualization_app
from modules.data_quality import build_data_quality_report
from modules.pull_data import build_normalized_table, build_raw_table, day_bounds
from modules.sensors import SENSORS, SensorKind
from modules.visualization.app import create_app, enforce_retention
from modules.visualization.quality_gate import (
    evaluate_daily_artifacts,
    evaluate_quality_report,
)


TODAY = date(2026, 10, 25)


def _day_artifacts(
    data_root,
    reports_root,
    day: date,
    *,
    good_quality: bool,
    daily_report: bool = False,
    daily_json_report: bool = False,
) -> None:
    start, _ = day_bounds(day, "Europe/Berlin")
    records = []
    if good_quality:
        for sensor in SENSORS:
            if sensor.kind is SensorKind.EVENT:
                records.append(
                    {
                        "_time": start + timedelta(minutes=15),
                        "_field": "value",
                        "entity_id": sensor.entity_id,
                        "_value": True,
                    }
                )
                continue
            value = 21.0 if sensor.kind is SensorKind.NUMERIC else False
            for index in range(96):
                records.append(
                    {
                        "_time": start + timedelta(minutes=15 * index),
                        "_field": "value",
                        "entity_id": sensor.entity_id,
                        "_value": value,
                    }
                )
    normalized = build_normalized_table(records, day)
    quality = build_data_quality_report(normalized, day, "Europe/Berlin")
    day_data = data_root / day.isoformat()
    day_reports = reports_root / day.isoformat()
    day_data.mkdir(parents=True)
    day_reports.mkdir(parents=True)
    pq.write_table(normalized, day_data / "normalized_day.parquet")
    quality_path = day_reports / "data_quality_report.json"
    quality_path.write_text(json.dumps(quality), encoding="utf-8")
    if daily_report:
        daily_archive = reports_root / "daily"
        daily_archive.mkdir(parents=True)
        (daily_archive / f"{day.isoformat()}.md").write_text(
            "stored interpretation", encoding="utf-8"
        )
    if daily_json_report:
        (reports_root / f"daily_report_{day.isoformat()}.json").write_text(
            json.dumps({"status": "success", "ai_analysis": "daily JSON analysis"}),
            encoding="utf-8",
        )


def _app(data_root, reports_root):
    return create_app(
        data_root,
        reports_root,
        today_provider=lambda: TODAY,
        min_quality_score=70,
        max_missing_percentage=20,
    )


async def _get(app, path: str):
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        return await client.get(path)


async def _post(app, path: str, payload: dict[str, object]):
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        return await client.post(path, json=payload)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_retention_guard_rejects_requests_older_than_365_days() -> None:
    earliest_allowed = TODAY - timedelta(days=365)
    enforce_retention(earliest_allowed, today=TODAY)

    with pytest.raises(HTTPException) as error:
        enforce_retention(earliest_allowed - timedelta(days=1), today=TODAY)

    assert error.value.status_code == 422
    assert "365-day retention window" in error.value.detail


def test_missing_rate_threshold_marks_day_skipped_and_persists_status(tmp_path) -> None:
    report = {
        "sensors": [
            {
                "sensor": "configured-sensor",
                "entity_type": "ROOM",
                "entity_name": "zone_alpha",
                "sensor_name": "temperature",
                "expected_records": 100,
                "missing_count": 25,
                "missing_percentage": 25,
                "quality_score": 90,
            }
        ]
    }
    status = evaluate_quality_report(
        report,
        TODAY,
        min_quality_score=70,
        max_missing_percentage=20,
    )

    assert status.status == "skipped_low_quality"
    assert status.analysis_status == "skipped_low_quality"
    assert status.data_quality_score == 90
    assert status.missing_percentage == 25
    assert status.missing_by_sensor == [
        {
            "artifact": "normalized_day.parquet",
            "entity_type": "ROOM",
            "entity_name": "zone_alpha",
            "sensor": "temperature",
            "missing_count": 25,
            "expected_records": 100,
            "missing_percentage": 25.0,
            "quality_required": True,
        }
    ]
    assert any(
        "normalized_day.parquet" in reason and "25 of 100" in reason
        for reason in status.reasons
    )


def test_missing_presence_is_reported_but_not_quality_decisive() -> None:
    report = {
        "sensors": [
            {
                "sensor": "room-temperature-id",
                "entity_type": "ROOM",
                "entity_name": "room_alpha",
                "sensor_name": "temperature",
                "quality_required": True,
                "expected_records": 100,
                "missing_count": 5,
                "quality_score": 95,
            },
            {
                "sensor": "presence-id",
                "entity_type": "ENVIRONMENT",
                "entity_name": "occupancy",
                "sensor_name": "presence",
                "quality_required": False,
                "expected_records": 100,
                "missing_count": 100,
                "quality_score": 0,
            },
        ]
    }

    status = evaluate_quality_report(
        report,
        TODAY,
        min_quality_score=70,
        max_missing_percentage=20,
    )

    assert status.status == "ready"
    assert status.data_quality_score == 95
    assert status.missing_percentage == 5
    assert [item["sensor"] for item in status.missing_by_sensor] == [
        "temperature"
    ]
    assert status.missing_by_sensor[0]["missing_count"] == 5
    assert status.noncritical_missing_by_sensor[0]["sensor"] == "presence"
    assert status.noncritical_missing_by_sensor[0]["missing_count"] == 100


def test_legacy_quality_report_uses_registry_flag_when_field_is_absent() -> None:
    room_sensor = next(
        sensor
        for sensor in SENSORS
        if sensor.entity_type == "ROOM" and sensor.role == "temperature"
    )
    presence_sensor = next(sensor for sensor in SENSORS if sensor.role == "presence")
    report = {
        "sensors": [
            {
                "sensor": room_sensor.entity_id,
                "entity_type": "ROOM",
                "entity_name": room_sensor.entity_name,
                "sensor_name": room_sensor.sensor_name,
                "expected_records": 100,
                "missing_count": 5,
                "quality_score": 95,
            },
            {
                "sensor": presence_sensor.entity_id,
                "entity_type": "ENVIRONMENT",
                "entity_name": presence_sensor.entity_name,
                "sensor_name": presence_sensor.sensor_name,
                "expected_records": 100,
                "missing_count": 100,
                "quality_score": 0,
            },
        ]
    }

    status = evaluate_quality_report(
        report,
        TODAY,
        min_quality_score=70,
        max_missing_percentage=20,
    )

    assert status.status == "ready"
    assert status.missing_percentage == 5
    assert status.noncritical_missing_by_sensor[0]["sensor"] == "presence"
    assert status.noncritical_missing_by_sensor[0]["missing_count"] == 100


def test_daily_quality_gate_persists_missing_report_as_unavailable(tmp_path) -> None:
    reports_root = tmp_path / "reports"

    status = evaluate_daily_artifacts(reports_root, TODAY)

    assert status.status == "unavailable"
    assert status.analysis_status == "skipped_low_quality"
    assert (
        reports_root / TODAY.isoformat() / "visualization_status.json"
    ).is_file()


@pytest.mark.anyio
async def test_existing_fallback_interpretation_is_not_reported_as_pending(tmp_path) -> None:
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    day = TODAY - timedelta(days=1)
    _day_artifacts(data_root, reports_root, day, good_quality=True)
    period_start = (day - timedelta(days=day.weekday())).isoformat()
    period_end = (date.fromisoformat(period_start) + timedelta(days=6)).isoformat()
    week_dir = reports_root / period_end
    week_dir.mkdir(parents=True)
    (week_dir / "weekly_features.json").write_text(
        json.dumps(
            {
                "period": {
                    "start_date": period_start,
                    "end_date": period_end,
                }
            }
        ),
        encoding="utf-8",
    )
    (reports_root / f"weekly_report_{period_start}_bis_{period_end}.json").write_text(
        json.dumps({"status": "fallback"}), encoding="utf-8"
    )

    response = await _get(_app(data_root, reports_root), f"/api/day/{day.isoformat()}")

    assert response.status_code == 200
    assert response.json()["status"]["analysis_status"] == "analysis_fallback"


@pytest.mark.anyio
async def test_week_endpoint_maps_midweek_selection_to_monday_through_sunday(
    tmp_path,
) -> None:
    reports_root = tmp_path / "reports"
    selected_date = date(2026, 10, 14)
    period_start = date(2026, 10, 12)
    period_end = date(2026, 10, 18)
    week_dir = reports_root / period_end.isoformat()
    week_dir.mkdir(parents=True)
    (week_dir / "weekly_features.json").write_text(
        json.dumps(
            {
                "period": {
                    "start_date": period_start.isoformat(),
                    "end_date": period_end.isoformat(),
                    "days_included": 7,
                    "days_available": 7,
                },
                "weekly_quality": {
                    "overall_quality_score": 90,
                    "missing_percentage": 10,
                },
                "entities": [],
                "system_summary": {},
            }
        ),
        encoding="utf-8",
    )

    response = await _get(
        _app(tmp_path / "data", reports_root),
        f"/api/week/{selected_date.isoformat()}",
    )

    assert response.status_code == 200
    assert response.json()["period"] == {
        "start_date": "2026-10-12",
        "end_date": "2026-10-18",
        "days_included": 7,
        "days_available": 7,
    }


@pytest.mark.anyio
async def test_week_endpoint_allows_incomplete_current_calendar_week(tmp_path) -> None:
    selected_date = date(2026, 10, 20)
    reports_root = tmp_path / "reports"
    week_dir = reports_root / "2026-10-25"
    week_dir.mkdir(parents=True)
    (week_dir / "weekly_features.json").write_text(
        json.dumps(
            {
                "period": {
                    "start_date": "2026-10-19",
                    "end_date": "2026-10-25",
                    "days_included": 7,
                    "days_available": 2,
                },
                "weekly_quality": {
                    "overall_quality_score": 20,
                    "missing_percentage": 80,
                },
                "entities": [],
                "system_summary": {},
            }
        ),
        encoding="utf-8",
    )
    app = create_app(
        tmp_path / "data",
        reports_root,
        today_provider=lambda: selected_date,
        min_quality_score=70,
        max_missing_percentage=20,
    )

    response = await _get(app, f"/api/week/{selected_date.isoformat()}")

    assert response.status_code == 200
    assert response.json()["period"]["end_date"] == "2026-10-25"
    assert response.json()["warning"] == "Unzureichende Datenbasis"


@pytest.mark.anyio
async def test_day_endpoint_returns_normalized_series_and_persists_success_status(
    tmp_path,
) -> None:
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    _day_artifacts(
        data_root,
        reports_root,
        TODAY - timedelta(days=1),
        good_quality=True,
        daily_report=True,
    )
    app = _app(data_root, reports_root)

    response = await _get(app, f"/api/day/{(TODAY - timedelta(days=1)).isoformat()}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["warning"] is None
    assert payload["status"]["analysis_status"] == "analysis_success"
    assert "noncritical_missing_by_sensor" in payload["status"]
    assert payload["series"]
    assert all("entity_name" in item and "sensor_name" in item for item in payload["series"])
    assert payload["interpretation"] == "stored interpretation"
    status_path = (
        reports_root
        / (TODAY - timedelta(days=1)).isoformat()
        / "visualization_status.json"
    )
    assert status_path.is_file()


@pytest.mark.anyio
async def test_day_endpoint_reads_date_keyed_daily_interpretation(tmp_path) -> None:
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    day = TODAY - timedelta(days=1)
    _day_artifacts(data_root, reports_root, day, good_quality=True, daily_json_report=True)

    response = await _get(_app(data_root, reports_root), f"/api/day/{day.isoformat()}")

    assert response.status_code == 200
    assert response.json()["status"]["analysis_status"] == "analysis_success"
    assert response.json()["interpretation"] == "daily JSON analysis"


@pytest.mark.anyio
async def test_day_endpoint_includes_heating_intervals_for_chart(tmp_path) -> None:
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    day = TODAY - timedelta(days=1)
    _day_artifacts(data_root, reports_root, day, good_quality=True)
    intervals = [{
        "heating_signal": "heatpump.heat_request",
        "start": "2026-10-24T06:00:00+02:00",
        "end": "2026-10-24T07:30:00+02:00",
        "end_reason_code": "room_off",
        "end_reason": "Raumtemperatur erreicht",
        "continues_at_day_end": False,
    }]
    feature_path = reports_root / day.isoformat() / "daily_features.json"
    feature_path.write_text(
        json.dumps({"date": day.isoformat(), "system_patterns": {"heating_request_intervals": intervals}}),
        encoding="utf-8",
    )

    response = await _get(_app(data_root, reports_root), f"/api/day/{day.isoformat()}")

    assert response.status_code == 200
    assert response.json()["daily_features"]["system_patterns"]["heating_request_intervals"] == intervals


@pytest.mark.anyio
async def test_day_endpoint_serves_separate_room_response_interpretation(tmp_path) -> None:
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    day = TODAY - timedelta(days=1)
    _day_artifacts(data_root, reports_root, day, good_quality=True)
    (reports_root / f"room_response_report_{day.isoformat()}.json").write_text(
        json.dumps({"status": "success", "ai_analysis": "Raumkurven verglichen."}),
        encoding="utf-8",
    )

    response = await _get(_app(data_root, reports_root), f"/api/day/{day.isoformat()}")

    assert response.status_code == 200
    assert response.json()["room_response_interpretation"] == "Raumkurven verglichen."


@pytest.mark.anyio
async def test_low_quality_day_warns_and_hides_existing_interpretation(tmp_path) -> None:
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    day = TODAY - timedelta(days=1)
    _day_artifacts(data_root, reports_root, day, good_quality=False, daily_report=True)
    (reports_root / f"room_response_report_{day.isoformat()}.json").write_text(
        json.dumps({"status": "success", "ai_analysis": "must be hidden"}),
        encoding="utf-8",
    )
    app = _app(data_root, reports_root)

    response = await _get(app, f"/api/day/{day.isoformat()}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["warning"] == "Unzureichende Datenbasis"
    assert payload["status"]["analysis_status"] == "skipped_low_quality"
    assert payload["interpretation"] is None
    assert payload["room_response_interpretation"] is None


@pytest.mark.anyio
async def test_day_and_week_routes_enforce_retention_before_file_access(tmp_path) -> None:
    app = _app(tmp_path / "data", tmp_path / "reports")
    old_day = TODAY - timedelta(days=366)

    day_response = await _get(app, f"/api/day/{old_day.isoformat()}")
    week_response = await _get(app, f"/api/week/{old_day.isoformat()}")

    assert day_response.status_code == 422
    assert week_response.status_code == 422
    assert "365-day retention window" in day_response.json()["detail"]


@pytest.mark.anyio
async def test_history_records_low_quality_status_and_week_suppresses_report(tmp_path) -> None:
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    day = TODAY - timedelta(days=1)
    _day_artifacts(data_root, reports_root, day, good_quality=False)
    period_start = day - timedelta(days=day.weekday())
    period_end = period_start + timedelta(days=6)
    week_dir = reports_root / period_end.isoformat()
    week_dir.mkdir(parents=True, exist_ok=True)
    (week_dir / "weekly_features.json").write_text(
        json.dumps(
            {
                "period": {
                    "start_date": period_start.isoformat(),
                    "end_date": period_end.isoformat(),
                    "days_included": 7,
                    "days_available": 7,
                },
                "weekly_quality": {
                    "overall_quality_score": 40,
                    "missing_percentage": 40,
                },
                "entities": [],
                "system_summary": {},
            }
        ),
        encoding="utf-8",
    )
    (reports_root / f"weekly_report_{period_start.isoformat()}_bis_{period_end.isoformat()}.json").write_text(
        json.dumps({"status": "success", "ai_analysis": "must be hidden"}),
        encoding="utf-8",
    )
    app = _app(data_root, reports_root)

    history_response = await _get(
        app, f"/api/history?start_date={day.isoformat()}&end_date={day.isoformat()}"
    )
    week_response = await _get(app, f"/api/week/{day.isoformat()}")

    assert history_response.status_code == 200
    assert history_response.json()["days"][0]["analysis_status"] == "skipped_low_quality"
    assert week_response.status_code == 200
    assert week_response.json()["status"] == "skipped_low_quality"
    assert week_response.json()["interpretation"] is None


@pytest.mark.anyio
async def test_dashboard_root_serves_local_ui(tmp_path) -> None:
    response = await _get(_app(tmp_path / "data", tmp_path / "reports"), "/")

    assert response.status_code == 200
    assert "Home Energy" in response.text
    assert 'rel="icon" type="image/svg+xml" href="/favicon.svg"' in response.text
    assert "Vorige Kalenderwoche aktualisieren" in response.text
    assert "Aktuelle Kalenderwoche aktualisieren" in response.text
    assert 'data-chart-view="overall"' in response.text
    assert 'data-chart-view="room-response"' in response.text
    assert "Raumreaktion · 02–09 Uhr" in response.text


@pytest.mark.anyio
async def test_favicon_routes_serve_icon_and_handle_legacy_ico_request(tmp_path) -> None:
    app = _app(tmp_path / "data", tmp_path / "reports")

    svg_response = await _get(app, "/favicon.svg")
    ico_response = await _get(app, "/favicon.ico")

    assert svg_response.status_code == 200
    assert svg_response.headers["content-type"] == "image/svg+xml"
    assert "<svg" in svg_response.text
    assert ico_response.status_code == 204


@pytest.mark.anyio
async def test_refresh_week_endpoint_queues_job_and_rejects_future_week(
    tmp_path, monkeypatch
) -> None:
    refresh_calls = []

    def fake_refresh(week_of, *, today, on_progress):
        refresh_calls.append((week_of, today))
        on_progress("Test refresh läuft")
        return date(2026, 10, 19), date(2026, 10, 25)

    monkeypatch.setattr(visualization_app, "run_week_refresh", fake_refresh)
    app = _app(tmp_path / "data", tmp_path / "reports")

    future = await _post(app, "/api/refresh-week", {"week_of": "2026-10-26"})
    assert future.status_code == 422

    response = await _post(app, "/api/refresh-week", {"week_of": "2026-10-19"})
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    for _ in range(20):
        status = await _get(app, f"/api/refresh-week/{job_id}")
        if status.json()["status"] == "completed":
            break
        await asyncio.sleep(0.01)

    assert status.json()["status"] == "completed"
    assert refresh_calls == [(date(2026, 10, 19), TODAY)]


@pytest.mark.anyio
async def test_refresh_week_endpoint_rejects_non_loopback_requests(tmp_path) -> None:
    app = _app(tmp_path / "data", tmp_path / "reports")
    async with AsyncClient(
        transport=ASGITransport(app=app, client=("203.0.113.8", 43000)),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/refresh-week", json={"week_of": "2026-10-19"}
        )

    assert response.status_code == 403


@pytest.mark.anyio
async def test_day_endpoint_serializes_nonfinite_raw_values_as_null(tmp_path) -> None:
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    day = TODAY - timedelta(days=1)
    _day_artifacts(data_root, reports_root, day, good_quality=False)
    sensor = next(sensor for sensor in SENSORS if sensor.kind is SensorKind.NUMERIC)
    timestamp, _ = day_bounds(day, "Europe/Berlin")
    raw_table = build_raw_table(
        [
            {
                "_time": timestamp,
                "_field": "value",
                "entity_id": sensor.entity_id,
                "_value": math.nan,
            }
        ]
    )
    pq.write_table(raw_table, data_root / day.isoformat() / "raw_day.parquet")

    response = await _get(
        _app(data_root, reports_root), f"/api/day/{day.isoformat()}"
    )

    assert response.status_code == 200
    assert response.json()["raw_records"][0]["value"] is None