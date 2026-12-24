from datetime import date, timedelta
import json
import math

from modules.data_quality import build_data_quality_report
from modules.pull_data import build_normalized_table, day_bounds
from modules.sensors import SENSORS, SensorKind


def _sensor_id(*, role: str | None = None, kind: SensorKind | None = None) -> str:
    return next(
        sensor.entity_id
        for sensor in SENSORS
        if (role is None or sensor.role == role)
        and (kind is None or sensor.kind is kind)
    )


def test_quality_reports_missing_data_outliers_and_event_non_applicability() -> None:
    day = date(2026, 1, 15)
    start, _ = day_bounds(day, "Europe/Berlin")
    room_temperature_id = _sensor_id(role="temperature")
    event_sensor_id = _sensor_id(kind=SensorKind.EVENT)
    records = [
        {
            "_time": start + timedelta(minutes=15 * index),
            "_field": "value",
            "entity_id": room_temperature_id,
            "_value": 10.0 if index < 95 else 1000.0,
        }
        for index in range(96)
    ]
    table = build_normalized_table(records, day)

    report = build_data_quality_report(table, day, "Europe/Berlin")
    sensors = {item["sensor"]: item for item in report["sensors"]}
    temperature = sensors[room_temperature_id]
    event = sensors[event_sensor_id]

    assert temperature["records"] == 96
    assert temperature["missing_count"] == 0
    assert temperature["missing_percentage"] == 0.0
    assert temperature["outlier_count"] == 1
    assert temperature["type_mismatch_count"] == 0
    assert temperature["quality_score"] == 100.0
    assert event["missing_count"] is None
    assert event["sensor_failure_suspected"] is None


def test_quality_counts_missing_slots_without_dropping_them() -> None:
    day = date(2026, 1, 15)
    start, _ = day_bounds(day, "Europe/Berlin")
    temperature_id = _sensor_id(role="temperature")
    records = [
        {
            "_time": start + timedelta(hours=2),
            "_field": "value",
            "entity_id": temperature_id,
            "_value": 20.0,
        }
    ]

    report = build_data_quality_report(
        build_normalized_table(records, day), day, "Europe/Berlin"
    )
    temperature = next(
        item for item in report["sensors"] if item["sensor"] == temperature_id
    )

    assert temperature["records"] == 1
    assert temperature["missing_count"] == 8
    assert temperature["missing_percentage"] == 8.33
    assert temperature["largest_gap_minutes"] == 120
    assert temperature["sensor_failure_suspected"] is True


def test_quality_does_not_flag_unchanged_state_as_sensor_failure() -> None:
    day = date(2026, 1, 15)
    start, _ = day_bounds(day, "Europe/Berlin")
    temperature_id = _sensor_id(role="temperature")
    report = build_data_quality_report(
        build_normalized_table(
            [{"_time": start, "_field": "value", "entity_id": temperature_id, "_value": 20.0}],
            day,
        ),
        day,
        "Europe/Berlin",
    )
    temperature = next(
        item for item in report["sensors"] if item["sensor"] == temperature_id
    )

    assert temperature["records"] == 1
    assert temperature["missing_count"] == 0
    assert temperature["interpolated_count"] == 95
    assert temperature["sensor_failure_suspected"] is False


def test_quality_flags_unknown_leading_gap_without_prior_state() -> None:
    day = date(2026, 1, 15)
    start, _ = day_bounds(day, "Europe/Berlin")
    temperature_id = _sensor_id(role="temperature")
    report = build_data_quality_report(
        build_normalized_table(
            [{
                "_time": start + timedelta(hours=2),
                "_field": "value",
                "entity_id": temperature_id,
                "_value": 20.0,
            }],
            day,
        ),
        day,
        "Europe/Berlin",
    )
    temperature = next(
        item for item in report["sensors"] if item["sensor"] == temperature_id
    )

    assert temperature["missing_count"] == 8
    assert temperature["sensor_failure_suspected"] is True


def test_infinite_numeric_value_is_reported_as_json_safe_outlier() -> None:
    day = date(2026, 1, 15)
    start, _ = day_bounds(day, "Europe/Berlin")
    room_temperature_id = _sensor_id(role="temperature")
    records = [
        {
            "_time": start + timedelta(minutes=15 * index),
            "_field": "value",
            "entity_id": room_temperature_id,
            "_value": math.inf if index == 95 else 10.0,
        }
        for index in range(96)
    ]

    report = build_data_quality_report(
        build_normalized_table(records, day), day, "Europe/Berlin"
    )
    temperature = next(
        item for item in report["sensors"] if item["sensor"] == room_temperature_id
    )

    assert temperature["outliers"][-1]["value"] == "Infinity"
    assert temperature["outlier_count"] == 1
    json.dumps(report, allow_nan=False)