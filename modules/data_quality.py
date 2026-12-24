"""Quality checks for normalized sensor data; values are reported, never changed."""

from collections import defaultdict
from datetime import date
import math
from statistics import quantiles
from typing import Any

import pyarrow as pa

from modules.data_model import INTERVAL_MINUTES
from modules.sensors import SENSORS, SensorKind

FAILURE_GAP_MINUTES = 60
FAILURE_MISSING_PERCENTAGE = 50.0


def _numeric_value(row: dict[str, Any]) -> int | float | None:
    if row["value_type"] == "int":
        return row["value_int"]
    if row["value_type"] == "float":
        return row["value_float"]
    return None


def _outliers(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    measured = [
        (row["_time"], _numeric_value(row))
        for row in rows
        if row["status"] == "measured" and _numeric_value(row) is not None
    ]
    non_finite = [
        {"time": timestamp.isoformat(), "value": "Infinity" if value > 0 else "-Infinity"}
        for timestamp, value in measured
        if isinstance(value, float) and math.isinf(value)
    ]
    finite = [
        (timestamp, value)
        for timestamp, value in measured
        if not isinstance(value, float) or math.isfinite(value)
    ]
    if len(finite) < 4:
        return non_finite
    quartile_values = quantiles([value for _, value in finite], n=4, method="inclusive")
    lower_quartile, upper_quartile = quartile_values[0], quartile_values[2]
    spread = upper_quartile - lower_quartile
    lower_fence = lower_quartile - 1.5 * spread
    upper_fence = upper_quartile + 1.5 * spread
    return non_finite + [
        {"time": timestamp.isoformat(), "value": value}
        for timestamp, value in finite
        if value < lower_fence or value > upper_fence
    ]


def _longest_missing_run(rows: list[dict[str, Any]]) -> int:
    longest = current = 0
    for row in rows:
        if row["status"] == "missing":
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest * INTERVAL_MINUTES


def build_data_quality_report(
    normalized_table: pa.Table, day: date, timezone_name: str
) -> dict[str, Any]:
    """Report coverage, gaps, outliers, and suspected outages per sensor."""
    rows_by_sensor: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in normalized_table.to_pylist():
        rows_by_sensor[row["entity_id"]].append(row)

    sensor_reports = []
    for sensor in SENSORS:
        rows = rows_by_sensor[sensor.entity_id]
        rows.sort(key=lambda row: row["_time"])
        if sensor.kind is SensorKind.EVENT:
            event_count = sum(len(row["event_values"] or []) for row in rows)
            sensor_reports.append(
                {
                    "sensor": sensor.entity_id,
                    "entity_type": sensor.entity_type,
                    "entity_name": sensor.entity_name,
                    "heating_circuit": sensor.heating_circuit,
                    "sensor_name": sensor.sensor_name,
                    "sensor_type": sensor.sensor_type,
                    "sensor_role": sensor.role,
                    "data_type": sensor.kind.value,
                    "quality_required": sensor.quality_required,
                    "records": event_count,
                    "expected_records": None,
                    "missing_count": None,
                    "missing_percentage": None,
                    "interpolated_count": None,
                    "interpolated_percentage": None,
                    "largest_gap_minutes": None,
                    "data_density_percentage": None,
                    "quality_score": None,
                    "outlier_count": None,
                    "outliers": [],
                    "type_mismatch_count": 0,
                    "sensor_failure_suspected": None,
                    "quality_note": "Event-driven sensor; absence of an event is not a missing sample.",
                }
            )
            continue

        expected_records = len(rows)
        missing_count = sum(row["status"] == "missing" for row in rows)
        interpolated_count = sum(row["status"] == "interpolated" for row in rows)
        missing_percentage = (
            round(100 * missing_count / expected_records, 2)
            if expected_records
            else 100.0
        )
        measured_count = sum(row["status"] == "measured" for row in rows)
        largest_gap = _longest_missing_run(rows)
        outliers = _outliers(rows) if sensor.kind is SensorKind.NUMERIC else []
        type_mismatches = [
            {"time": row["_time"].isoformat(), "value_type": row["value_type"]}
            for row in rows
            if row["type_mismatch"]
        ]
        sensor_reports.append(
            {
                "sensor": sensor.entity_id,
                "entity_type": sensor.entity_type,
                "entity_name": sensor.entity_name,
                "heating_circuit": sensor.heating_circuit,
                "sensor_name": sensor.sensor_name,
                "sensor_type": sensor.sensor_type,
                "sensor_role": sensor.role,
                "data_type": sensor.kind.value,
                "quality_required": sensor.quality_required,
                "records": measured_count,
                "expected_records": expected_records,
                "missing_count": missing_count,
                "missing_percentage": missing_percentage,
                "interpolated_count": interpolated_count,
                "interpolated_percentage": round(
                    100 * interpolated_count / expected_records, 2
                ) if expected_records else 0.0,
                "largest_gap_minutes": largest_gap,
                "data_density_percentage": round(
                    100 * measured_count / expected_records, 2
                ) if expected_records else 0.0,
                "quality_score": round(100 - missing_percentage, 2),
                "outlier_count": len(outliers),
                "outliers": outliers,
                "type_mismatch_count": len(type_mismatches),
                "type_mismatches": type_mismatches,
                "sensor_failure_suspected": (
                    missing_percentage >= FAILURE_MISSING_PERCENTAGE
                    or largest_gap >= FAILURE_GAP_MINUTES
                ),
            }
        )

    return {
        "date": day.isoformat(),
        "timezone": timezone_name,
        "interval_minutes": INTERVAL_MINUTES,
        "sensors": sensor_reports,
    }