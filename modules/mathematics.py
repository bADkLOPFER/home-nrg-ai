"""Compute daily features using only normalized Parquet and its quality report."""

import argparse
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
import json
import logging
import math
from pathlib import Path
import statistics
from typing import Any
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)
VALID_STATES = {"measured", "interpolated"}
HEATING_END_REASONS = {
    "off": "ausgeschaltet",
    "flow_off": "Umwälzung aus",
    "temporary_off": "Warmwasser Vorrang",
    "room_off": "Raumtemperatur erreicht",
    "outdoor_off": "Außentemperatur warm",
    "inflow_off": "Quellenpumpe aus",
}
INACTIVE_HEATING_STATES = set(HEATING_END_REASONS)


def _heating_active_value(row: dict[str, Any]) -> bool | None:
    if row.get("type_mismatch"):
        return None
    if row.get("value_type") == "bool":
        return row.get("value_bool")
    if row.get("value_type") == "string":
        state = row.get("value_string")
        if state == "on":
            return True
        if state in INACTIVE_HEATING_STATES:
            return False
    return None


def _state_distribution(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    state_rows = [
        row
        for row in rows
        if row.get("status") in VALID_STATES
        and not row.get("type_mismatch")
        and row.get("value_type") == "string"
        and isinstance(row.get("value_string"), str)
    ]
    if not state_rows:
        return None

    state_summaries = []
    for state in sorted({row["value_string"] for row in state_rows}):
        matching = [row for row in state_rows if row["value_string"] == state]
        measured_count = sum(row["status"] == "measured" for row in matching)
        interpolated_count = sum(
            row["status"] == "interpolated" for row in matching
        )
        state_summaries.append(
            {
                "state": state,
                "interval_count": len(matching),
                "share": round(len(matching) / len(state_rows), 4),
                "measured_count": measured_count,
                "carried_forward_count": interpolated_count,
            }
        )
    return {
        "records_used": len(state_rows),
        "measured_records": sum(row["status"] == "measured" for row in state_rows),
        "carried_forward_records": sum(
            row["status"] == "interpolated" for row in state_rows
        ),
        "states": state_summaries,
    }


def _heating_request_intervals(
    rows: list[dict[str, Any]], timezone_name: str
) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: row["_time"])
    states = []
    for row in ordered:
        state = row.get("value_string")
        if (
            row.get("status") not in VALID_STATES
            or row.get("type_mismatch")
            or not isinstance(state, str)
        ):
            continue
        if not states or states[-1]["state"] != state:
            states.append({"state": state, "time": row["_time"]})

    intervals = []
    for index, item in enumerate(states):
        if item["state"] != "on":
            continue
        end_state = states[index + 1]["state"] if index + 1 < len(states) else None
        end_time = states[index + 1]["time"] if index + 1 < len(states) else None
        intervals.append(
            {
                "start": item["time"].astimezone(ZoneInfo(timezone_name)).isoformat(),
                "end": end_time.astimezone(ZoneInfo(timezone_name)).isoformat()
                if end_time is not None
                else None,
                "end_reason_code": end_state,
                "end_reason": HEATING_END_REASONS.get(end_state),
                "continues_at_day_end": end_state is None,
            }
        )
    return intervals


def _quality_context(
    sensor_ids: set[str], quality_by_sensor: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    quality_items = []
    for sensor_id in sorted(sensor_ids):
        try:
            quality_items.append(quality_by_sensor[sensor_id])
        except KeyError as error:
            raise ValueError(
                f"Quality report has no entry for normalized sensor {sensor_id!r}"
            ) from error

    if not quality_items:
        return {
            "data_quality_score": None,
            "missing_percentage": None,
            "interpolated_percentage": None,
        }

    applicable = [
        item for item in quality_items if item.get("expected_records") is not None
    ]
    expected_total = sum(item["expected_records"] for item in applicable)
    if expected_total == 0:
        return {
            "data_quality_score": None,
            "missing_percentage": None,
            "interpolated_percentage": None,
        }

    missing_total = sum(item.get("missing_count") or 0 for item in applicable)
    interpolated_total = sum(
        item.get("interpolated_count") or 0 for item in applicable
    )
    score_total = sum(
        (item.get("quality_score") or 0) * item["expected_records"]
        for item in applicable
    )
    return {
        "data_quality_score": round(score_total / expected_total, 2),
        "missing_percentage": round(100 * missing_total / expected_total, 2),
        "interpolated_percentage": round(
            100 * interpolated_total / expected_total, 2
        ),
    }


def _metric(
    value: Any,
    records_used: int,
    sensor_ids: set[str],
    quality_by_sensor: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "value": value,
        "records_used": records_used,
        **_quality_context(sensor_ids, quality_by_sensor),
    }


def _numeric_value(row: dict[str, Any]) -> int | float | None:
    if row["status"] not in VALID_STATES:
        return None
    if row["value_type"] == "int":
        value = row["value_int"]
    elif row["value_type"] == "float":
        value = row["value_float"]
    else:
        return None
    if value is None or not math.isfinite(value):
        return None
    return value


def _measured_numeric_value(row: dict[str, Any]) -> float | None:
    if row["status"] not in VALID_STATES or row["type_mismatch"]:
        return None
    if row["value_type"] == "int":
        value = row["value_int"]
    elif row["value_type"] == "float":
        value = row["value_float"]
    else:
        return None
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _last_measured_counter(
    rows: list[dict[str, Any]], role: str
) -> tuple[dict[str, Any] | None, float | None]:
    candidates = [
        (row, _measured_numeric_value(row))
        for row in rows
        if row.get("sensor_role") == role and row.get("status") == "measured"
    ]
    measured = [(row, value) for row, value in candidates if value is not None]
    return max(measured, key=lambda item: item[0]["_time"]) if measured else (None, None)


def _heat_pump_energy_features(
    rows: list[dict[str, Any]],
    previous_rows: list[dict[str, Any]],
    quality_by_sensor: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    counter_roles = {
        "electricity_consumption": "electrical_energy_consumption_counter",
        "thermal_energy": "thermal_energy_counter",
    }
    deltas: dict[str, float | None] = {}
    statuses: dict[str, str] = {}
    sensor_ids_by_metric: dict[str, set[str]] = {}

    for metric_name, role in counter_roles.items():
        current_row, current_value = _last_measured_counter(rows, role)
        previous_row, previous_value = _last_measured_counter(previous_rows, role)
        sensor_ids = {
            row["entity_id"] for row in rows if row.get("sensor_role") == role
        }
        sensor_ids_by_metric[metric_name] = sensor_ids
        if current_row is None or current_value is None:
            deltas[metric_name] = None
            statuses[metric_name] = "missing_current_reading"
        elif previous_row is None or previous_value is None:
            deltas[metric_name] = None
            statuses[metric_name] = "missing_previous_reading"
        elif current_value < previous_value:
            deltas[metric_name] = None
            statuses[metric_name] = "counter_decreased"
        else:
            deltas[metric_name] = current_value - previous_value
            statuses[metric_name] = "ok"

    electricity = deltas["electricity_consumption"]
    thermal_energy = deltas["thermal_energy"]
    efficiency = (
        round(thermal_energy / electricity, 4)
        if thermal_energy is not None and electricity is not None and electricity > 0
        else None
    )
    sensor_ids_by_metric["cop"] = (
        sensor_ids_by_metric["electricity_consumption"]
        | sensor_ids_by_metric["thermal_energy"]
    )
    statuses["cop"] = (
        "ok" if efficiency is not None else "zero_or_missing_energy_delta"
    )

    return {
        "electricity_consumption": _metric(
            electricity,
            int(electricity is not None),
            sensor_ids_by_metric["electricity_consumption"],
            quality_by_sensor,
        ),
        "thermal_energy": _metric(
            thermal_energy,
            int(thermal_energy is not None),
            sensor_ids_by_metric["thermal_energy"],
            quality_by_sensor,
        ),
        "cop": _metric(
            efficiency,
            int(efficiency is not None),
            sensor_ids_by_metric["cop"],
            quality_by_sensor,
        ),
        "counter_status": statuses,
    }


def _context_sensor_features(
    rows: list[dict[str, Any]], quality_by_sensor: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    values = [_numeric_value(row) for row in rows]
    samples = [value for value in values if value is not None]
    sensor_ids = {row["entity_id"] for row in rows}
    records_used = len(samples)
    return {
        "minimum": _metric(min(samples) if samples else None, records_used, sensor_ids, quality_by_sensor),
        "maximum": _metric(max(samples) if samples else None, records_used, sensor_ids, quality_by_sensor),
        "mean": _metric(statistics.mean(samples) if samples else None, records_used, sensor_ids, quality_by_sensor),
    }


def _outdoor_day_profile(
    outdoor_by_time: dict[datetime, float], timezone_name: str
) -> dict[str, float | None]:
    zone = ZoneInfo(timezone_name)

    def at(hour: int) -> float | None:
        for timestamp, value in outdoor_by_time.items():
            local = timestamp.astimezone(zone)
            if local.hour == hour and local.minute == 0:
                return round(value, 3)
        return None

    morning, afternoon = at(6), at(15)
    return {
        "temperature_0600_c": morning,
        "temperature_1500_c": afternoon,
        "rise_0600_to_1500_c": round(afternoon - morning, 3)
        if morning is not None and afternoon is not None
        else None,
    }


def _room_reference_comparisons(
    rows: list[dict[str, Any]], timezone_name: str
) -> list[dict[str, Any]]:
    sensors: dict[tuple[str, str, str], dict[datetime, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row["entity_type"] == "ROOM" and row["sensor_role"] in {
            "temperature",
            "reference_temperature",
        }:
            sensors[(row["entity_name"], row["sensor_role"], row["sensor_name"])][
                row["_time"]
            ] = row

    zone = ZoneInfo(timezone_name)
    comparisons = []
    for (room, role, reference_name), reference_rows in sorted(sensors.items()):
        if role != "reference_temperature":
            continue
        for (primary_room, primary_role, primary_name), primary_rows in sorted(
            sensors.items()
        ):
            if primary_room != room or primary_role != "temperature":
                continue

            def summarize(night_only: bool) -> dict[str, Any]:
                eligible = []
                for timestamp in primary_rows:
                    hour = timestamp.astimezone(zone).hour
                    if not night_only or hour >= 22 or hour < 6:
                        eligible.append(timestamp)
                pairs = []
                for timestamp in eligible:
                    reference = reference_rows.get(timestamp)
                    if reference is None:
                        continue
                    primary = primary_rows[timestamp]
                    primary_value = _measured_numeric_value(primary)
                    reference_value = _measured_numeric_value(reference)
                    if primary_value is not None and reference_value is not None:
                        pairs.append((primary, reference, primary_value, reference_value))
                differences = [primary - reference for _, _, primary, reference in pairs]
                return {
                    "expected_intervals": len(eligible),
                    "paired_intervals": len(pairs),
                    "both_measured_intervals": sum(
                        primary["status"] == reference["status"] == "measured"
                        for primary, reference, _, _ in pairs
                    ),
                    "carried_forward_intervals": sum(
                        primary["status"] == "interpolated"
                        or reference["status"] == "interpolated"
                        for primary, reference, _, _ in pairs
                    ),
                    "mean_control_temperature_c": (
                        round(statistics.mean(p[2] for p in pairs), 3) if pairs else None
                    ),
                    "mean_reference_temperature_c": (
                        round(statistics.mean(p[3] for p in pairs), 3) if pairs else None
                    ),
                    "mean_control_minus_reference_c": (
                        round(statistics.mean(differences), 3) if differences else None
                    ),
                    "median_control_minus_reference_c": (
                        round(statistics.median(differences), 3) if differences else None
                    ),
                    "minimum_control_minus_reference_c": (
                        round(min(differences), 3) if differences else None
                    ),
                    "maximum_control_minus_reference_c": (
                        round(max(differences), 3) if differences else None
                    ),
                }

            comparisons.append(
                {
                    "room": room,
                    "control_sensor": primary_name,
                    "reference_sensor": reference_name,
                    "all_day": summarize(False),
                    "non_usage_2200_0600": summarize(True),
                }
            )
    return comparisons


def _hourly_profile(
    measured_by_role: dict[tuple[str, str, str], dict[datetime, float]],
    heating_signals: dict[str, dict[datetime, bool]],
    outdoor_by_time: dict[datetime, float],
    timezone_name: str,
) -> list[dict[str, Any]]:
    """Hourly local-time means of the curves relevant for heating-curve review."""
    zone = ZoneInfo(timezone_name)
    buckets: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    technical_columns = {
        "flow_temperature": "flow_c",
        "return_temperature": "return_c",
        "selected_target_temperature": "return_target_c",
        "compressor_speed": "compressor_speed_pct",
    }
    for timestamp, value in outdoor_by_time.items():
        buckets[timestamp.astimezone(zone).hour]["outdoor_c"].append(value)
    for (entity_type, entity_name, role), values in measured_by_role.items():
        if entity_type == "TECHNICAL" and role in technical_columns:
            for timestamp, value in values.items():
                buckets[timestamp.astimezone(zone).hour][technical_columns[role]].append(value)
        elif entity_type == "ROOM" and role == "temperature":
            for timestamp, value in values.items():
                buckets[timestamp.astimezone(zone).hour][f"room:{entity_name}"].append(value)
    for (entity_type, entity_name, role), flow_values in measured_by_role.items():
        if entity_type != "TECHNICAL" or role != "flow_temperature":
            continue
        return_values = measured_by_role.get((entity_type, entity_name, "return_temperature"), {})
        for timestamp in flow_values.keys() & return_values.keys():
            buckets[timestamp.astimezone(zone).hour]["delta_t_c"].append(
                flow_values[timestamp] - return_values[timestamp]
            )
    for state_by_time in heating_signals.values():
        for timestamp, state in state_by_time.items():
            buckets[timestamp.astimezone(zone).hour]["heat_request_share"].append(
                1.0 if state else 0.0
            )

    def mean(bucket: dict[str, list[float]], key: str, digits: int = 1) -> float | None:
        values = bucket.get(key)
        return round(statistics.mean(values), digits) if values else None

    return [
        {
            "hour": hour,
            "outdoor_c": mean(bucket, "outdoor_c"),
            "flow_c": mean(bucket, "flow_c"),
            "return_c": mean(bucket, "return_c"),
            "delta_t_c": mean(bucket, "delta_t_c"),
            "return_target_c": mean(bucket, "return_target_c"),
            "compressor_speed_pct": mean(bucket, "compressor_speed_pct"),
            "heat_request_share": mean(bucket, "heat_request_share", 2),
            "rooms": {
                key.removeprefix("room:"): mean(bucket, key)
                for key in sorted(bucket)
                if key.startswith("room:")
            },
        }
        for hour, bucket in sorted(buckets.items())
    ]


def _interpolated_curve_return(
    outdoor_temperature: float, points: list[tuple[float, float]]
) -> float | None:
    if not points or outdoor_temperature < points[0][0] or outdoor_temperature > points[-1][0]:
        return None
    for (outdoor_low, return_low), (outdoor_high, return_high) in zip(
        points, points[1:]
    ):
        if outdoor_low <= outdoor_temperature <= outdoor_high:
            fraction = (outdoor_temperature - outdoor_low) / (
                outdoor_high - outdoor_low
            )
            return return_low + fraction * (return_high - return_low)
    return None


def _configured_heating_curve(curve_config: dict[str, Any]) -> dict[str, Any]:
    points = sorted(
        (float(point[0]), float(point[1]))
        for point in curve_config.get("points", [])
        if isinstance(point, (list, tuple)) and len(point) == 2
    )
    if len(points) < 2:
        return {}
    return {
        "maximum_return_temperature_c": curve_config.get(
            "maximum_return_temperature_c"
        ),
        "points": [
            {"outdoor_c": outdoor, "return_c": return_temperature}
            for outdoor, return_temperature in points
        ],
    }


def _heating_curve_comparison(
    measured_by_role: dict[tuple[str, str, str], dict[datetime, float]],
    heating_signals: dict[str, dict[datetime, bool]],
    outdoor_by_time: dict[datetime, float],
    curve_config: dict[str, Any],
) -> list[dict[str, Any]]:
    configured_curve = _configured_heating_curve(curve_config)
    points = [
        (point["outdoor_c"], point["return_c"])
        for point in configured_curve.get("points", [])
    ]
    if len(points) < 2:
        return []

    return_entities = sorted(
        {
            entity_name
            for entity_type, entity_name, role in measured_by_role
            if entity_type == "TECHNICAL" and role == "return_temperature"
        }
    )
    comparisons = []

    def summarize(samples: list[tuple[float, float, float]]) -> dict[str, Any]:
        return {
            "sample_count": len(samples),
            "mean_actual_return_c": round(statistics.mean(item[0] for item in samples), 3)
            if samples
            else None,
            "mean_expected_return_c": round(statistics.mean(item[1] for item in samples), 3)
            if samples
            else None,
            "mean_deviation_c": round(statistics.mean(item[2] for item in samples), 3)
            if samples
            else None,
            "median_deviation_c": round(statistics.median(item[2] for item in samples), 3)
            if samples
            else None,
        }

    def summarize_compressor_speed(speeds: list[float]) -> dict[str, Any]:
        positive_speeds = [speed for speed in speeds if speed > 0]
        return {
            "compressor_speed_sample_count": len(speeds),
            "mean_compressor_speed_pct": round(statistics.mean(speeds), 3)
            if speeds
            else None,
            "minimum_nonzero_compressor_speed_pct": round(min(positive_speeds), 3)
            if positive_speeds
            else None,
            "maximum_compressor_speed_pct": round(max(speeds), 3)
            if speeds
            else None,
        }

    for entity_name in return_entities:
        return_values = measured_by_role.get(
            ("TECHNICAL", entity_name, "return_temperature"), {}
        )
        compressor_speed_values = measured_by_role.get(
            ("TECHNICAL", entity_name, "compressor_speed"), {}
        )
        for signal_name, state_by_time in heating_signals.items():
            samples_by_band: list[list[tuple[float, float, float]]] = [
                [] for _ in range(len(points) - 1)
            ]
            compressor_speeds_by_band: list[list[float]] = [
                [] for _ in range(len(points) - 1)
            ]
            out_of_range_count = 0
            for timestamp in return_values.keys() & outdoor_by_time.keys() & state_by_time.keys():
                if not state_by_time[timestamp]:
                    continue
                outdoor_temperature = outdoor_by_time[timestamp]
                expected_return = _interpolated_curve_return(outdoor_temperature, points)
                if expected_return is None:
                    out_of_range_count += 1
                    continue
                band_index = next(
                    (
                        index
                        for index, (outdoor_low, outdoor_high) in enumerate(
                            zip(points, points[1:])
                        )
                        if outdoor_low[0] <= outdoor_temperature < outdoor_high[0]
                        or (
                            index == len(points) - 2
                            and outdoor_temperature == outdoor_high[0]
                        )
                    ),
                    None,
                )
                if band_index is None:
                    out_of_range_count += 1
                    continue
                actual_return = return_values[timestamp]
                samples_by_band[band_index].append(
                    (actual_return, expected_return, actual_return - expected_return)
                )
                if timestamp in compressor_speed_values:
                    compressor_speeds_by_band[band_index].append(
                        compressor_speed_values[timestamp]
                    )

            all_samples = [
                sample for band_samples in samples_by_band for sample in band_samples
            ]
            all_compressor_speeds = [
                speed
                for band_speeds in compressor_speeds_by_band
                for speed in band_speeds
            ]
            comparisons.append(
                {
                    "heat_pump": entity_name,
                    "heating_signal": signal_name,
                    "active_heating_sample_count": len(all_samples),
                    "out_of_curve_range_sample_count": out_of_range_count,
                    **summarize(all_samples),
                    **summarize_compressor_speed(all_compressor_speeds),
                    "outdoor_bands": [
                        {
                            "outdoor_min_c": points[index][0],
                            "outdoor_max_c": points[index + 1][0],
                            **summarize(band_samples),
                            **summarize_compressor_speed(
                                compressor_speeds_by_band[index]
                            ),
                        }
                        for index, band_samples in enumerate(samples_by_band)
                    ],
                }
            )
    return comparisons


def _system_patterns(
    rows: list[dict[str, Any]],
    interval_minutes: int,
    timezone_name: str,
    analysis_config: dict[str, Any],
) -> dict[str, Any]:
    by_role: dict[tuple[str, str, str], dict[datetime, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_role[(row["entity_type"], row["entity_name"], row["sensor_role"])][
            row["_time"]
        ] = row

    measured_by_role: dict[
        tuple[str, str, str], dict[datetime, float]
    ] = defaultdict(dict)
    for key, role_rows in by_role.items():
        if key[2] not in {
            "temperature",
            "flow_temperature",
            "return_temperature",
            "selected_target_temperature",
            "compressor_speed",
        }:
            continue
        for timestamp, row in role_rows.items():
            value = _measured_numeric_value(row)
            if value is not None:
                measured_by_role[key][timestamp] = value

    outdoor_values: dict[datetime, list[float]] = defaultdict(list)
    for (entity_type, _, role), values in measured_by_role.items():
        if entity_type == "ENVIRONMENT" and role == "temperature":
            for timestamp, value in values.items():
                outdoor_values[timestamp].append(value)
    outdoor_by_time = {
        timestamp: statistics.mean(values)
        for timestamp, values in outdoor_values.items()
    }

    heating_signals: dict[str, dict[datetime, bool]] = {}
    heating_state_distributions = []
    heating_request_intervals = []
    for (entity_type, entity_name, role), role_rows in by_role.items():
        if entity_type != "TECHNICAL" or role != "operating_state":
            continue
        sensor_name = next(iter(role_rows.values()))["sensor_name"]
        signal_name = f"{entity_name}.{sensor_name}"
        heating_signals[signal_name] = {}
        for timestamp, row in role_rows.items():
            if row["status"] not in VALID_STATES:
                continue
            active = _heating_active_value(row)
            if active is not None:
                heating_signals[signal_name][timestamp] = active
        distribution = _state_distribution(list(role_rows.values()))
        if distribution is not None:
            heating_state_distributions.append(
                {"heating_signal": signal_name, **distribution}
            )
        intervals = _heating_request_intervals(
            list(role_rows.values()), timezone_name
        )
        heating_request_intervals.extend(
            {"heating_signal": signal_name, **interval} for interval in intervals
        )

    room_patterns = []
    for (entity_type, room_name, role), room_rows in by_role.items():
        if entity_type != "ROOM" or role != "temperature":
            continue
        room_values = measured_by_role.get((entity_type, room_name, role), {})
        if not room_values:
            continue
        outdoor_pairs = [
            (room_values[timestamp], outdoor_by_time[timestamp])
            for timestamp in room_values.keys() & outdoor_by_time.keys()
        ]
        indoor_outdoor = {
            "sample_count": len(outdoor_pairs),
            "mean_room_temperature_c": round(
                statistics.mean(pair[0] for pair in outdoor_pairs), 3
            )
            if outdoor_pairs
            else None,
            "mean_outdoor_temperature_c": round(
                statistics.mean(pair[1] for pair in outdoor_pairs), 3
            )
            if outdoor_pairs
            else None,
            "mean_difference_c": round(
                statistics.mean(indoor - outdoor for indoor, outdoor in outdoor_pairs),
                3,
            )
            if outdoor_pairs
            else None,
        }
        ordered_room_times = sorted(room_values)
        for signal_name, state_by_time in heating_signals.items():
            changes_by_state: dict[bool, list[float]] = {True: [], False: []}
            for current_time in ordered_room_times:
                previous_time = current_time - timedelta(minutes=interval_minutes)
                previous_state = state_by_time.get(previous_time)
                if (
                    previous_state is None
                    or previous_time not in room_values
                ):
                    continue
                change_per_hour = (
                    room_values[current_time] - room_values[previous_time]
                ) * 60 / interval_minutes
                changes_by_state[previous_state].append(change_per_hour)

            temperature_response = {}
            for state, label in ((True, "heating_on"), (False, "heating_off")):
                changes = changes_by_state[state]
                temperature_response[label] = {
                    "interval_count": len(changes),
                    "mean_c_per_hour": round(statistics.mean(changes), 3)
                    if changes
                    else None,
                    "median_c_per_hour": round(statistics.median(changes), 3)
                    if changes
                    else None,
                }

            starts = []
            previous_state = None
            for timestamp in sorted(state_by_time):
                state = state_by_time[timestamp]
                if state and previous_state is False:
                    end_time = timestamp + timedelta(minutes=60)
                    if timestamp in room_values and end_time in room_values:
                        starts.append(room_values[end_time] - room_values[timestamp])
                previous_state = state
            room_patterns.append(
                {
                    "room": room_name,
                    "heating_signal": signal_name,
                    "temperature_change_by_heating_state": temperature_response,
                    "temperature_change_after_heating_start_60min": {
                        "sample_count": len(starts),
                        "mean_c": round(statistics.mean(starts), 3)
                        if starts
                        else None,
                    },
                    "indoor_outdoor": indoor_outdoor,
                }
            )

    flow_patterns = []
    technical_entities = {
        entity_name
        for entity_type, entity_name, role in measured_by_role
        if entity_type == "TECHNICAL" and role == "flow_temperature"
    }
    for entity_name in sorted(technical_entities):
        flow_values = measured_by_role.get(
            ("TECHNICAL", entity_name, "flow_temperature"), {}
        )
        return_values = measured_by_role.get(
            ("TECHNICAL", entity_name, "return_temperature"), {}
        )
        for signal_name, state_by_time in heating_signals.items():
            paired: dict[bool, list[tuple[float, float, float]]] = {
                True: [],
                False: [],
            }
            for timestamp in flow_values.keys() & return_values.keys() & state_by_time.keys():
                flow = flow_values[timestamp]
                returned = return_values[timestamp]
                paired[state_by_time[timestamp]].append(
                    (flow, returned, flow - returned)
                )
            if not any(paired.values()):
                continue
            summaries = {}
            for state, label in ((True, "heating_on"), (False, "heating_off")):
                samples = paired[state]
                summaries[label] = {
                    "sample_count": len(samples),
                    "mean_flow_temperature_c": round(
                        statistics.mean(item[0] for item in samples), 3
                    )
                    if samples
                    else None,
                    "mean_return_temperature_c": round(
                        statistics.mean(item[1] for item in samples), 3
                    )
                    if samples
                    else None,
                    "mean_delta_t_c": round(
                        statistics.mean(item[2] for item in samples), 3
                    )
                    if samples
                    else None,
                }
            flow_patterns.append(
                {
                    "heat_pump": entity_name,
                    "heating_signal": signal_name,
                    **summaries,
                }
            )

    return {
        "outdoor_day_profile": _outdoor_day_profile(outdoor_by_time, timezone_name),
        "configured_heating_curve": _configured_heating_curve(
            analysis_config.get("heating_curve", {})
        ),
        "hourly_profile": _hourly_profile(
            measured_by_role, heating_signals, outdoor_by_time, timezone_name
        ),
        "room_reference_comparisons": _room_reference_comparisons(rows, timezone_name),
        "room_heating_response": room_patterns,
        "flow_delta_by_heating_state": flow_patterns,
        "heating_curve_comparison": _heating_curve_comparison(
            measured_by_role,
            heating_signals,
            outdoor_by_time,
            analysis_config.get("heating_curve", {}),
        ),
        "heating_request_state_distribution": heating_state_distributions,
        "heating_request_intervals": heating_request_intervals,
    }


def _temperature_features(
    rows: list[dict[str, Any]], quality_by_sensor: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    rows = sorted(rows, key=lambda row: (row["_time"], row["sensor_name"]))
    values = [(row, _numeric_value(row)) for row in rows]
    measured = [(row, value) for row, value in values if value is not None]
    samples = [value for _, value in measured]
    sensor_ids = {row["entity_id"] for row in rows}
    records_used = len(samples)

    minimum = min(measured, key=lambda item: item[1]) if measured else None
    maximum = max(measured, key=lambda item: item[1]) if measured else None
    return {
        "minimum": _metric(
            minimum[1] if minimum else None,
            records_used,
            sensor_ids,
            quality_by_sensor,
        ),
        "maximum": _metric(
            maximum[1] if maximum else None,
            records_used,
            sensor_ids,
            quality_by_sensor,
        ),
        "mean": _metric(
            statistics.mean(samples) if samples else None,
            records_used,
            sensor_ids,
            quality_by_sensor,
        ),
        "median": _metric(
            statistics.median(samples) if samples else None,
            records_used,
            sensor_ids,
            quality_by_sensor,
        ),
        "standard_deviation": _metric(
            statistics.pstdev(samples) if samples else None,
            records_used,
            sensor_ids,
            quality_by_sensor,
        ),
        "daily_amplitude": _metric(
            maximum[1] - minimum[1] if minimum and maximum else None,
            records_used,
            sensor_ids,
            quality_by_sensor,
        ),
        "timestamp_of_minimum": _metric(
            minimum[0]["_time"].isoformat() if minimum else None,
            records_used,
            sensor_ids,
            quality_by_sensor,
        ),
        "timestamp_of_maximum": _metric(
            maximum[0]["_time"].isoformat() if maximum else None,
            records_used,
            sensor_ids,
            quality_by_sensor,
        ),
    }


def _collect_phases(
    rows: list[dict[str, Any]],
    direction: str,
    rate_threshold: float,
    minimum_duration_minutes: float,
    maximum_gap_minutes: float,
) -> list[dict[str, float]]:
    ordered = sorted(rows, key=lambda row: row["_time"])
    phases: list[dict[str, float]] = []
    phase_start: tuple[datetime, float] | None = None
    phase_end: tuple[datetime, float] | None = None

    def finish_phase() -> None:
        nonlocal phase_start, phase_end
        if phase_start and phase_end:
            duration = (phase_end[0] - phase_start[0]).total_seconds() / 60
            if duration >= minimum_duration_minutes and duration > 0:
                change = phase_end[1] - phase_start[1]
                phases.append(
                    {
                        "duration_minutes": duration,
                        "rate_per_hour": abs(change) / (duration / 60),
                    }
                )
        phase_start = None
        phase_end = None

    previous: tuple[datetime, float] | None = None
    for row in ordered:
        value = _numeric_value(row)
        if value is None:
            finish_phase()
            previous = None
            continue
        current = (row["_time"], float(value))
        if previous is None:
            previous = current
            continue
        duration_minutes = (current[0] - previous[0]).total_seconds() / 60
        if duration_minutes <= 0 or duration_minutes > maximum_gap_minutes:
            finish_phase()
            previous = current
            continue

        rate = (current[1] - previous[1]) / (duration_minutes / 60)
        matches = rate <= -rate_threshold if direction == "cooling" else rate >= rate_threshold
        if matches:
            if phase_start is None:
                phase_start = previous
            phase_end = current
        else:
            finish_phase()
        previous = current

    finish_phase()
    return phases


def _thermal_features(
    rows: list[dict[str, Any]],
    quality_by_sensor: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    settings = config.get("thermal", {})
    cooling = []
    heating = []
    streams: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        streams[row["sensor_name"]].append(row)

    for stream in streams.values():
        cooling.extend(
            _collect_phases(
                stream,
                "cooling",
                settings.get("cooling_rate_threshold_per_hour", 0.05),
                settings.get("minimum_phase_duration_minutes", 30),
                settings.get("maximum_observation_gap_minutes", 30),
            )
        )
        heating.extend(
            _collect_phases(
                stream,
                "heating",
                settings.get("heating_rate_threshold_per_hour", 0.05),
                settings.get("minimum_phase_duration_minutes", 30),
                settings.get("maximum_observation_gap_minutes", 30),
            )
        )

    sensor_ids = {row["entity_id"] for row in rows}
    records_used = sum(_numeric_value(row) is not None for row in rows)

    def summarize(phases: list[dict[str, float]]) -> dict[str, Any]:
        durations = [phase["duration_minutes"] for phase in phases]
        rates = [phase["rate_per_hour"] for phase in phases]
        return {
            "count": _metric(len(phases), records_used, sensor_ids, quality_by_sensor),
            "average_duration_minutes": _metric(
                statistics.mean(durations) if durations else None,
                records_used,
                sensor_ids,
                quality_by_sensor,
            ),
            "longest_duration_minutes": _metric(
                max(durations) if durations else None,
                records_used,
                sensor_ids,
                quality_by_sensor,
            ),
            "average_rate_per_hour": _metric(
                statistics.mean(rates) if rates else None,
                records_used,
                sensor_ids,
                quality_by_sensor,
            ),
            "maximum_rate_per_hour": _metric(
                max(rates) if rates else None,
                records_used,
                sensor_ids,
                quality_by_sensor,
            ),
        }

    return {"cooling": summarize(cooling), "heating": summarize(heating)}


def _energy_features(
    rows: list[dict[str, Any]], quality_by_sensor: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    values = [_numeric_value(row) for row in rows]
    samples = [value for value in values if value is not None]
    sensor_ids = {row["entity_id"] for row in rows}
    records_used = len(samples)
    return {
        "minimum": _metric(min(samples) if samples else None, records_used, sensor_ids, quality_by_sensor),
        "maximum": _metric(max(samples) if samples else None, records_used, sensor_ids, quality_by_sensor),
        "mean": _metric(statistics.mean(samples) if samples else None, records_used, sensor_ids, quality_by_sensor),
        "total": _metric(sum(samples) if samples else None, records_used, sensor_ids, quality_by_sensor),
    }


def _flow_features(
    rows: list[dict[str, Any]], quality_by_sensor: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    flow: dict[datetime, list[int | float]] = defaultdict(list)
    returned: dict[datetime, list[int | float]] = defaultdict(list)
    for row in rows:
        value = _numeric_value(row)
        if value is None:
            continue
        if row["sensor_role"] == "flow_temperature":
            flow[row["_time"]].append(value)
        elif row["sensor_role"] == "return_temperature":
            returned[row["_time"]].append(value)

    pairs = []
    for timestamp in sorted(flow.keys() & returned.keys()):
        flow_values = sorted(flow[timestamp])
        return_values = sorted(returned[timestamp])
        pairs.extend(zip(flow_values, return_values))

    flow_values = [pair[0] for pair in pairs]
    return_values = [pair[1] for pair in pairs]
    delta_values = [flow_value - return_value for flow_value, return_value in pairs]
    sensor_ids = {
        row["entity_id"]
        for row in rows
        if row["sensor_role"] in {"flow_temperature", "return_temperature"}
    }
    records_used = len(pairs)
    return {
        "average_flow": _metric(statistics.mean(flow_values) if pairs else None, records_used, sensor_ids, quality_by_sensor),
        "average_return": _metric(statistics.mean(return_values) if pairs else None, records_used, sensor_ids, quality_by_sensor),
        "average_delta_t": _metric(statistics.mean(delta_values) if pairs else None, records_used, sensor_ids, quality_by_sensor),
        "minimum_delta_t": _metric(min(delta_values) if pairs else None, records_used, sensor_ids, quality_by_sensor),
        "maximum_delta_t": _metric(max(delta_values) if pairs else None, records_used, sensor_ids, quality_by_sensor),
    }


def _state_features(
    rows: list[dict[str, Any]],
    quality_by_sensor: dict[str, dict[str, Any]],
    interval_minutes: int,
) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: row["_time"])
    valid_by_time = {
        row["_time"]: active
        for row in ordered
        if row["status"] in VALID_STATES
        for active in [_heating_active_value(row)]
        if active is not None
    }
    starts = stops = 0
    runtimes: list[float] = []
    active_start: datetime | None = None
    active_end: datetime | None = None
    previous: bool | None = None

    def finish_runtime(end_time: datetime) -> None:
        nonlocal active_start, active_end
        if active_start is not None:
            duration = max(0.0, (end_time - active_start).total_seconds() / 60)
            if duration:
                runtimes.append(duration)
        active_start = None
        active_end = None

    for row in ordered:
        state = valid_by_time.get(row["_time"])
        if state is None:
            if previous and active_end is not None:
                finish_runtime(active_end + timedelta(minutes=interval_minutes))
            previous = None
            continue

        if previous is None:
            if state:
                active_start = row["_time"]
                active_end = row["_time"]
        elif previous != state:
            if state:
                starts += 1
                active_start = row["_time"]
                active_end = row["_time"]
            else:
                stops += 1
                finish_runtime(row["_time"])
        elif state:
            active_end = row["_time"]
        previous = state

    if previous and active_end is not None:
        finish_runtime(active_end + timedelta(minutes=interval_minutes))

    sensor_ids = {row["entity_id"] for row in rows}
    records_used = len(valid_by_time)
    cycles = min(starts, stops)
    features = {
        "starts": _metric(starts, records_used, sensor_ids, quality_by_sensor),
        "stops": _metric(stops, records_used, sensor_ids, quality_by_sensor),
        "cycles": _metric(cycles, records_used, sensor_ids, quality_by_sensor),
        "runtime_minutes": _metric(sum(runtimes), records_used, sensor_ids, quality_by_sensor),
        "shortest_runtime_minutes": _metric(min(runtimes) if runtimes else None, records_used, sensor_ids, quality_by_sensor),
        "longest_runtime_minutes": _metric(max(runtimes) if runtimes else None, records_used, sensor_ids, quality_by_sensor),
    }
    distribution = _state_distribution(ordered)
    if distribution is not None:
        features["state_distribution"] = distribution
    return features


def _event_features(
    rows: list[dict[str, Any]],
    quality_by_sensor: dict[str, dict[str, Any]],
    day_end: datetime,
) -> dict[str, Any]:
    events = []
    for row in rows:
        for event in row.get("event_values") or []:
            value_type = event["value_type"]
            if value_type == "bool":
                value = event["value_bool"]
            elif value_type == "int":
                value = event["value_int"]
            elif value_type == "float":
                value = event["value_float"]
            else:
                value = event.get("value_string")
            events.append((event["_time"], value, value_type))
    events.sort(key=lambda event: event[0])

    event_count = sum(
        1 for _, value, value_type in events if value is True and value_type == "bool"
    )
    event_count += sum(1 for _, _, value_type in events if value_type != "bool")

    durations: list[float] = []
    active_start: datetime | None = None
    previous_state: bool | None = None
    for timestamp, value, value_type in events:
        if value_type != "bool":
            continue
        if value and previous_state is not True:
            active_start = timestamp
        elif value is False and previous_state is True and active_start is not None:
            durations.append((timestamp - active_start).total_seconds() / 60)
            active_start = None
        previous_state = value
    if active_start is not None:
        durations.append(max(0.0, (day_end - active_start).total_seconds() / 60))

    sensor_ids = {row["entity_id"] for row in rows}
    records_used = len(events)
    return {
        "event_count": _metric(event_count, records_used, sensor_ids, quality_by_sensor),
        "average_duration_minutes": _metric(
            statistics.mean(durations) if durations else None,
            records_used,
            sensor_ids,
            quality_by_sensor,
        ),
        "longest_duration_minutes": _metric(
            max(durations) if durations else None,
            records_used,
            sensor_ids,
            quality_by_sensor,
        ),
    }


def _day_end(day: str, timezone_name: str) -> datetime:
    local_end = datetime.combine(
        date.fromisoformat(day) + timedelta(days=1),
        time.min,
        tzinfo=ZoneInfo(timezone_name),
    )
    return local_end.astimezone(timezone.utc)


def compute_daily_features(
    normalized_table: pa.Table,
    quality_report: dict[str, Any],
    previous_table: pa.Table | None = None,
) -> dict[str, Any]:
    """Create generic entity features from the two supplied daily artifacts."""
    required_columns = {
        "_time",
        "entity_id",
        "entity_type",
        "entity_name",
        "heating_circuit",
        "analysis_domains",
        "sensor_name",
        "sensor_type",
        "sensor_role",
        "data_type",
        "value_type",
        "value_int",
        "value_float",
        "value_bool",
        "event_values",
        "status",
    }
    missing_columns = required_columns - set(normalized_table.column_names)
    if missing_columns:
        raise ValueError(
            "normalized_day.parquet is missing required metadata/value columns: "
            + ", ".join(sorted(missing_columns))
        )

    file_metadata = normalized_table.schema.metadata or {}
    try:
        metadata = json.loads(file_metadata[b"home_energy_ai"])
    except (KeyError, json.JSONDecodeError) as error:
        raise ValueError("normalized_day.parquet has no valid analysis metadata") from error

    quality_by_sensor = {
        item["sensor"]: item for item in quality_report.get("sensors", [])
    }
    rows_by_entity: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    normalized_rows = normalized_table.to_pylist()
    previous_rows = previous_table.to_pylist() if previous_table is not None else []
    for row in normalized_rows:
        rows_by_entity[(row["entity_type"], row["entity_name"])].append(row)

    entities = []
    day_end = _day_end(quality_report["date"], metadata["timezone"])
    interval_minutes = metadata["interval_minutes"]
    for (entity_type, entity_name), rows in sorted(rows_by_entity.items()):
        metrics: dict[str, Any] = {}
        event_sensors: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            if row["sensor_role"] == "event":
                event_sensors[row["sensor_name"]].append(row)
        if event_sensors:
            metrics["events"] = {
                sensor_name: _event_features(
                    sensor_rows, quality_by_sensor, day_end
                )
                for sensor_name, sensor_rows in sorted(event_sensors.items())
            }

        if entity_type == "ROOM":
            temperature_rows = [
                row for row in rows if row["sensor_role"] == "temperature"
            ]
            if temperature_rows:
                metrics["temperature"] = _temperature_features(
                    temperature_rows, quality_by_sensor
                )
                metrics["thermal_phases"] = _thermal_features(
                    temperature_rows,
                    quality_by_sensor,
                    metadata.get("analysis_config", {}),
                )

        if entity_type == "ENERGY":
            energy_sensors: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                if row["data_type"] == "numeric":
                    energy_sensors[row["sensor_name"]].append(row)
            metrics["sensors"] = {
                sensor_name: _energy_features(sensor_rows, quality_by_sensor)
                for sensor_name, sensor_rows in sorted(energy_sensors.items())
            }

        if entity_type == "ENVIRONMENT":
            context_sensors: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                if row["data_type"] == "numeric":
                    context_sensors[row["sensor_name"]].append(row)
            metrics["sensors"] = {
                sensor_name: _context_sensor_features(sensor_rows, quality_by_sensor)
                for sensor_name, sensor_rows in sorted(context_sensors.items())
            }

        if entity_type == "TECHNICAL":
            previous_entity_rows = [
                row
                for row in previous_rows
                if row["entity_type"] == entity_type
                and row["entity_name"] == entity_name
            ]
            state_sensors: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                if row["sensor_role"] in {
                    "operating_state",
                    "pump_operating_state",
                }:
                    state_sensors[row["sensor_name"]].append(row)
            if state_sensors:
                metrics["components"] = {
                    sensor_name: _state_features(
                        sensor_rows, quality_by_sensor, interval_minutes
                    )
                    for sensor_name, sensor_rows in sorted(state_sensors.items())
                }
            flow_rows = [
                row
                for row in rows
                if row["sensor_role"] in {"flow_temperature", "return_temperature"}
            ]
            flow_roles = {row["sensor_role"] for row in flow_rows}
            if {"flow_temperature", "return_temperature"} <= flow_roles:
                metrics["flow"] = _flow_features(flow_rows, quality_by_sensor)
            if any(
                row["sensor_role"]
                in {
                    "electrical_energy_consumption_counter",
                    "thermal_energy_counter",
                }
                for row in rows
            ):
                metrics["heat_pump_energy"] = _heat_pump_energy_features(
                    rows, previous_entity_rows, quality_by_sensor
                )

        entities.append(
            {
                "entity_type": entity_type,
                "entity_name": entity_name,
                "heating_circuit": rows[0]["heating_circuit"],
                "analysis_domains": sorted(
                    {
                        domain
                        for row in rows
                        for domain in row["analysis_domains"]
                    }
                ),
                "metrics": metrics,
            }
        )

    return {
        "date": quality_report["date"],
        "entities": entities,
        "system_patterns": _system_patterns(
            normalized_rows,
            interval_minutes,
            metadata["timezone"],
            metadata.get("analysis_config", {}),
        ),
    }


def write_daily_features(features: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output:
        json.dump(features, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    temporary_path.replace(path)
    return path


def run_daily_features(
    normalized_path: str | Path,
    quality_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Read only the normalized Parquet and quality JSON, then write features."""
    normalized_table = pq.read_table(normalized_path)
    with Path(quality_path).open(encoding="utf-8") as quality_file:
        quality_report = json.load(quality_file)
    current_day = date.fromisoformat(quality_report["date"])
    normalized_file = Path(normalized_path)
    previous_table = None
    if normalized_file.parent.name == current_day.isoformat():
        previous_path = (
            normalized_file.parent.parent
            / (current_day - timedelta(days=1)).isoformat()
            / "normalized_day.parquet"
        )
        if previous_path.is_file():
            previous_table = pq.read_table(previous_path)
    features = compute_daily_features(
        normalized_table, quality_report, previous_table
    )
    return write_daily_features(features, output_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", required=True, type=date.fromisoformat)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--reports-root", default="reports")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    day_dir = args.day.isoformat()
    normalized_path = Path(args.data_root) / day_dir / "normalized_day.parquet"
    quality_path = Path(args.reports_root) / day_dir / "data_quality_report.json"
    output_path = (
        Path(args.output)
        if args.output
        else Path(args.reports_root) / day_dir / "daily_features.json"
    )
    try:
        result_path = run_daily_features(normalized_path, quality_path, output_path)
    except Exception as error:
        logger.error("Daily feature calculation failed (%s): %s", type(error).__name__, error)
        return 1
    logger.info("Wrote %s", result_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())