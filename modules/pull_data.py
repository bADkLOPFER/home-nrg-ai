"""Load one local calendar day from InfluxDB and persist immutable source data."""

import argparse
import json
import logging
import math
import os
import shutil
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
from influxdb_client.client.influxdb_client import InfluxDBClient

from config.settings import settings
from modules.data_quality import build_data_quality_report
from modules.data_model import (
    INTERVAL_MINUTES,
    parquet_analysis_metadata,
    pv_night_max_watts,
)
from modules.logging_config import configure_logging
from modules.sensors import SENSORS, SENSORS_BY_ID, SensorKind

logger = logging.getLogger(__name__)
INTERVAL = timedelta(minutes=INTERVAL_MINUTES)
UTC = timezone.utc

RAW_SCHEMA = pa.schema(
    [
        pa.field("_time", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("entity_id", pa.string(), nullable=False),
        pa.field("_field", pa.string()),
        pa.field("sensor_type", pa.string(), nullable=False),
        pa.field("source_record_json", pa.string(), nullable=False),
        pa.field("value_type", pa.string(), nullable=False),
        pa.field("value_int", pa.int64()),
        pa.field("value_float", pa.float64()),
        pa.field("value_bool", pa.bool_()),
        pa.field("value_string", pa.string()),
    ]
)

EVENT_VALUE_TYPE = pa.struct(
    [
        pa.field("_time", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("value_type", pa.string(), nullable=False),
        pa.field("value_int", pa.int64()),
        pa.field("value_float", pa.float64()),
        pa.field("value_bool", pa.bool_()),
        pa.field("value_string", pa.string()),
    ]
)

NORMALIZED_SCHEMA = pa.schema(
    [
        pa.field("_time", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("entity_id", pa.string(), nullable=False),
        pa.field("entity_type", pa.string(), nullable=False),
        pa.field("entity_name", pa.string(), nullable=False),
        pa.field("heating_circuit", pa.int16()),
        pa.field("analysis_domains", pa.list_(pa.string()), nullable=False),
        pa.field("sensor_name", pa.string(), nullable=False),
        pa.field("sensor_type", pa.string(), nullable=False),
        pa.field("sensor_role", pa.string(), nullable=False),
        pa.field("data_type", pa.string(), nullable=False),
        pa.field("value_type", pa.string()),
        pa.field("value_int", pa.int64()),
        pa.field("value_float", pa.float64()),
        pa.field("value_bool", pa.bool_()),
        pa.field("value_string", pa.string()),
        pa.field("event_values", pa.list_(EVENT_VALUE_TYPE)),
        pa.field("type_mismatch", pa.bool_(), nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("interpolated_from_time", pa.timestamp("us", tz="UTC")),
        pa.field("interpolated_to_time", pa.timestamp("us", tz="UTC")),
        pa.field("interpolation_method", pa.string()),
    ]
)


def day_bounds(day: date, timezone_name: str) -> tuple[datetime, datetime]:
    """Return local midnight boundaries converted to UTC, including DST days."""
    zone = ZoneInfo(timezone_name)
    local_start = datetime.combine(day, time.min, tzinfo=zone)
    local_stop = datetime.combine(day + timedelta(days=1), time.min, tzinfo=zone)
    return local_start.astimezone(UTC), local_stop.astimezone(UTC)


def build_flux_query(day: date, timezone_name: str, bucket: str) -> str:
    start, stop = day_bounds(day, timezone_name)
    raw_value_ids = json.dumps(
        [sensor.entity_id for sensor in SENSORS if sensor.numeric_state_values]
    )
    value_ids = json.dumps(
        [sensor.entity_id for sensor in SENSORS if not sensor.numeric_state_values]
    )
    return (
        f"from(bucket: {json.dumps(bucket)})\n"
        f'  |> range(start: time(v: "{start.isoformat()}"), '
        f'stop: time(v: "{stop.isoformat()}"))\n'
        '  |> filter(fn: (r) => '
        f'(r["_field"] == "value" and contains(value: r["entity_id"], set: {value_ids})) '
        f'or (r["_field"] == "raw_value" and contains(value: r["entity_id"], set: {raw_value_ids})))\n'
        '  |> sort(columns: ["_time"])'
    )


def _influx_environment(env: Mapping[str, str] | None = None) -> dict[str, str]:
    source = os.environ if env is None else env
    required = ("INFLUX_URL", "INFLUX_TOKEN", "INFLUX_ORG", "INFLUX_BUCKET")
    values = {name: source.get(name, "").strip() for name in required}
    missing = [name for name, value in values.items() if not value or value == "replace-me"]
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")
    return values


def fetch_influx_records(
    day: date,
    timezone_name: str = "Europe/Berlin",
    env: Mapping[str, str] | None = None,
    client_factory: Any | None = None,
) -> list[Any]:
    """Fetch source records without aggregating or changing their values."""
    connection = _influx_environment(env)
    client_type = client_factory or InfluxDBClient
    client = client_type(
        url=connection["INFLUX_URL"],
        token=connection["INFLUX_TOKEN"],
        org=connection["INFLUX_ORG"],
        timeout=60_000,
    )
    query = build_flux_query(day, timezone_name, connection["INFLUX_BUCKET"])
    try:
        return list(client.query_api().query_stream(query=query))
    finally:
        client.close()


def _record_values(record: Any) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    values = record.values if hasattr(record, "values") else record
    if not isinstance(values, Mapping):
        raise TypeError("InfluxDB record must expose a mapping of source fields")
    return values


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("InfluxDB timestamps must include a timezone")
    return value.astimezone(UTC)


def _typed_value(value: Any) -> dict[str, Any]:
    typed = {
        "value_type": "null",
        "value_int": None,
        "value_float": None,
        "value_bool": None,
        "value_string": None,
    }
    if value is None:
        return typed
    if isinstance(value, bool):
        typed.update(value_type="bool", value_bool=value)
    elif isinstance(value, int):
        typed.update(value_type="int", value_int=value)
    elif isinstance(value, float):
        typed.update(value_type="float", value_float=value)
    elif isinstance(value, str):
        typed.update(value_type="string", value_string=value)
    else:
        raise TypeError(f"Unsupported InfluxDB value type: {type(value).__name__}")
    return typed


def _json_safe(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return {"__float__": repr(value)}
    if isinstance(value, Mapping):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _is_missing_value(value: Any) -> bool:
    return value is None or isinstance(value, float) and math.isnan(value)


def _numeric_state_value(row: Mapping[str, Any]) -> int | float | None:
    if row["type_mismatch"]:
        return None
    if row["value_type"] == "int":
        value = row["value_int"]
    elif row["value_type"] == "float":
        value = row["value_float"]
    else:
        return None
    if _is_missing_value(value):
        return None
    return value


def _last_numeric_states(
    table: pa.Table | None,
) -> dict[str, tuple[int | float, datetime]]:
    if table is None:
        return {}
    latest_rows: dict[str, dict[str, Any]] = {}
    for row in table.to_pylist():
        sensor = SENSORS_BY_ID.get(row.get("entity_id"))
        if sensor is None or sensor.kind is not SensorKind.NUMERIC:
            continue
        previous = latest_rows.get(sensor.entity_id)
        if previous is None or row["_time"] > previous["_time"]:
            latest_rows[sensor.entity_id] = row

    states = {}
    for entity_id, row in latest_rows.items():
        value = _numeric_state_value(row)
        if row["status"] in {"measured", "interpolated"} and value is not None:
            states[entity_id] = (value, row["_time"])
    return states


def _forward_fill_numeric_state(
    sensor_rows: list[dict[str, Any]],
    previous_state: tuple[int | float, datetime] | None,
    *,
    fill_trailing: bool = True,
) -> None:
    state = previous_state
    last_measurement_index = max(
        (
            index
            for index, row in enumerate(sensor_rows)
            if row["status"] == "measured"
        ),
        default=-1,
    )
    if not fill_trailing and last_measurement_index < 0:
        return

    for index, row in enumerate(sensor_rows):
        if row["status"] == "measured":
            value = _numeric_state_value(row)
            state = (value, row["_time"]) if value is not None else None
            continue
        if row["status"] != "missing" or state is None:
            continue
        if not fill_trailing and index > last_measurement_index:
            continue
        value, timestamp = state
        row.update(_typed_value(value))
        row["status"] = "interpolated"
        row["interpolated_from_time"] = timestamp
        row["interpolation_method"] = "forward_fill_unchanged_numeric_state"


def _fill_pv_night_edges(
    sensor_rows: list[dict[str, Any]], max_night_watts: float
) -> None:
    measured_indices = [
        index
        for index, row in enumerate(sensor_rows)
        if row["status"] == "measured" and _numeric_state_value(row) is not None
    ]
    if not measured_indices:
        return

    first_index = measured_indices[0]
    first_measurement_time = sensor_rows[first_index]["_time"]
    for row in sensor_rows[:first_index]:
        if row["status"] != "missing":
            continue
        row.update(_typed_value(0))
        row["status"] = "interpolated"
        row["interpolated_to_time"] = first_measurement_time
        row["interpolation_method"] = "zero_fill_before_first_pv_measurement"

    last_index = measured_indices[-1]
    last_measurement = sensor_rows[last_index]
    last_value = _numeric_state_value(last_measurement)
    if last_value is None or not 0 <= last_value <= max_night_watts:
        return
    for row in sensor_rows[last_index + 1 :]:
        if row["status"] != "missing":
            continue
        row.update(_typed_value(0))
        row["status"] = "interpolated"
        row["interpolated_from_time"] = last_measurement["_time"]
        row["interpolation_method"] = "zero_fill_after_low_pv_measurement"


def _last_boolean_states(
    table: pa.Table | None,
) -> dict[str, tuple[bool, datetime]]:
    if table is None:
        return {}
    latest: dict[str, tuple[bool, datetime]] = {}
    for row in table.to_pylist():
        sensor = SENSORS_BY_ID.get(row.get("entity_id"))
        if (
            sensor is None
            or sensor.kind is not SensorKind.BOOLEAN
            or row.get("data_type") != SensorKind.BOOLEAN.value
            or row.get("status") not in {"measured", "interpolated"}
            or row.get("value_type") != "bool"
            or row.get("value_bool") is None
        ):
            continue
        timestamp = row["_time"]
        previous = latest.get(sensor.entity_id)
        if previous is None or timestamp > previous[1]:
            latest[sensor.entity_id] = (row["value_bool"], timestamp)
    return latest


def _last_string_states(
    table: pa.Table | None,
) -> dict[str, tuple[str, datetime]]:
    if table is None:
        return {}
    latest: dict[str, tuple[str, datetime]] = {}
    for row in table.to_pylist():
        sensor = SENSORS_BY_ID.get(row.get("entity_id"))
        if (
            sensor is None
            or sensor.kind is not SensorKind.STRING
            or row.get("data_type") != SensorKind.STRING.value
            or row.get("status") not in {"measured", "interpolated"}
            or row.get("value_type") != "string"
            or row.get("value_string") is None
        ):
            continue
        timestamp = (
            row["interpolated_from_time"]
            if row["status"] == "interpolated"
            else row["_time"]
        )
        if timestamp is None:
            continue
        previous = latest.get(sensor.entity_id)
        if previous is None or timestamp > previous[1]:
            latest[sensor.entity_id] = (row["value_string"], timestamp)
    return latest


def _load_previous_normalized_table(
    day: date,
    data_dir: str | Path,
    timezone_name: str,
) -> pa.Table | None:
    previous_day = day - timedelta(days=1)
    previous_dir = Path(data_dir) / previous_day.isoformat()
    normalized_path = previous_dir / "normalized_day.parquet"
    if normalized_path.is_file():
        return pq.read_table(normalized_path)

    raw_path = previous_dir / "raw_day.parquet"
    if raw_path.is_file():
        previous_raw = pq.read_table(raw_path)
        return build_normalized_table(
            _raw_table_records(previous_raw),
            previous_day,
            timezone_name,
        )
    return None


def _forward_fill_boolean_state(
    sensor_rows: list[dict[str, Any]],
    previous_state: tuple[bool, datetime] | None,
) -> None:
    last_value, last_timestamp = previous_state or (None, None)
    for row in sensor_rows:
        if row["status"] == "measured":
            if (
                row["value_type"] == "bool"
                and row["value_bool"] is not None
                and not row["type_mismatch"]
            ):
                last_value = row["value_bool"]
                last_timestamp = row["_time"]
            else:
                last_value = None
                last_timestamp = None
            continue
        if row["status"] != "missing" or last_value is None:
            continue
        row.update(_typed_value(last_value))
        row["status"] = "interpolated"
        row["interpolated_from_time"] = last_timestamp
        row["interpolated_to_time"] = None
        row["interpolation_method"] = "forward_fill_boolean_state"


def _forward_fill_string_state(
    sensor_rows: list[dict[str, Any]],
    previous_state: tuple[str, datetime] | None,
) -> None:
    last_value, last_timestamp = previous_state or (None, None)
    for row in sensor_rows:
        if row["status"] == "measured":
            if (
                row["value_type"] == "string"
                and row["value_string"] is not None
                and not row["type_mismatch"]
            ):
                last_value = row["value_string"]
                last_timestamp = row["_time"]
            else:
                last_value = None
                last_timestamp = None
            continue
        if row["status"] != "missing" or last_value is None:
            continue
        row.update(_typed_value(last_value))
        row["status"] = "interpolated"
        row["interpolated_from_time"] = last_timestamp
        row["interpolated_to_time"] = None
        row["interpolation_method"] = "forward_fill_string_state"


def build_raw_table(records: Sequence[Any]) -> pa.Table:
    """Represent every source record with a tagged, type-preserving value."""
    rows = []
    for record in records:
        values = _record_values(record)
        entity_id = values.get("entity_id")
        if entity_id not in SENSORS_BY_ID:
            raise ValueError(f"Unexpected InfluxDB sensor: {entity_id!r}")
        timestamp = values.get("_time")
        if not isinstance(timestamp, datetime):
            raise TypeError("InfluxDB record is missing a datetime _time")
        source_value = values.get("_value")
        rows.append(
            {
                "_time": _as_utc(timestamp),
                "entity_id": entity_id,
                "_field": values.get("_field"),
                "sensor_type": SENSORS_BY_ID[entity_id].kind.value,
                "source_record_json": json.dumps(
                    _json_safe(dict(values)),
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                **_typed_value(source_value),
            }
        )
    return pa.Table.from_pylist(rows, schema=RAW_SCHEMA)


def _raw_table_records(raw_table: pa.Table) -> list[dict[str, Any]]:
    value_columns = {
        "int": "value_int",
        "float": "value_float",
        "bool": "value_bool",
        "string": "value_string",
    }
    records = []
    for row in raw_table.to_pylist():
        value_type = row["value_type"]
        value_column = value_columns.get(value_type)
        value = row.get(value_column) if value_column else None
        records.append(
            {
                "_time": row["_time"],
                "_field": row.get("_field"),
                "entity_id": row["entity_id"],
                "_value": value,
            }
        )
    return records


def reprocess_day_from_raw(
    day: date,
    data_dir: str | Path = settings.data_dir,
    reports_dir: str | Path = settings.reports_dir,
    timezone_name: str | None = None,
) -> tuple[Path, Path]:
    """Regenerate derived normalized/quality artifacts without touching raw data."""
    day_dir = Path(data_dir) / day.isoformat()
    raw_path = day_dir / "raw_day.parquet"
    normalized_path = day_dir / "normalized_day.parquet"
    quality_path = Path(reports_dir) / day.isoformat() / "data_quality_report.json"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Immutable raw archive not found: {raw_path}")

    raw_table = pq.read_table(raw_path)
    records = _raw_table_records(raw_table)
    metadata = raw_table.schema.metadata or {}
    resolved_timezone = timezone_name or "Europe/Berlin"
    if timezone_name is None:
        try:
            resolved_timezone = json.loads(metadata[b"home_energy_ai"])["timezone"]
        except (KeyError, json.JSONDecodeError):
            resolved_timezone = "Europe/Berlin"

    previous_normalized = _load_previous_normalized_table(
        day, data_dir, resolved_timezone
    )
    normalized_table = build_normalized_table(
        records, day, resolved_timezone, previous_normalized
    )
    quality_report = build_data_quality_report(
        normalized_table, day, resolved_timezone
    )

    normalized_path.parent.mkdir(parents=True, exist_ok=True)
    quality_path.parent.mkdir(parents=True, exist_ok=True)
    normalized_temp = normalized_path.with_suffix(".parquet.tmp")
    quality_temp = quality_path.with_suffix(".json.tmp")
    pq.write_table(normalized_table, normalized_temp)
    with quality_temp.open("w", encoding="utf-8") as output:
        json.dump(quality_report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    os.replace(normalized_temp, normalized_path)
    os.replace(quality_temp, quality_path)
    return normalized_path, quality_path


def refresh_day_from_influx(
    day: date,
    data_dir: str | Path = settings.data_dir,
    reports_dir: str | Path = settings.reports_dir,
    timezone_name: str = "Europe/Berlin",
) -> tuple[Path, Path, Path, Path]:
    """Refresh an archived day and preserve its previous raw snapshot."""
    day_dir = Path(data_dir) / day.isoformat()
    raw_path = day_dir / "raw_day.parquet"
    normalized_path = day_dir / "normalized_day.parquet"
    quality_path = Path(reports_dir) / day.isoformat() / "data_quality_report.json"
    if not raw_path.is_file():
        raise FileNotFoundError(
            f"Cannot refresh day without an existing raw archive: {raw_path}"
        )

    records = fetch_influx_records(day, timezone_name)
    raw_table = build_raw_table(records)
    previous_normalized = _load_previous_normalized_table(
        day, data_dir, timezone_name
    )
    normalized_table = build_normalized_table(
        records, day, timezone_name, previous_normalized
    )
    quality_report = build_data_quality_report(
        normalized_table, day, timezone_name
    )

    revision_dir = day_dir / "raw_revisions"
    revision_dir.mkdir(parents=True, exist_ok=True)
    revision_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    revision_path = revision_dir / f"raw_day_{revision_stamp}.parquet"
    shutil.copy2(raw_path, revision_path)

    quality_path.parent.mkdir(parents=True, exist_ok=True)
    raw_temp = raw_path.with_name("raw_day.parquet.refresh.tmp")
    normalized_temp = normalized_path.with_name("normalized_day.parquet.refresh.tmp")
    quality_temp = quality_path.with_name("data_quality_report.json.refresh.tmp")
    pq.write_table(raw_table, raw_temp)
    pq.write_table(normalized_table, normalized_temp)
    with quality_temp.open("w", encoding="utf-8") as output:
        json.dump(quality_report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    os.replace(raw_temp, raw_path)
    os.replace(normalized_temp, normalized_path)
    os.replace(quality_temp, quality_path)
    return raw_path, normalized_path, quality_path, revision_path


def build_normalized_table(
    records: Sequence[Any],
    day: date,
    timezone_name: str = "Europe/Berlin",
    previous_normalized_table: pa.Table | None = None,
) -> pa.Table:
    """Create a typed 15-minute grid; regular sensors use the last source value."""
    start, stop = day_bounds(day, timezone_name)
    expected_bins = int((stop - start).total_seconds() // INTERVAL.total_seconds())
    grid = [start + index * INTERVAL for index in range(expected_bins)]
    observations: dict[str, dict[int, tuple[datetime, Any]]] = defaultdict(dict)
    events: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for record in records:
        values = _record_values(record)
        entity_id = values.get("entity_id")
        if entity_id not in SENSORS_BY_ID:
            raise ValueError(f"Unexpected InfluxDB sensor: {entity_id!r}")
        timestamp = values.get("_time")
        if not isinstance(timestamp, datetime):
            raise TypeError("InfluxDB record is missing a datetime _time")
        timestamp = _as_utc(timestamp)
        if timestamp < start or timestamp >= stop:
            raise ValueError(f"Record timestamp is outside requested day: {timestamp}")
        bucket_index = int((timestamp - start).total_seconds() // INTERVAL.total_seconds())
        value = values.get("_value")
        sensor = SENSORS_BY_ID[entity_id]
        if (
            sensor.kind is SensorKind.BOOLEAN
            and sensor.normalize_positive_boolean
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):
            value = value > 0
        elif sensor.kind is SensorKind.STRING and not isinstance(value, str):
            value = sensor.numeric_state_values.get(value, value)
        if sensor.kind is SensorKind.EVENT:
            events[entity_id][bucket_index].append(
                {"_time": timestamp, **_typed_value(value)}
            )
        else:
            previous = observations[entity_id].get(bucket_index)
            if previous is None or timestamp >= previous[0]:
                observations[entity_id][bucket_index] = (timestamp, value)

    rows = []
    for sensor in SENSORS:
        for bucket_index, timestamp in enumerate(grid):
            row: dict[str, Any] = {
                "_time": timestamp,
                "entity_id": sensor.entity_id,
                "entity_type": sensor.entity_type,
                "entity_name": sensor.entity_name,
                "heating_circuit": sensor.heating_circuit,
                "analysis_domains": list(sensor.analysis_domains),
                "sensor_name": sensor.sensor_name,
                "sensor_type": sensor.sensor_type,
                "sensor_role": sensor.role,
                "data_type": sensor.kind.value,
                "value_type": None,
                "value_int": None,
                "value_float": None,
                "value_bool": None,
                "value_string": None,
                "event_values": None,
                "type_mismatch": False,
                "status": "missing",
                "interpolated_from_time": None,
                "interpolated_to_time": None,
                "interpolation_method": None,
            }
            if sensor.kind is SensorKind.EVENT:
                event_values = sorted(
                    events[sensor.entity_id].get(bucket_index, []),
                    key=lambda item: item["_time"],
                )
                row["event_values"] = event_values
                if event_values:
                    row["status"] = "measured"
            else:
                observation = observations[sensor.entity_id].get(bucket_index)
                if observation is not None:
                    value = observation[1]
                    typed_value = _typed_value(value)
                    row.update(typed_value)
                    if not _is_missing_value(value):
                        expected_type = {
                            SensorKind.NUMERIC: ("int", "float"),
                            SensorKind.BOOLEAN: ("bool",),
                            SensorKind.STRING: ("string",),
                        }[sensor.kind]
                        row["type_mismatch"] = typed_value["value_type"] not in expected_type
                        row["status"] = "measured"
            rows.append(row)

    max_pv_night_watts = pv_night_max_watts()
    if max_pv_night_watts < 0:
        raise ValueError("pv_night_max_watts must not be negative")
    rows_by_sensor: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_sensor[row["entity_id"]].append(row)
    previous_numeric_states = _last_numeric_states(previous_normalized_table)
    previous_boolean_states = _last_boolean_states(previous_normalized_table)
    previous_string_states = _last_string_states(previous_normalized_table)
    for sensor in SENSORS:
        sensor_rows = rows_by_sensor[sensor.entity_id]
        is_pv_power = sensor.entity_name == "pv" and sensor.role == "power"
        if is_pv_power:
            _fill_pv_night_edges(
                sensor_rows, max_pv_night_watts
            )
        if sensor.kind is SensorKind.NUMERIC:
            _forward_fill_numeric_state(
                sensor_rows,
                previous_numeric_states.get(sensor.entity_id),
                fill_trailing=not is_pv_power,
            )
        elif sensor.kind is SensorKind.BOOLEAN:
            _forward_fill_boolean_state(
                sensor_rows,
                previous_boolean_states.get(sensor.entity_id),
            )
        elif sensor.kind is SensorKind.STRING:
            _forward_fill_string_state(
                sensor_rows,
                previous_string_states.get(sensor.entity_id),
            )

    table = pa.Table.from_pylist(rows, schema=NORMALIZED_SCHEMA)
    return table.replace_schema_metadata(parquet_analysis_metadata(timezone_name))


def write_day_artifacts(
    day: date,
    raw_table: pa.Table,
    normalized_table: pa.Table,
    quality_report: Mapping[str, Any],
    data_dir: str | Path = settings.data_dir,
    reports_dir: str | Path = settings.reports_dir,
) -> tuple[Path, Path, Path]:
    """Write artifacts once per day and refuse to overwrite any prior output."""
    data_day = Path(data_dir) / day.isoformat()
    report_day = Path(reports_dir) / day.isoformat()
    raw_path = data_day / "raw_day.parquet"
    normalized_path = data_day / "normalized_day.parquet"
    report_path = report_day / "data_quality_report.json"
    if data_day.exists() or data_day.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing raw data: {data_day}")
    if report_path.exists() or report_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing report: {report_path}")

    data_day.mkdir(parents=True, exist_ok=False)
    try:
        report_day.mkdir(parents=True, exist_ok=True)
    except Exception:
        data_day.rmdir()
        raise

    with raw_path.open("xb") as output:
        pq.write_table(raw_table, output)
    with normalized_path.open("xb") as output:
        pq.write_table(normalized_table, output)
    with report_path.open("x", encoding="utf-8") as output:
        json.dump(quality_report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    return raw_path, normalized_path, report_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", required=True, type=date.fromisoformat)
    parser.add_argument("--timezone", default="Europe/Berlin")
    processing_mode = parser.add_mutually_exclusive_group()
    processing_mode.add_argument("--reprocess-from-raw", action="store_true")
    processing_mode.add_argument("--refresh-from-influx", action="store_true")
    args = parser.parse_args(argv)
    configure_logging()

    if args.refresh_from_influx:
        try:
            paths = refresh_day_from_influx(
                args.day,
                timezone_name=args.timezone,
            )
        except Exception as error:
            logger.error("Influx refresh failed (%s): %s", type(error).__name__, error)
            return 1
        for path in paths:
            logger.info("Refreshed day artifact %s", path)
        return 0

    if args.reprocess_from_raw:
        try:
            paths = reprocess_day_from_raw(
                args.day,
                timezone_name=args.timezone,
            )
        except Exception as error:
            logger.error("Raw reprocessing failed (%s)", type(error).__name__)
            return 1
        for path in paths:
            logger.info("Regenerated derived artifact %s", path)
        return 0

    try:
        records = fetch_influx_records(args.day, args.timezone)
        raw_table = build_raw_table(records)
        previous_normalized = _load_previous_normalized_table(
            args.day, settings.data_dir, args.timezone
        )
        normalized_table = build_normalized_table(
            records, args.day, args.timezone, previous_normalized
        )
        quality_report = build_data_quality_report(
            normalized_table, args.day, args.timezone
        )
        paths = write_day_artifacts(
            args.day, raw_table, normalized_table, quality_report
        )
    except ValueError as error:
        logger.error("Daily data pull failed: %s", error)
        return 1
    except Exception as error:
        logger.error("Daily data pull failed (%s): %s", type(error).__name__, error)
        return 1

    logger.info("Fetched %d raw records for %s", len(records), args.day)
    for path in paths:
        logger.info("Wrote %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())