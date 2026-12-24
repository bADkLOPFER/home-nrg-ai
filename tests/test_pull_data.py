from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math

import pyarrow.parquet as pq
import pytest

from modules.data_quality import build_data_quality_report
from modules.mathematics import compute_daily_features
from modules.pull_data import (
    build_flux_query,
    build_normalized_table,
    build_raw_table,
    day_bounds,
    fetch_influx_records,
    reprocess_day_from_raw,
    refresh_day_from_influx,
    write_day_artifacts,
)
from modules.sensors import SENSORS, SensorKind

DAY = date(2026, 1, 15)
UTC = timezone.utc


def _sensor_id(*, role: str | None = None, kind: SensorKind | None = None) -> str:
    return next(
        sensor.entity_id
        for sensor in SENSORS
        if (role is None or sensor.role == role)
        and (kind is None or sensor.kind is kind)
    )


def _record(
    entity_id: str,
    timestamp: datetime,
    value: object,
    *,
    field: str = "value",
) -> dict[str, object]:
    return {
        "_time": timestamp,
        "_field": field,
        "entity_id": entity_id,
        "_measurement": "state",
        "_value": value,
    }


def test_flux_query_uses_exclusive_local_day_bounds_and_no_aggregation() -> None:
    query = build_flux_query(DAY, "Europe/Berlin", "home_assistant")

    assert 'start: time(v: "2026-01-14T23:00:00+00:00")' in query
    assert 'stop: time(v: "2026-01-15T23:00:00+00:00")' in query
    assert "aggregateWindow" not in query
    assert all(sensor.entity_id in query for sensor in SENSORS)
    heat_request_id = "example_technical_heatpump_heat_request"
    assert f'r["_field"] == "raw_value" and contains(value: r["entity_id"], set: ["{heat_request_id}"])' in query
    assert 'r["_field"] == "value" and contains(value: r["entity_id"], set:' in query


def test_day_bounds_respect_dst_length() -> None:
    start, stop = day_bounds(date(2026, 3, 29), "Europe/Berlin")

    assert (stop - start).total_seconds() == 23 * 60 * 60


def test_normalized_grid_respects_dst_day_length() -> None:
    table = build_normalized_table([], date(2026, 3, 29))

    assert table.num_rows == len(SENSORS) * 92


def test_normalized_rows_embed_configured_entity_metadata_and_analysis_settings() -> None:
    table = build_normalized_table([], DAY)

    row = next(
        item
        for item in table.to_pylist()
        if item["sensor_name"] == "temperature"
    )
    metadata = json.loads(table.schema.metadata[b"home_energy_ai"])

    assert row["entity_type"] == "ROOM"
    assert row["entity_name"] == "Raum_A"
    assert row["heating_circuit"] == 1
    assert row["sensor_type"] == "numeric"
    assert row["sensor_role"] == "temperature"
    assert row["analysis_domains"] == ["room_climate"]
    assert row["data_type"] == "numeric"
    assert metadata["analysis_config"]["thermal"]["minimum_phase_duration_minutes"] == 30


def test_office_representative_sensor_is_the_only_registered_room_temperature() -> None:
    start = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    representative_id = "example_rooms_raum_b_temperature"
    records = [_record(representative_id, start, 20.0)]
    table = build_normalized_table(records, DAY)
    office_row = next(
        row
        for row in table.to_pylist()
        if row["entity_id"] == representative_id and row["status"] == "measured"
    )

    assert office_row["entity_name"] == "Raum_B"
    assert office_row["sensor_role"] == "temperature"


def test_fetch_uses_environment_settings_and_closes_client() -> None:
    timestamp = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    record = _record(_sensor_id(role="temperature"), timestamp, 21.25)
    captured: dict[str, object] = {}

    class FakeQueryApi:
        def query_stream(self, query: str) -> list[dict[str, object]]:
            captured["query"] = query
            return [record]

    class FakeClient:
        def __init__(self, **kwargs: str) -> None:
            captured["connection"] = kwargs
            captured["closed"] = False

        def query_api(self) -> FakeQueryApi:
            return FakeQueryApi()

        def close(self) -> None:
            captured["closed"] = True

    records = fetch_influx_records(
        DAY,
        env={
            "INFLUX_URL": "http://influx.example",
            "INFLUX_TOKEN": "test-token",
            "INFLUX_ORG": "test-org",
            "INFLUX_BUCKET": "test-bucket",
        },
        client_factory=FakeClient,
    )

    assert records == [record]
    assert captured["connection"] == {
        "url": "http://influx.example",
        "token": "test-token",
        "org": "test-org",
        "timeout": 60_000,
    }
    assert 'from(bucket: "test-bucket")' in captured["query"]
    assert captured["closed"] is True


def test_fetch_requires_all_influx_environment_variables() -> None:
    with pytest.raises(ValueError, match="INFLUX_TOKEN"):
        fetch_influx_records(
            DAY,
            env={
                "INFLUX_URL": "http://influx.example",
                "INFLUX_ORG": "test-org",
                "INFLUX_BUCKET": "test-bucket",
            },
            client_factory=lambda **_kwargs: pytest.fail("client must not be created"),
        )


def test_raw_table_keeps_source_value_type_and_record() -> None:
    timestamp = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    temperature_id = _sensor_id(role="temperature")
    presence_id = _sensor_id(role="presence")
    records = [
        _record(temperature_id, timestamp, 21.25),
        _record(presence_id, timestamp, True),
    ]

    table = build_raw_table(records)
    rows = table.to_pylist()

    assert rows[0]["value_type"] == "float"
    assert rows[0]["value_float"] == 21.25
    assert rows[1]["value_type"] == "bool"
    assert rows[1]["value_bool"] is True
    assert json.loads(rows[0]["source_record_json"])["_value"] == 21.25
    assert json.loads(rows[1]["source_record_json"])["_value"] is True


def test_raw_nan_is_retained_and_serialized_as_valid_json() -> None:
    timestamp = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    table = build_raw_table(
        [_record(_sensor_id(role="temperature"), timestamp, math.nan)]
    )
    row = table.to_pylist()[0]

    assert row["value_type"] == "float"
    assert math.isnan(row["value_float"])
    assert json.loads(row["source_record_json"])["_value"] == {"__float__": "nan"}


def test_normalized_grid_keeps_missing_rows_types_and_event_payloads() -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    temperature_id = _sensor_id(role="temperature")
    presence_id = _sensor_id(role="presence")
    event_id = _sensor_id(kind=SensorKind.EVENT)
    records = [
        _record(temperature_id, start + timedelta(minutes=2), 20),
        _record(temperature_id, start + timedelta(minutes=12), 21.5),
        _record(presence_id, start, False),
        _record(event_id, start + timedelta(minutes=4), True),
    ]

    table = build_normalized_table(records, DAY)
    rows = table.to_pylist()
    temperature = [row for row in rows if row["entity_id"] == temperature_id]
    presence = [row for row in rows if row["entity_id"] == presence_id]
    events = [row for row in rows if row["entity_id"] == event_id]

    assert len(rows) == len(SENSORS) * 96
    assert temperature[0]["value_type"] == "float"
    assert temperature[0]["value_float"] == 21.5
    assert temperature[1]["status"] == "interpolated"
    assert presence[0]["value_type"] == "bool"
    assert presence[0]["value_bool"] is False
    assert events[0]["status"] == "measured"
    assert events[0]["event_values"][0]["value_bool"] is True
    assert events[1]["event_values"] == []
    assert events[1]["status"] == "missing"


def test_numeric_state_gap_holds_previous_value_and_records_provenance() -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    temperature_id = _sensor_id(role="temperature")
    records = [
        _record(temperature_id, start, 20.0),
        _record(temperature_id, start + timedelta(minutes=45), 20.5),
    ]

    raw_values = [row["value_float"] for row in build_raw_table(records).to_pylist()]
    rows = build_normalized_table(records, DAY).to_pylist()
    temperature_rows = [row for row in rows if row["entity_id"] == temperature_id]

    for row in temperature_rows[1:3]:
        assert row["status"] == "interpolated"
        assert row["value_float"] == 20.0
        assert row["interpolated_from_time"] == start
        assert row["interpolated_to_time"] is None
        assert row["interpolation_method"] == "forward_fill_unchanged_numeric_state"
    assert raw_values == [20.0, 20.5]


def test_temperature_and_compressor_states_hold_until_next_change() -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    temperature_id = _sensor_id(role="temperature")
    compressor_id = _sensor_id(role="compressor_speed")
    records = [
        _record(temperature_id, start, 20.0),
        _record(temperature_id, start + timedelta(minutes=45), 21.0),
        _record(compressor_id, start, 40),
        _record(compressor_id, start + timedelta(minutes=45), 70),
    ]

    rows = build_normalized_table(records, DAY).to_pylist()
    temperature_rows = [row for row in rows if row["entity_id"] == temperature_id]
    compressor_rows = [row for row in rows if row["entity_id"] == compressor_id]

    assert [row["value_float"] for row in temperature_rows[1:5]] == [20.0, 20.0, 21.0, 21.0]
    assert [row["status"] for row in temperature_rows[1:5]] == [
        "interpolated", "interpolated", "measured", "interpolated"
    ]
    assert [row["value_int"] for row in compressor_rows[1:5]] == [40, 40, 70, 70]
    assert [row["status"] for row in compressor_rows[1:5]] == [
        "interpolated", "interpolated", "measured", "interpolated"
    ]


def test_pv_fills_night_edges_and_holds_values_between_changes() -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    pv_id = next(sensor.entity_id for sensor in SENSORS if sensor.entity_name == "pv")
    records = [
        _record(pv_id, start + timedelta(minutes=30), 6.0),
        _record(pv_id, start + timedelta(minutes=45), 100.0),
        _record(pv_id, start + timedelta(minutes=75), 100.0),
        _record(pv_id, start + timedelta(hours=5), 10.0),
    ]

    rows = [
        row for row in build_normalized_table(records, DAY).to_pylist()
        if row["entity_id"] == pv_id
    ]

    assert [row["status"] for row in rows[:2]] == ["interpolated", "interpolated"]
    assert [row["value_int"] for row in rows[:2]] == [0, 0]
    assert rows[4]["status"] == "interpolated"
    assert rows[4]["value_float"] == 100.0
    assert rows[20]["status"] == "measured"
    assert rows[21]["status"] == "interpolated"
    assert rows[21]["value_int"] == 0
    assert rows[-1]["status"] == "interpolated"
    assert rows[-1]["value_int"] == 0


def test_pv_does_not_fill_day_when_missing_or_last_measurement_is_not_low() -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    pv_id = next(sensor.entity_id for sensor in SENSORS if sensor.entity_name == "pv")

    no_measurements = [
        row for row in build_normalized_table([], DAY).to_pylist()
        if row["entity_id"] == pv_id
    ]
    daytime_end = [
        row
        for row in build_normalized_table(
            [_record(pv_id, start + timedelta(hours=8), 100.0)], DAY
        ).to_pylist()
        if row["entity_id"] == pv_id
    ]

    assert all(row["status"] == "missing" for row in no_measurements)
    assert daytime_end[-1]["status"] == "missing"


def test_state_of_charge_holds_previous_value_until_next_change() -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    soc_id = _sensor_id(role="state_of_charge")
    records = [
        _record(soc_id, start + timedelta(minutes=15), 20),
        _record(soc_id, start + timedelta(minutes=75), 24),
    ]

    rows = [
        row for row in build_normalized_table(records, DAY).to_pylist()
        if row["entity_id"] == soc_id
    ]

    assert [
        rows[index]["value_float"]
        if rows[index]["value_float"] is not None
        else rows[index]["value_int"]
        for index in range(1, 5)
    ] == [20, 20, 20, 20]
    assert [rows[index]["status"] for index in range(1, 5)] == [
        "measured", "interpolated", "interpolated", "interpolated"
    ]
    assert rows[2]["interpolated_from_time"] == start + timedelta(minutes=15)
    assert rows[2]["interpolated_to_time"] is None
    assert rows[5]["value_int"] == 24
    assert rows[6]["value_int"] == 24
    assert rows[6]["status"] == "interpolated"
    assert rows[0]["status"] == "missing"
    assert rows[-1]["status"] == "interpolated"


def test_boolean_state_is_forward_filled_until_next_logged_change() -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    boolean_sensor_id = _sensor_id(kind=SensorKind.BOOLEAN)
    records = [
        _record(boolean_sensor_id, start, False),
        _record(boolean_sensor_id, start + timedelta(minutes=45), True),
    ]

    rows = build_normalized_table(records, DAY).to_pylist()
    state_rows = [row for row in rows if row["entity_id"] == boolean_sensor_id]

    assert [row["value_bool"] for row in state_rows[:5]] == [
        False,
        False,
        False,
        True,
        True,
    ]
    assert [row["status"] for row in state_rows[:5]] == [
        "measured",
        "interpolated",
        "interpolated",
        "measured",
        "interpolated",
    ]
    assert state_rows[1]["interpolated_from_time"] == start
    assert state_rows[1]["interpolation_method"] == "forward_fill_boolean_state"
    assert state_rows[-1]["value_bool"] is True
    assert state_rows[-1]["status"] == "interpolated"


def test_string_state_is_forward_filled_without_boolean_conversion() -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    string_sensor_id = _sensor_id(kind=SensorKind.STRING)
    records = [
        _record(string_sensor_id, start, "off"),
        _record(string_sensor_id, start + timedelta(minutes=30), "room_off"),
    ]

    rows = build_normalized_table(records, DAY).to_pylist()
    state_rows = [row for row in rows if row["entity_id"] == string_sensor_id]

    assert [row["value_string"] for row in state_rows[:4]] == [
        "off",
        "off",
        "room_off",
        "room_off",
    ]
    assert all(row["value_bool"] is None for row in state_rows[:4])
    assert [row["status"] for row in state_rows[:4]] == [
        "measured",
        "interpolated",
        "measured",
        "interpolated",
    ]
    assert state_rows[1]["interpolation_method"] == "forward_fill_string_state"


def test_numeric_string_state_code_is_normalized_and_forward_filled() -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    heat_request_id = "example_technical_heatpump_heat_request"
    expected_states = [
        "off",
        "on",
        "flow_off",
        "temporary_off",
        "room_off",
        "outdoor_off",
        "inflow_off",
    ]
    records = [
        _record(
            heat_request_id,
            start + timedelta(minutes=30 * index),
            index,
            field="raw_value",
        )
        for index in range(len(expected_states))
    ]

    rows = build_normalized_table(records, DAY).to_pylist()
    state_rows = [row for row in rows if row["entity_id"] == heat_request_id]

    assert [state_rows[index * 2]["value_string"] for index in range(7)] == expected_states
    assert all(state_rows[index * 2]["type_mismatch"] is False for index in range(7))
    assert all(state_rows[index * 2]["status"] == "measured" for index in range(7))
    assert state_rows[1]["value_string"] == "off"
    assert state_rows[1]["status"] == "interpolated"
    assert state_rows[1]["interpolation_method"] == "forward_fill_string_state"


def test_string_state_carries_across_day_boundary() -> None:
    previous_day = DAY - timedelta(days=1)
    previous_start, _ = day_bounds(previous_day, "Europe/Berlin")
    current_start, _ = day_bounds(DAY, "Europe/Berlin")
    string_sensor_id = _sensor_id(kind=SensorKind.STRING)
    previous_table = build_normalized_table(
        [_record(string_sensor_id, previous_start + timedelta(hours=23), "room_off")],
        previous_day,
    )

    current_rows = build_normalized_table(
        [_record(string_sensor_id, current_start + timedelta(minutes=15), "on")],
        DAY,
        previous_normalized_table=previous_table,
    ).to_pylist()
    state_rows = [row for row in current_rows if row["entity_id"] == string_sensor_id]

    assert [row["value_string"] for row in state_rows[:3]] == [
        "room_off",
        "on",
        "on",
    ]
    assert state_rows[0]["interpolated_from_time"] == previous_start + timedelta(hours=23)


def test_configured_numeric_boolean_encoding_is_explicitly_normalized() -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    boolean_sensor_id = _sensor_id(kind=SensorKind.BOOLEAN)
    table = build_normalized_table(
        [
            _record(boolean_sensor_id, start, 0.0),
            _record(boolean_sensor_id, start + timedelta(minutes=30), 1.0),
        ],
        DAY,
    )
    rows = [
        row for row in table.to_pylist() if row["entity_id"] == boolean_sensor_id
    ]

    assert rows[0]["value_type"] == "bool"
    assert rows[0]["value_bool"] is False
    assert rows[0]["status"] == "measured"
    assert rows[1]["value_bool"] is False
    assert rows[1]["status"] == "interpolated"
    assert rows[2]["value_bool"] is True
    assert rows[2]["status"] == "measured"


def test_boolean_state_carries_across_day_boundary_from_previous_normalized_day() -> None:
    previous_day = DAY - timedelta(days=1)
    previous_start, _ = day_bounds(previous_day, "Europe/Berlin")
    current_start, _ = day_bounds(DAY, "Europe/Berlin")
    boolean_sensor_id = _sensor_id(kind=SensorKind.BOOLEAN)
    previous_table = build_normalized_table(
        [
            _record(
                boolean_sensor_id,
                previous_start + timedelta(hours=23, minutes=45),
                True,
            )
        ],
        previous_day,
    )

    rows = build_normalized_table(
        [], DAY, previous_normalized_table=previous_table
    ).to_pylist()
    state_rows = [row for row in rows if row["entity_id"] == boolean_sensor_id]

    assert state_rows[0]["_time"] == current_start
    assert state_rows[0]["value_bool"] is True
    assert state_rows[0]["status"] == "interpolated"
    assert state_rows[0]["interpolated_from_time"] == (
        previous_start + timedelta(hours=23, minutes=45)
    )
    assert all(row["value_bool"] is True for row in state_rows)


def test_numeric_state_carries_across_day_boundary_from_previous_normalized_day() -> None:
    previous_day = DAY - timedelta(days=1)
    previous_start, _ = day_bounds(previous_day, "Europe/Berlin")
    temperature_id = _sensor_id(role="temperature")
    previous_table = build_normalized_table(
        [
            _record(
                temperature_id,
                previous_start + timedelta(hours=23, minutes=45),
                19.5,
            )
        ],
        previous_day,
    )

    rows = build_normalized_table(
        [], DAY, previous_normalized_table=previous_table
    ).to_pylist()
    temperature_rows = [row for row in rows if row["entity_id"] == temperature_id]

    assert temperature_rows[0]["value_float"] == 19.5
    assert temperature_rows[0]["status"] == "interpolated"
    assert temperature_rows[0]["interpolated_from_time"] == (
        previous_start + timedelta(hours=23, minutes=45)
    )
    assert all(row["value_float"] == 19.5 for row in temperature_rows)


def test_event_sensor_is_not_boolean_forward_filled_across_days() -> None:
    previous_day = DAY - timedelta(days=1)
    previous_start, _ = day_bounds(previous_day, "Europe/Berlin")
    event_sensor_id = _sensor_id(kind=SensorKind.EVENT)
    previous_table = build_normalized_table(
        [_record(event_sensor_id, previous_start, True)], previous_day
    )

    rows = build_normalized_table(
        [], DAY, previous_normalized_table=previous_table
    ).to_pylist()
    event_rows = [row for row in rows if row["entity_id"] == event_sensor_id]

    assert event_rows[0]["status"] == "missing"
    assert event_rows[0]["event_values"] == []


def test_quality_report_counts_held_temperature_values_separately() -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    temperature_id = _sensor_id(role="temperature")
    normalized = build_normalized_table(
        [
            _record(temperature_id, start, 20.0),
            _record(temperature_id, start + timedelta(minutes=45), 20.1),
        ],
        DAY,
    )

    report = build_data_quality_report(normalized, DAY, "Europe/Berlin")
    sensor = next(item for item in report["sensors"] if item["sensor"] == temperature_id)

    assert sensor["records"] == 2
    assert sensor["missing_count"] == 0
    assert sensor["interpolated_count"] == 94
    assert sensor["interpolated_percentage"] == 97.92


def test_reprocess_from_raw_fills_derived_numeric_gaps_without_changing_raw(
    tmp_path,
) -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    temperature_id = _sensor_id(role="temperature")
    raw_records = [
        _record(temperature_id, start, 20.0),
        _record(temperature_id, start + timedelta(minutes=45), 20.1),
    ]
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    day_data = data_root / DAY.isoformat()
    day_data.mkdir(parents=True)
    raw_path = day_data / "raw_day.parquet"
    pq.write_table(build_raw_table(raw_records), raw_path)
    raw_hash_before = hashlib.sha256(raw_path.read_bytes()).hexdigest()

    normalized_path, quality_path = reprocess_day_from_raw(
        DAY, data_root, reports_root
    )
    normalized = pq.read_table(normalized_path).to_pylist()
    temperature = [row for row in normalized if row["entity_id"] == temperature_id]
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    temperature_quality = next(
        sensor for sensor in quality["sensors"] if sensor["sensor"] == temperature_id
    )

    assert [row["status"] for row in temperature[:4]] == [
        "measured",
        "interpolated",
        "interpolated",
        "measured",
    ]
    assert temperature[1]["value_float"] == 20.0
    assert temperature_quality["interpolated_count"] == 94
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == raw_hash_before


def test_refresh_from_influx_archives_old_raw_and_adds_new_registry_sensors(
    tmp_path, monkeypatch
) -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    temperature_id = _sensor_id(role="temperature")
    compressor_id = _sensor_id(role="compressor_speed")
    original_records = [_record(temperature_id, start, 20.0)]
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    write_day_artifacts(
        DAY,
        build_raw_table(original_records),
        build_normalized_table(original_records, DAY),
        build_data_quality_report(
            build_normalized_table(original_records, DAY), DAY, "Europe/Berlin"
        ),
        data_root,
        reports_root,
    )
    raw_path = data_root / DAY.isoformat() / "raw_day.parquet"
    original_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    refreshed_records = [
        *original_records,
        _record(compressor_id, start + timedelta(minutes=15), 40),
    ]
    monkeypatch.setattr(
        "modules.pull_data.fetch_influx_records",
        lambda day, timezone_name: refreshed_records,
    )

    raw_path, normalized_path, quality_path, revision_path = refresh_day_from_influx(
        DAY, data_root, reports_root
    )

    assert hashlib.sha256(revision_path.read_bytes()).hexdigest() == original_hash
    assert revision_path.parent.name == "raw_revisions"
    refreshed_raw = pq.read_table(raw_path).to_pylist()
    assert {row["entity_id"] for row in refreshed_raw} == {
        temperature_id,
        compressor_id,
    }
    compressor_rows = [
        row
        for row in pq.read_table(normalized_path).to_pylist()
        if row["entity_id"] == compressor_id
    ]
    assert compressor_rows[0]["status"] == "missing"
    assert compressor_rows[1]["status"] == "measured"
    assert compressor_rows[2]["status"] == "interpolated"
    assert quality_path.is_file()


def test_reprocess_from_raw_interpolates_pv_and_soc_without_changing_raw(
    tmp_path,
) -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    pv_id = next(sensor.entity_id for sensor in SENSORS if sensor.entity_name == "pv")
    soc_id = _sensor_id(role="state_of_charge")
    raw_records = [
        _record(pv_id, start + timedelta(minutes=15), 5.0),
        _record(pv_id, start + timedelta(minutes=30), 100.0),
        _record(pv_id, start + timedelta(hours=4), 0.0),
        _record(soc_id, start + timedelta(minutes=15), 20),
        _record(soc_id, start + timedelta(minutes=75), 24),
    ]
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    day_data = data_root / DAY.isoformat()
    day_data.mkdir(parents=True)
    raw_path = day_data / "raw_day.parquet"
    pq.write_table(build_raw_table(raw_records), raw_path)
    raw_hash_before = hashlib.sha256(raw_path.read_bytes()).hexdigest()

    normalized_path, _ = reprocess_day_from_raw(DAY, data_root, reports_root)
    rows = pq.read_table(normalized_path).to_pylist()
    pv_rows = [row for row in rows if row["entity_id"] == pv_id]
    soc_rows = [row for row in rows if row["entity_id"] == soc_id]

    assert pv_rows[0]["status"] == "interpolated"
    assert pv_rows[0]["value_int"] == 0
    assert pv_rows[-1]["status"] == "interpolated"
    assert pv_rows[-1]["value_int"] == 0
    assert soc_rows[2]["status"] == "interpolated"
    assert soc_rows[2]["value_int"] == 20
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == raw_hash_before


def test_null_and_nan_are_missing_without_removing_grid_rows() -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    temperature_id = _sensor_id(role="temperature")
    outdoor_temperature_id = next(
        sensor.entity_id
        for sensor in SENSORS
        if sensor.role == "temperature" and sensor.entity_type == "ENVIRONMENT"
    )
    records = [
        _record(temperature_id, start, None),
        _record(outdoor_temperature_id, start, math.nan),
    ]

    rows = build_normalized_table(records, DAY).to_pylist()
    temperatures = {
        row["entity_id"]: row for row in rows if row["_time"] == start
    }

    assert len(rows) == len(SENSORS) * 96
    assert temperatures[temperature_id]["status"] == "missing"
    assert temperatures[temperature_id]["value_type"] == "null"
    assert temperatures[outdoor_temperature_id]["status"] == "missing"
    assert math.isnan(temperatures[outdoor_temperature_id]["value_float"])


def test_sensor_type_mismatch_is_preserved_and_flagged() -> None:
    start, _ = day_bounds(DAY, "Europe/Berlin")
    rows = build_normalized_table(
        [_record(_sensor_id(role="temperature"), start, True)], DAY
    ).to_pylist()
    temperature_id = _sensor_id(role="temperature")
    measurement = next(row for row in rows if row["entity_id"] == temperature_id)

    assert measurement["value_bool"] is True
    assert measurement["type_mismatch"] is True


def test_write_day_artifacts_refuses_to_overwrite_existing_data(tmp_path) -> None:
    raw = build_raw_table([])
    normalized = build_normalized_table([], DAY)
    report = {"date": DAY.isoformat(), "sensors": []}
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"

    paths = write_day_artifacts(DAY, raw, normalized, report, data_root, reports_root)
    assert pq.read_table(paths[0]).num_rows == 0
    assert pq.read_table(paths[1]).num_rows == len(SENSORS) * 96
    assert paths[2].exists()

    with pytest.raises(FileExistsError):
        write_day_artifacts(DAY, raw, normalized, report, data_root, reports_root)


def test_write_day_artifacts_preserves_other_reports_in_day_directory(tmp_path) -> None:
    raw = build_raw_table([])
    normalized = build_normalized_table([], DAY)
    report = {"date": DAY.isoformat(), "sensors": []}
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    report_day = reports_root / DAY.isoformat()
    report_day.mkdir(parents=True)
    weekly_report = report_day / "weekly_features.json"
    weekly_report.write_text("{}", encoding="utf-8")

    paths = write_day_artifacts(DAY, raw, normalized, report, data_root, reports_root)

    assert paths[2].exists()
    assert weekly_report.read_text(encoding="utf-8") == "{}"