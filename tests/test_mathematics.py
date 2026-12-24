from datetime import date, datetime, timedelta, timezone
import json
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from modules.mathematics import compute_daily_features, run_daily_features

UTC = timezone.utc
DAY = date(2026, 1, 15)


def _row(
    sensor_id: str,
    entity_type: str,
    entity_name: str,
    sensor_name: str,
    sensor_type: str,
    timestamp: datetime,
    *,
    value: int | float | bool | str | None = None,
    value_type: str | None = None,
    status: str = "measured",
    type_mismatch: bool = False,
    event_values: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    data_type = (
        "event"
        if sensor_type == "event"
        else "boolean"
        if isinstance(value, bool)
        else "string"
        if isinstance(value, str)
        else "numeric"
    )
    return {
        "_time": timestamp,
        "entity_id": sensor_id,
        "entity_type": entity_type,
        "entity_name": entity_name,
        "heating_circuit": 1 if entity_type == "ROOM" else None,
        "analysis_domains": [],
        "sensor_name": sensor_name,
        "sensor_type": data_type,
        "sensor_role": sensor_type,
        "data_type": data_type,
        "value_type": value_type or ("bool" if isinstance(value, bool) else "string" if isinstance(value, str) else "float" if value is not None else "null"),
        "value_int": value if isinstance(value, int) and not isinstance(value, bool) else None,
        "value_float": value if isinstance(value, float) else None,
        "value_bool": value if isinstance(value, bool) else None,
        "value_string": value if isinstance(value, str) else None,
        "event_values": event_values,
        "type_mismatch": type_mismatch,
        "status": status,
    }


def _inputs(rows: list[dict[str, object]], sensor_ids: set[str]) -> tuple[pa.Table, dict[str, object]]:
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {
            b"home_energy_ai": json.dumps(
                {
                    "interval_minutes": 15,
                    "timezone": "Europe/Berlin",
                    "analysis_config": {
                        "thermal": {
                            "cooling_rate_threshold_per_hour": 0.05,
                            "heating_rate_threshold_per_hour": 0.05,
                            "minimum_phase_duration_minutes": 30,
                            "maximum_observation_gap_minutes": 30,
                        }
                    },
                }
            ).encode()
        }
    )
    report = {
        "date": DAY.isoformat(),
        "sensors": [
            {
                "sensor": sensor_id,
                "expected_records": 100,
                "records": 75,
                "missing_count": 20,
                "missing_percentage": 20.0,
                "interpolated_count": 5,
                "interpolated_percentage": 5.0,
                "quality_score": 80.0,
            }
            for sensor_id in sensor_ids
        ],
    }
    return table, report


def _entity(features: dict[str, object], entity_type: str, name: str) -> dict[str, object]:
    return next(
        item
        for item in features["entities"]
        if item["entity_type"] == entity_type and item["entity_name"] == name
    )


def test_room_statistics_and_configured_thermal_phases_have_quality_metadata() -> None:
    start = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    values = [20.0, 19.5, 19.0, 19.5, 20.0]
    sensor_id = "arbitrary-room-sensor"
    rows = [
        _row(
            sensor_id,
            "ROOM",
            "suite_alpha",
            "air_temperature",
            "temperature",
            start + timedelta(minutes=15 * index),
            value=value,
            status="interpolated" if index == 2 else "measured",
        )
        for index, value in enumerate(values)
    ]
    table, quality = _inputs(rows, {sensor_id})

    features = compute_daily_features(table, quality)
    metrics = _entity(features, "ROOM", "suite_alpha")["metrics"]
    temperature = metrics["temperature"]

    assert temperature["minimum"]["value"] == 19.0
    assert temperature["maximum"]["value"] == 20.0
    assert temperature["mean"]["value"] == 19.6
    assert temperature["median"]["value"] == 19.5
    assert temperature["daily_amplitude"]["value"] == 1.0
    assert temperature["timestamp_of_minimum"]["value"] == (start + timedelta(minutes=30)).isoformat()
    assert temperature["mean"]["records_used"] == 5
    assert temperature["mean"]["data_quality_score"] == 80.0
    assert temperature["mean"]["missing_percentage"] == 20.0
    assert temperature["mean"]["interpolated_percentage"] == 5.0
    assert _entity(features, "ROOM", "suite_alpha")["heating_circuit"] == 1
    assert metrics["thermal_phases"]["cooling"]["count"]["value"] == 1
    assert metrics["thermal_phases"]["heating"]["count"]["value"] == 1
    assert metrics["thermal_phases"]["cooling"]["count"]["records_used"] == 5


def test_energy_sources_are_discovered_from_entity_metadata() -> None:
    start = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    sensor_id = "new-source-id"
    rows = [
        _row(sensor_id, "ENERGY", "new_source", "output", "power", start, value=2.0),
        _row(sensor_id, "ENERGY", "new_source", "output", "power", start + timedelta(minutes=15), value=4.0),
    ]
    table, quality = _inputs(rows, {sensor_id})

    features = compute_daily_features(table, quality)
    output = _entity(features, "ENERGY", "new_source")["metrics"]["sensors"]["output"]

    assert output["minimum"]["value"] == 2.0
    assert output["maximum"]["value"] == 4.0
    assert output["mean"]["value"] == 3.0
    assert output["total"]["value"] == 6.0
    assert all("data_quality_score" in metric for metric in output.values())


def test_technical_state_runtime_and_generic_flow_pairing() -> None:
    start = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    rows = []
    state_id = "component-state"
    flow_id = "primary-flow"
    return_id = "secondary-flow"
    for index, state in enumerate([False, True, True, False]):
        timestamp = start + timedelta(minutes=15 * index)
        rows.extend(
            [
                _row(state_id, "TECHNICAL", "plant_alpha", "active_state", "operating_state", timestamp, value=state),
                _row(flow_id, "TECHNICAL", "plant_alpha", "supply", "flow_temperature", timestamp, value=35.0 + index),
                _row(return_id, "TECHNICAL", "plant_alpha", "return", "return_temperature", timestamp, value=30.0 + index),
            ]
        )
    table, quality = _inputs(rows, {state_id, flow_id, return_id})

    metrics = _entity(compute_daily_features(table, quality), "TECHNICAL", "plant_alpha")["metrics"]

    state = metrics["components"]["active_state"]
    assert state["starts"]["value"] == 1
    assert state["stops"]["value"] == 1
    assert state["cycles"]["value"] == 1
    assert state["runtime_minutes"]["value"] == 30.0
    assert state["shortest_runtime_minutes"]["value"] == 30.0
    assert metrics["flow"]["average_delta_t"]["value"] == 5.0
    assert metrics["flow"]["minimum_delta_t"]["value"] == 5.0
    assert metrics["flow"]["maximum_delta_t"]["value"] == 5.0


def test_heat_pump_energy_uses_last_measured_daily_counters() -> None:
    electricity_id = "heat-pump-electricity-counter"
    thermal_id = "heat-pump-thermal-counter"
    previous_start = datetime(2026, 1, 14, 20, 0, tzinfo=UTC)
    current_start = datetime(2026, 1, 15, 8, 0, tzinfo=UTC)
    previous_rows = [
        _row(electricity_id, "TECHNICAL", "plant_alpha", "electricity", "electrical_energy_consumption_counter", previous_start, value=8.0),
        _row(electricity_id, "TECHNICAL", "plant_alpha", "electricity", "electrical_energy_consumption_counter", previous_start + timedelta(hours=3), value=9.0),
        _row(thermal_id, "TECHNICAL", "plant_alpha", "thermal", "thermal_energy_counter", previous_start, value=100.0),
        _row(thermal_id, "TECHNICAL", "plant_alpha", "thermal", "thermal_energy_counter", previous_start + timedelta(hours=3), value=110.0),
    ]
    current_rows = [
        _row(electricity_id, "TECHNICAL", "plant_alpha", "electricity", "electrical_energy_consumption_counter", current_start, value=10.0),
        _row(electricity_id, "TECHNICAL", "plant_alpha", "electricity", "electrical_energy_consumption_counter", current_start + timedelta(hours=12), value=15.0),
        _row(electricity_id, "TECHNICAL", "plant_alpha", "electricity", "electrical_energy_consumption_counter", current_start + timedelta(hours=15), value=18.0, status="interpolated"),
        _row(thermal_id, "TECHNICAL", "plant_alpha", "thermal", "thermal_energy_counter", current_start, value=115.0),
        _row(thermal_id, "TECHNICAL", "plant_alpha", "thermal", "thermal_energy_counter", current_start + timedelta(hours=14), value=130.0),
    ]
    table, quality = _inputs(current_rows, {electricity_id, thermal_id})
    previous_table, _ = _inputs(previous_rows, {electricity_id, thermal_id})

    metrics = _entity(
        compute_daily_features(table, quality, previous_table),
        "TECHNICAL",
        "plant_alpha",
    )["metrics"]["heat_pump_energy"]

    assert metrics["electricity_consumption"]["value"] == 6.0
    assert metrics["thermal_energy"]["value"] == 20.0
    assert metrics["cop"]["value"] == round(20.0 / 6.0, 4)
    assert metrics["counter_status"] == {
        "electricity_consumption": "ok",
        "thermal_energy": "ok",
        "cop": "ok",
    }


def test_string_heating_states_preserve_reasons_and_derive_activity() -> None:
    start = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    state_id = "circuit-heat-request"
    states = ["room_off", "on", "on", "inflow_off", "future_off"]
    rows = [
        _row(
            state_id,
            "TECHNICAL",
            "plant_alpha",
            "heat_request",
            "operating_state",
            start + timedelta(minutes=15 * index),
            value=state,
            status="interpolated" if index == 2 else "measured",
        )
        for index, state in enumerate(states)
    ]
    table, quality = _inputs(rows, {state_id})

    features = compute_daily_features(table, quality)
    component = _entity(features, "TECHNICAL", "plant_alpha")["metrics"][
        "components"
    ]["heat_request"]
    distribution = component["state_distribution"]
    state_counts = {item["state"]: item for item in distribution["states"]}
    pattern = features["system_patterns"]["heating_request_state_distribution"][0]

    assert component["starts"]["value"] == 1
    assert component["stops"]["value"] == 1
    assert component["runtime_minutes"]["value"] == 30.0
    assert distribution["records_used"] == 5
    assert distribution["measured_records"] == 4
    assert distribution["carried_forward_records"] == 1
    assert state_counts["on"]["interval_count"] == 2
    assert state_counts["on"]["carried_forward_count"] == 1
    assert state_counts["future_off"]["interval_count"] == 1
    assert pattern["heating_signal"] == "plant_alpha.heat_request"
    assert pattern["records_used"] == 5


def test_heating_request_intervals_include_end_reasons() -> None:
    start = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    state_id = "circuit-heat-request"
    states = [
        "room_off",
        "on",
        "off",
        "on",
        "flow_off",
        "on",
        "temporary_off",
        "on",
        "room_off",
        "on",
        "outdoor_off",
        "on",
        "inflow_off",
    ]
    rows = [
        _row(
            state_id,
            "TECHNICAL",
            "plant_alpha",
            "heat_request",
            "operating_state",
            start + timedelta(minutes=15 * index),
            value=state,
        )
        for index, state in enumerate(states)
    ]
    table, quality = _inputs(rows, {state_id})

    intervals = compute_daily_features(table, quality)["system_patterns"][
        "heating_request_intervals"
    ]

    assert [interval["end_reason"] for interval in intervals] == [
        "ausgeschaltet",
        "Umwälzung aus",
        "Warmwasser Vorrang",
        "Raumtemperatur erreicht",
        "Außentemperatur warm",
        "Quellenpumpe aus",
    ]


def test_all_known_off_reasons_are_inactive_and_type_mismatches_are_ignored() -> None:
    start = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    state_id = "circuit-heat-request"
    states = [
        "off",
        "flow_off",
        "temporary_off",
        "room_off",
        "outdoor_off",
        "inflow_off",
        "on",
        "off",
        "on",
    ]
    rows = [
        _row(
            state_id,
            "TECHNICAL",
            "plant_alpha",
            "heat_request",
            "operating_state",
            start + timedelta(minutes=15 * index),
            value=state,
            type_mismatch=index == len(states) - 1,
        )
        for index, state in enumerate(states)
    ]
    table, quality = _inputs(rows, {state_id})

    features = compute_daily_features(table, quality)
    component = _entity(features, "TECHNICAL", "plant_alpha")["metrics"][
        "components"
    ]["heat_request"]
    reasons = {
        item["state"]
        for item in component["state_distribution"]["states"]
    }

    assert component["starts"]["value"] == 1
    assert component["stops"]["value"] == 1
    assert component["runtime_minutes"]["value"] == 15.0
    assert "on" in reasons
    assert "off" in reasons
    assert len(reasons) == 7


def test_system_patterns_hourly_profile_averages_curves_in_local_hours() -> None:
    ids = {"room", "out", "flow", "ret", "soll", "req", "compressor"}
    rows = []
    for index in range(4):
        moment = datetime(2026, 1, 14, 5, 0, tzinfo=UTC) + timedelta(minutes=15 * index)
        rows.extend(
            [
                _row("room", "ROOM", "suite_alpha", "temperature", "temperature", moment, value=20.0 + index),
                _row("out", "ENVIRONMENT", "outdoor", "temperature", "temperature", moment, value=4.0),
                _row("flow", "TECHNICAL", "plant_alpha", "flow", "flow_temperature", moment, value=35.0),
                _row("ret", "TECHNICAL", "plant_alpha", "return", "return_temperature", moment, value=30.0),
                _row("soll", "TECHNICAL", "plant_alpha", "target", "selected_target_temperature", moment, value=36.0),
                _row("req", "TECHNICAL", "plant_alpha", "heat_request", "operating_state", moment, value=index < 2),
                _row("compressor", "TECHNICAL", "plant_alpha", "compressor", "compressor_speed", moment, value=55.0),
            ]
        )
    table, quality = _inputs(rows, ids)

    hourly = compute_daily_features(table, quality)["system_patterns"]["hourly_profile"]

    assert hourly == [
        {
            "hour": 6,
            "outdoor_c": 4.0,
            "flow_c": 35.0,
            "return_c": 30.0,
            "delta_t_c": 5.0,
            "return_target_c": 36.0,
            "compressor_speed_pct": 55.0,
            "heat_request_share": 0.5,
            "rooms": {"suite_alpha": 21.5},
        }
    ]


def test_office_reference_comparison_uses_aligned_night_values_without_mixing_rooms() -> None:
    zone = ZoneInfo("Europe/Berlin")
    rows = []
    for hour, minute, control, reference, status in [
        (0, 0, 22.0, 20.0, "measured"),
        (5, 45, 22.5, 21.0, "interpolated"),
        (6, 0, 24.0, 20.0, "measured"),
        (21, 45, 24.0, 20.0, "measured"),
        (22, 0, 23.0, 21.0, "measured"),
        (23, 0, 22.0, None, "missing"),
    ]:
        timestamp = datetime(2026, 1, 15, hour, minute, tzinfo=zone).astimezone(UTC)
        rows.extend([
            _row("control", "ROOM", "Buero", "temperature", "temperature", timestamp, value=control),
            _row("reference", "ROOM", "Buero", "reference_temperature", "reference_temperature", timestamp, value=reference, status=status),
        ])
    table, quality = _inputs(rows, {"control", "reference"})

    features = compute_daily_features(table, quality)
    metrics = _entity(features, "ROOM", "Buero")["metrics"]
    comparison = features["system_patterns"]["room_reference_comparisons"][0]
    night = comparison["non_usage_2200_0600"]

    assert metrics["temperature"]["mean"]["value"] == pytest.approx(137.5 / 6)
    assert (comparison["control_sensor"], comparison["reference_sensor"]) == ("temperature", "reference_temperature")
    assert (night["expected_intervals"], night["paired_intervals"]) == (4, 3)
    assert (night["both_measured_intervals"], night["carried_forward_intervals"]) == (2, 1)
    assert night["mean_control_minus_reference_c"] == 1.833
    assert night["median_control_minus_reference_c"] == 2.0
    assert night["minimum_control_minus_reference_c"] == 1.5
    assert night["maximum_control_minus_reference_c"] == 2.0
    assert comparison["all_day"]["paired_intervals"] == 5


@pytest.mark.parametrize(("day", "night_intervals"), [
    (date(2026, 3, 29), 28),
    (date(2026, 10, 25), 36),
])
def test_reference_night_window_handles_dst_and_missing_data(day: date, night_intervals: int) -> None:
    zone = ZoneInfo("Europe/Berlin")
    start = datetime.combine(day, datetime.min.time(), zone).astimezone(UTC)
    end = datetime.combine(day + timedelta(days=1), datetime.min.time(), zone).astimezone(UTC)
    rows = []
    timestamp = start
    while timestamp < end:
        rows.extend([
            _row("control", "ROOM", "Buero", "temperature", "temperature", timestamp, value=22.0),
            _row("reference", "ROOM", "Buero", "reference_temperature", "reference_temperature", timestamp, value=None, status="missing"),
        ])
        timestamp += timedelta(minutes=15)
    table, quality = _inputs(rows, {"control", "reference"})
    night = compute_daily_features(table, quality)["system_patterns"]["room_reference_comparisons"][0]["non_usage_2200_0600"]

    assert night["expected_intervals"] == night_intervals
    assert night["paired_intervals"] == 0
    assert night["mean_control_minus_reference_c"] is None


def test_system_patterns_report_outdoor_temperature_at_local_morning_and_afternoon() -> None:
    outdoor_id = "outdoor-temperature"
    rows = [
        _row(outdoor_id, "ENVIRONMENT", "outdoor", "temperature", "temperature", moment, value=value)
        for moment, value in (
            (datetime(2026, 1, 14, 5, 0, tzinfo=UTC), 4.0),
            (datetime(2026, 1, 14, 14, 0, tzinfo=UTC), 17.0),
        )
    ]
    table, quality = _inputs(rows, {outdoor_id})

    profile = compute_daily_features(table, quality)["system_patterns"]["outdoor_day_profile"]

    assert profile == {
        "temperature_0600_c": 4.0,
        "temperature_1500_c": 17.0,
        "rise_0600_to_1500_c": 13.0,
    }


def test_system_patterns_compare_room_response_heating_flow_and_outdoor() -> None:
    start = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    rows = []
    room_id = "room-temperature"
    outdoor_id = "outdoor-temperature"
    state_id = "heat-request"
    flow_id = "heat-flow"
    return_id = "heat-return"
    return_id = "heat-return"
    room_values = [20.0, 20.0, 20.0, 20.25, 20.5, 20.75, 21.0]
    flow_values = [30.0, 30.0, 34.0, 35.0, 36.0, 37.0, 38.0]
    return_values = [28.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0]
    heat_states = [False, False, True, True, True, True, True]
    sensor_ids = {room_id, outdoor_id, state_id, flow_id, return_id}
    for index, (room_value, flow_value, return_value, heat_state) in enumerate(
        zip(room_values, flow_values, return_values, heat_states)
    ):
        timestamp = start + timedelta(minutes=15 * index)
        rows.extend(
            [
                _row(room_id, "ROOM", "suite_alpha", "temperature", "temperature", timestamp, value=room_value),
                _row(outdoor_id, "ENVIRONMENT", "outdoor", "temperature", "temperature", timestamp, value=5.0),
                _row(state_id, "TECHNICAL", "plant_alpha", "heat_request", "operating_state", timestamp, value=heat_state),
                _row(flow_id, "TECHNICAL", "plant_alpha", "flow", "flow_temperature", timestamp, value=flow_value),
                _row(return_id, "TECHNICAL", "plant_alpha", "return", "return_temperature", timestamp, value=return_value),
            ]
        )
    table, quality = _inputs(rows, sensor_ids)

    features = compute_daily_features(table, quality)
    patterns = features["system_patterns"]
    response = patterns["room_heating_response"][0]
    flow = patterns["flow_delta_by_heating_state"][0]
    outdoor = _entity(features, "ENVIRONMENT", "outdoor")["metrics"]["sensors"]["temperature"]

    heating_response = response["temperature_change_by_heating_state"]
    assert heating_response["heating_on"]["interval_count"] == 4
    assert heating_response["heating_on"]["mean_c_per_hour"] == 1.0
    assert heating_response["heating_off"]["interval_count"] == 2
    assert response["temperature_change_after_heating_start_60min"]["mean_c"] == 1.0
    assert response["heating_signal"] == "plant_alpha.heat_request"
    assert response["indoor_outdoor"]["mean_difference_c"] == 15.357
    assert flow["heating_on"]["mean_delta_t_c"] == 5.0
    assert flow["heating_off"]["mean_delta_t_c"] == 2.0
    assert outdoor["mean"]["value"] == 5.0


def test_heating_curve_comparison_interpolates_active_samples_by_outdoor_band() -> None:
    outdoor_id = "outdoor-temperature"
    flow_id = "heat-flow"
    return_id = "heat-return"
    request_id = "heat-request"
    compressor_id = "compressor-speed"
    start = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    samples = [
        (4.5, 36.0, 29.0, True),
        (0.0, 20.0, 20.0, False),
        (36.0, 20.0, 20.0, True),
    ]
    rows = []
    for index, (outdoor, flow, return_temperature, requested) in enumerate(samples):
        timestamp = start + timedelta(minutes=15 * index)
        rows.extend(
            [
                _row(outdoor_id, "ENVIRONMENT", "outdoor", "temperature", "temperature", timestamp, value=outdoor),
                _row(flow_id, "TECHNICAL", "plant_alpha", "flow", "flow_temperature", timestamp, value=flow),
                _row(return_id, "TECHNICAL", "plant_alpha", "return", "return_temperature", timestamp, value=return_temperature),
                _row(request_id, "TECHNICAL", "plant_alpha", "heat_request", "operating_state", timestamp, value=requested),
                _row(compressor_id, "TECHNICAL", "plant_alpha", "compressor", "compressor_speed", timestamp, value=42.0 + index),
            ]
        )
    table, quality = _inputs(
        rows, {outdoor_id, flow_id, return_id, request_id, compressor_id}
    )
    metadata = json.loads(table.schema.metadata[b"home_energy_ai"])
    metadata["analysis_config"]["heating_curve"] = {
        "maximum_return_temperature_c": 42.0,
        "points": [
            [-10.0, 36.0],
            [0.0, 32.0],
            [10.0, 27.0],
            [25.0, 23.0],
            [35.0, 20.0],
        ],
    }
    table = table.replace_schema_metadata(
        {b"home_energy_ai": json.dumps(metadata).encode()}
    )

    patterns = compute_daily_features(table, quality)["system_patterns"]
    comparison = patterns["heating_curve_comparison"][0]

    assert patterns["configured_heating_curve"]["maximum_return_temperature_c"] == 42.0
    assert comparison["active_heating_sample_count"] == 1
    assert comparison["out_of_curve_range_sample_count"] == 1
    assert comparison["mean_expected_return_c"] == 29.75
    assert comparison["mean_actual_return_c"] == 29.0
    assert comparison["mean_deviation_c"] == -0.75
    assert comparison["outdoor_bands"][1]["sample_count"] == 1
    assert comparison["outdoor_bands"][1]["mean_deviation_c"] == -0.75
    assert comparison["outdoor_bands"][1]["compressor_speed_sample_count"] == 1
    assert comparison["outdoor_bands"][1]["mean_compressor_speed_pct"] == 42.0
    assert comparison["outdoor_bands"][1]["minimum_nonzero_compressor_speed_pct"] == 42.0


def test_system_patterns_treat_interpolated_room_temperatures_as_values() -> None:
    start = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    room_id = "room-temperature"
    state_id = "heat-request"
    rows = [
        _row(
            room_id,
            "ROOM",
            "suite_alpha",
            "temperature",
            "temperature",
            start + timedelta(minutes=15 * index),
            value=value,
            status="interpolated" if index == 1 else "measured",
        )
        for index, value in enumerate((20.0, 20.5, 21.0))
    ]
    rows.extend(
        _row(
            state_id,
            "TECHNICAL",
            "plant_alpha",
            "heat_request",
            "operating_state",
            start + timedelta(minutes=15 * index),
            value=True,
        )
        for index in range(3)
    )
    table, quality = _inputs(rows, {room_id, state_id})

    patterns = compute_daily_features(table, quality)["system_patterns"]

    assert patterns["room_heating_response"][0][
        "temperature_change_by_heating_state"
    ]["heating_on"]["interval_count"] == 2


def test_event_sensor_counts_events_and_pairs_boolean_durations() -> None:
    start = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    sensor_id = "generic-event-id"
    rows = [
        _row(
            sensor_id,
            "TECHNICAL",
            "water_system",
            "usage_event",
            "event",
            start,
            status="measured",
            event_values=[{"_time": start, "value_type": "bool", "value_bool": True}],
        ),
        _row(
            sensor_id,
            "TECHNICAL",
            "water_system",
            "usage_event",
            "event",
            start + timedelta(minutes=30),
            status="measured",
            event_values=[
                {
                    "_time": start + timedelta(minutes=30),
                    "value_type": "bool",
                    "value_bool": False,
                }
            ],
        ),
    ]
    table, quality = _inputs(rows, {sensor_id})
    quality["sensors"][0].update(
        expected_records=None,
        missing_count=None,
        missing_percentage=None,
        interpolated_count=None,
        interpolated_percentage=None,
        quality_score=None,
    )

    feature = _entity(compute_daily_features(table, quality), "TECHNICAL", "water_system")
    event = feature["metrics"]["events"]["usage_event"]

    assert event["event_count"]["value"] == 1
    assert event["average_duration_minutes"]["value"] == 30.0
    assert event["longest_duration_minutes"]["value"] == 30.0
    assert event["event_count"]["missing_percentage"] is None


def test_event_analysis_is_not_limited_to_technical_entities() -> None:
    timestamp = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    sensor_id = "room-window-event"
    table, quality = _inputs(
        [
            _row(
                sensor_id,
                "ROOM",
                "room_delta",
                "window_state",
                "event",
                timestamp,
                status="measured",
                event_values=[
                    {"_time": timestamp, "value_type": "bool", "value_bool": True}
                ],
            )
        ],
        {sensor_id},
    )
    quality["sensors"][0].update(
        expected_records=None,
        missing_count=None,
        missing_percentage=None,
        interpolated_count=None,
        interpolated_percentage=None,
        quality_score=None,
    )

    room = _entity(compute_daily_features(table, quality), "ROOM", "room_delta")

    assert room["metrics"]["events"]["window_state"]["event_count"]["value"] == 1


def test_each_emitted_metric_has_quality_metadata() -> None:
    start = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    sensor_id = "quality-check-sensor"
    rows = [
        _row(sensor_id, "ENERGY", "source", "sample", "power", start, value=3.0)
    ]
    table, quality = _inputs(rows, {sensor_id})

    features = compute_daily_features(table, quality)
    metrics = _entity(features, "ENERGY", "source")["metrics"]["sensors"]["sample"]

    for metric in metrics.values():
        assert set(metric) == {
            "value",
            "records_used",
            "data_quality_score",
            "missing_percentage",
            "interpolated_percentage",
        }


def test_all_missing_room_still_carries_quality_context() -> None:
    timestamp = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    sensor_id = "fully-missing-room-sensor"
    row = _row(
        sensor_id,
        "ROOM",
        "room_gamma",
        "temperature_probe",
        "temperature",
        timestamp,
        status="missing",
    )
    table, quality = _inputs([row], {sensor_id})
    quality["sensors"][0].update(
        records=0,
        missing_count=100,
        missing_percentage=100.0,
        interpolated_count=0,
        interpolated_percentage=0.0,
        quality_score=0.0,
    )

    temperature = _entity(
        compute_daily_features(table, quality), "ROOM", "room_gamma"
    )["metrics"]["temperature"]

    assert temperature["mean"]["value"] is None
    assert temperature["mean"]["records_used"] == 0
    assert temperature["mean"]["data_quality_score"] == 0.0
    assert temperature["mean"]["missing_percentage"] == 100.0


def test_runner_reads_parquet_and_quality_json_then_writes_features(tmp_path) -> None:
    timestamp = datetime(2026, 1, 14, 23, 0, tzinfo=UTC)
    sensor_id = "file-pipeline-source"
    table, quality = _inputs(
        [
            _row(
                sensor_id,
                "ENERGY",
                "energy_alpha",
                "sensor_alpha",
                "power",
                timestamp,
                value=7.5,
            )
        ],
        {sensor_id},
    )
    normalized_path = tmp_path / "normalized_day.parquet"
    quality_path = tmp_path / "data_quality_report.json"
    output_path = tmp_path / "daily_features.json"
    pq.write_table(table, normalized_path)
    quality_path.write_text(json.dumps(quality), encoding="utf-8")

    result = run_daily_features(normalized_path, quality_path, output_path)
    features = json.loads(result.read_text(encoding="utf-8"))

    assert result == output_path
    assert features["entities"][0]["metrics"]["sensors"]["sensor_alpha"]["mean"]["value"] == 7.5


def test_run_daily_features_loads_previous_day_counter_values(tmp_path) -> None:
    electricity_id = "heat-pump-electricity-counter"
    thermal_id = "heat-pump-thermal-counter"
    data_root = tmp_path / "data"
    current_day_dir = data_root / DAY.isoformat()
    previous_day_dir = data_root / (DAY - timedelta(days=1)).isoformat()
    current_day_dir.mkdir(parents=True)
    previous_day_dir.mkdir(parents=True)
    current_rows = [
        _row(electricity_id, "TECHNICAL", "plant_alpha", "electricity", "electrical_energy_consumption_counter", datetime(2026, 1, 15, 16, 0, tzinfo=UTC), value=7.0),
        _row(thermal_id, "TECHNICAL", "plant_alpha", "thermal", "thermal_energy_counter", datetime(2026, 1, 15, 16, 0, tzinfo=UTC), value=108.0),
    ]
    previous_rows = [
        _row(electricity_id, "TECHNICAL", "plant_alpha", "electricity", "electrical_energy_consumption_counter", datetime(2026, 1, 14, 23, 45, tzinfo=UTC), value=5.0),
        _row(thermal_id, "TECHNICAL", "plant_alpha", "thermal", "thermal_energy_counter", datetime(2026, 1, 14, 23, 45, tzinfo=UTC), value=100.0),
    ]
    current_table, quality = _inputs(current_rows, {electricity_id, thermal_id})
    previous_table, _ = _inputs(previous_rows, {electricity_id, thermal_id})
    normalized_path = current_day_dir / "normalized_day.parquet"
    previous_path = previous_day_dir / "normalized_day.parquet"
    quality_path = tmp_path / "reports" / DAY.isoformat() / "data_quality_report.json"
    output_path = tmp_path / "reports" / DAY.isoformat() / "daily_features.json"
    pq.write_table(current_table, normalized_path)
    pq.write_table(previous_table, previous_path)
    quality_path.parent.mkdir(parents=True)
    quality_path.write_text(json.dumps(quality), encoding="utf-8")

    result = run_daily_features(normalized_path, quality_path, output_path)
    features = json.loads(result.read_text(encoding="utf-8"))
    energy = _entity(features, "TECHNICAL", "plant_alpha")["metrics"][
        "heat_pump_energy"
    ]

    assert energy["electricity_consumption"]["value"] == 2.0
    assert energy["thermal_energy"]["value"] == 8.0
    assert energy["cop"]["value"] == 4.0