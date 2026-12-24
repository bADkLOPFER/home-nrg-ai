import os
import subprocess
import sys

import yaml
import pytest

from modules.entity_registry import (
    get_all_entities,
    get_entities_by_type,
    get_room_entities,
    get_sensor_metadata,
    load_registry,
)
from modules.entity_registry.query import build_legacy_flux_query
from modules.entity_registry.registry_validation import validate_registry


def _minimal_registry() -> dict[str, object]:
    return {
        "rooms": {
            "bathroom": {
                "temperature": {
                    "entity_id": "sensor.room.temperature",
                    "sensor_type": "numeric",
                }
            }
        },
        "energy": {
            "pv": {
                "power": {
                    "entity_id": "sensor.energy.power",
                    "sensor_type": "numeric",
                }
            }
        },
    }


def test_selected_configuration_directory_is_used_by_all_loaders(tmp_path) -> None:
    (tmp_path / "registry.yaml").write_text(
        yaml.safe_dump(_minimal_registry()), encoding="utf-8"
    )
    (tmp_path / "mathematics.toml").write_text(
        "[heating_curve]\nmaximum_return_temperature_c = 42.0\n", encoding="utf-8"
    )
    (tmp_path / "system_description.md").write_text(
        "Distinct operator context.", encoding="utf-8"
    )
    code = """
from modules.entity_registry import load_registry
from modules.data_model import load_mathematics_config
from modules.interpretation import load_system_description
assert load_registry().sensors[0].entity_id == "sensor.room.temperature"
assert load_mathematics_config()["heating_curve"]["maximum_return_temperature_c"] == 42.0
assert load_system_description() == "Distinct operator context."
"""
    environment = {**os.environ, "HOME_ENERGY_CONFIG_DIR": str(tmp_path)}
    subprocess.run(
        [sys.executable, "-c", code],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )


def test_missing_selected_configuration_does_not_use_example(tmp_path) -> None:
    environment = {**os.environ, "HOME_ENERGY_CONFIG_DIR": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", "from modules.entity_registry import load_registry; load_registry()"],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "FileNotFoundError" in result.stderr


def test_registry_api_returns_generic_entities_and_sensor_metadata(tmp_path) -> None:
    path = tmp_path / "registry.yaml"
    path.write_text(yaml.safe_dump(_minimal_registry()), encoding="utf-8")
    registry = load_registry(path)

    assert len(get_all_entities(registry)) == 2
    assert [entity.entity_name for entity in get_room_entities(registry)] == [
        "bathroom"
    ]
    assert [entity.entity_type for entity in get_entities_by_type("energy", registry)] == [
        "ENERGY"
    ]
    metadata = get_sensor_metadata("sensor.room.temperature", registry)
    assert metadata.sensor_name == "temperature"
    assert metadata.sensor_type == "numeric"
    assert metadata.role == "temperature"
    assert metadata.entity_type == "ROOM"
    assert metadata.heating_circuit is None


def test_default_registry_covers_poc_sensors_and_preserves_legacy_aggregation() -> None:
    registry = load_registry()
    query = build_legacy_flux_query("home_assistant", 7, registry)

    assert len(registry.sensors) == 22
    office_temperature = get_sensor_metadata("example_rooms_raum_b_temperature", registry)
    assert (
        office_temperature.entity_name,
        office_temperature.role,
        office_temperature.quality_required,
    ) == (
        "Raum_B",
        "temperature",
        True,
    )
    with pytest.raises(KeyError, match="No sensor registered"):
        get_sensor_metadata(
            "example_technical_heatpump_room_temperature", registry
        )
    circuit_request = get_sensor_metadata(
        "example_technical_heatpump_heat_request", registry
    )
    pump_request = get_sensor_metadata(
        "example_technical_heatpump_pump_request", registry
    )
    assert (circuit_request.sensor_type, circuit_request.query_group) == (
        "string",
        "string",
    )
    assert circuit_request.role == "operating_state"
    assert circuit_request.numeric_state_values == {
        0: "off",
        1: "on",
        2: "flow_off",
        3: "temporary_off",
        4: "room_off",
        5: "outdoor_off",
        6: "inflow_off",
    }
    assert (pump_request.sensor_type, pump_request.role) == (
        "boolean",
        "pump_operating_state",
    )
    assert get_sensor_metadata(
        "example_technical_heatpump_selected_target_temperature", registry
    ).role == "selected_target_temperature"
    assert get_sensor_metadata(
        "example_technical_heatpump_compressor_speed", registry
    ).role == "compressor_speed"
    assert get_sensor_metadata(
        "example_technical_heatpump_brine_input_temperature", registry
    ).role == "brine_input_temperature"
    assert get_sensor_metadata(
        "example_technical_heatpump_brine_output_temperature", registry
    ).role == "brine_output_temperature"
    for entity_id, role in (
        (
            "example_technical_heatpump_electricity_consumption_counter",
            "electrical_energy_consumption_counter",
        ),
        (
            "example_technical_heatpump_thermal_energy_counter",
            "thermal_energy_counter",
        ),
    ):
        counter = get_sensor_metadata(entity_id, registry)
        assert counter.role == role
        assert counter.aggregation == "last"
    assert get_sensor_metadata(
        "example_technical_domestic_hot_water_storage_temperature", registry
    ).analysis_domains == ("warm_water",)
    assert "aggregateWindow(every: 15m, fn: mean" in query
    assert "aggregateWindow(every: 15m, fn: last" in query
    assert 'filter(fn: (r) => r["_field"] == "value" and (r["entity_id"] == "example_technical_heatpump_heat_request"))' in query
    assert 'string =\n    from(bucket: "home_assistant")' in query
    assert "union(tables: [numeric, boolean, string])" in query
    assert "example_rooms_raum_b_temperature" in query
    assert "example_technical_heatpump_room_temperature" not in query
    assert 'then "aussentemperatur"' in query
    assert 'then "waermepumpe_vorlauf"' in query
    assert "pivot(rowKey:" in query


def test_room_heating_circuit_is_available_on_entity_and_sensor_metadata() -> None:
    registry = load_registry()
    room = get_room_entities(registry)[0]

    assert room.heating_circuit == 1
    assert room.sensors[0].heating_circuit == 1
    assert room.analysis_domains == ("room_climate",)


def test_registry_rejects_unsupported_heating_circuit() -> None:
    registry = _minimal_registry()
    registry["rooms"]["bathroom"]["heating_circuit"] = 2

    with pytest.raises(ValueError, match="Only heating_circuit 1"):
        validate_registry(registry)


def test_registry_rejects_duplicate_entity_ids() -> None:
    registry = _minimal_registry()
    registry["energy"]["pv"]["power"]["entity_id"] = "sensor.room.temperature"

    with pytest.raises(ValueError, match="Duplicate entity_id"):
        validate_registry(registry)


def test_registry_rejects_missing_required_fields() -> None:
    registry = {"rooms": {"bathroom": {"temperature": {"sensor_type": "numeric"}}}}

    with pytest.raises(ValueError, match="entity_id"):
        validate_registry(registry)


def test_registry_rejects_unknown_sensor_types_and_categories() -> None:
    bad_sensor_type = {
        "rooms": {
            "bathroom": {
                "temperature": {
                    "entity_id": "sensor.room.temperature",
                    "sensor_type": "decimal",
                }
            }
        }
    }
    with pytest.raises(ValueError, match="Unknown sensor_type"):
        validate_registry(bad_sensor_type)

    with pytest.raises(ValueError, match="Unknown registry categories"):
        validate_registry({"weather": {}})


def test_registry_rejects_invalid_query_configuration() -> None:
    registry = _minimal_registry()
    registry["rooms"]["bathroom"]["temperature"]["query_group"] = "events"

    with pytest.raises(ValueError, match="Unknown query_group"):
        validate_registry(registry)


def test_registry_accepts_string_state_with_last_aggregation() -> None:
    registry = _minimal_registry()
    registry["technical"] = {
        "heat_circuit": {
            "heat_request": {
                "entity_id": "sensor.heat_circuit.request",
                "sensor_type": "string",
                "query_group": "string",
                "aggregation": "last",
            }
        }
    }

    validate_registry(registry)

    registry["technical"]["heat_circuit"]["heat_request"]["query_group"] = "boolean"
    with pytest.raises(ValueError, match="must use string query_group"):
        validate_registry(registry)