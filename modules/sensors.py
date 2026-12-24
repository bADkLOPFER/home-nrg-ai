"""Load the Influx sensor catalog and semantic entity metadata from TOML."""

from dataclasses import dataclass
from enum import StrEnum

from modules.entity_registry import get_all_sensor_metadata


class SensorKind(StrEnum):
    NUMERIC = "numeric"
    BOOLEAN = "boolean"
    EVENT = "event"
    STRING = "string"


@dataclass(frozen=True)
class SensorSpec:
    entity_id: str
    kind: SensorKind
    entity_type: str
    entity_name: str
    sensor_name: str
    sensor_type: str
    role: str
    normalize_positive_boolean: bool
    numeric_state_values: dict[int | float, str]
    heating_circuit: int | None
    analysis_domains: tuple[str, ...]
    quality_required: bool


SENSORS = tuple(
    SensorSpec(
        entity_id=sensor.entity_id,
        kind=SensorKind(sensor.sensor_type),
        entity_type=sensor.entity_type,
        entity_name=sensor.entity_name,
        sensor_name=sensor.sensor_name,
        sensor_type=sensor.sensor_type,
        role=sensor.role,
        normalize_positive_boolean=sensor.normalize_positive_boolean,
        numeric_state_values=sensor.numeric_state_values,
        heating_circuit=sensor.heating_circuit,
        analysis_domains=sensor.analysis_domains,
        quality_required=sensor.quality_required,
    )
    for sensor in get_all_sensor_metadata()
)
SENSORS_BY_ID = {sensor.entity_id: sensor for sensor in SENSORS}