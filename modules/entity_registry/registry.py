"""Public API for loading and querying configured entities and sensors."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from config.paths import config_path
from modules.entity_registry.registry_validation import (
    CATEGORY_ENTITY_TYPES,
    validate_registry,
)

DEFAULT_REGISTRY_PATH = config_path("registry.yaml")


@dataclass(frozen=True)
class RegistrySensor:
    entity_type: str
    entity_name: str
    sensor_name: str
    entity_id: str
    sensor_type: str
    role: str
    query_group: str
    aggregation: str
    normalize_positive_boolean: bool
    numeric_state_values: dict[int | float, str]
    output_column: str
    report_label: str
    heating_circuit: int | None
    analysis_domains: tuple[str, ...]
    quality_required: bool


@dataclass(frozen=True)
class RegistryEntity:
    entity_type: str
    entity_name: str
    sensors: tuple[RegistrySensor, ...]
    heating_circuit: int | None = None
    analysis_domains: tuple[str, ...] = ()


@dataclass(frozen=True)
class EntityRegistry:
    entities: tuple[RegistryEntity, ...]

    @property
    def sensors(self) -> tuple[RegistrySensor, ...]:
        return tuple(sensor for entity in self.entities for sensor in entity.sensors)


def load_registry(path: str | Path | None = None) -> EntityRegistry:
    """Load and validate the YAML registry at ``path`` or the project default."""
    registry_path = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
    with registry_path.open("r", encoding="utf-8") as registry_file:
        raw_registry: Any = yaml.safe_load(registry_file)
    validated = validate_registry(raw_registry)

    entities = []
    for category, entity_type in CATEGORY_ENTITY_TYPES.items():
        category_entries = validated.get(category, {})
        for entity_name, entity_config in category_entries.items():
            heating_circuit = (
                entity_config.get("heating_circuit") if category == "rooms" else None
            )
            sensors = {
                name: metadata
                for name, metadata in entity_config.items()
                if name != "heating_circuit"
            }
            sensor_entries = tuple(
                RegistrySensor(
                    entity_type=entity_type,
                    entity_name=entity_name,
                    sensor_name=sensor_name,
                    entity_id=metadata["entity_id"],
                    sensor_type=metadata["sensor_type"],
                    role=metadata.get("role", sensor_name),
                    query_group=metadata.get(
                        "query_group",
                        {
                            "numeric": "numeric",
                            "boolean": "boolean",
                            "event": "boolean",
                            "string": "string",
                        }[metadata["sensor_type"]],
                    ),
                    aggregation=metadata.get(
                        "aggregation",
                        "mean" if metadata["sensor_type"] == "numeric" else "last",
                    ),
                    normalize_positive_boolean=metadata.get(
                        "normalize_positive_boolean", False
                    ),
                    numeric_state_values=dict(metadata.get("numeric_state_values", {})),
                    output_column=metadata.get("output_column", sensor_name),
                    report_label=metadata.get("report_label", sensor_name),
                    heating_circuit=heating_circuit,
                    analysis_domains=tuple(metadata.get("analysis_domains", [])),
                    quality_required=metadata.get("quality_required", True),
                )
                for sensor_name, metadata in sensors.items()
            )
            entities.append(
                RegistryEntity(
                    entity_type,
                    entity_name,
                    sensor_entries,
                    heating_circuit,
                    tuple(
                        sorted(
                            {
                                domain
                                for sensor in sensor_entries
                                for domain in sensor.analysis_domains
                            }
                        )
                    ),
                )
            )
    return EntityRegistry(tuple(entities))


def get_all_entities(registry: EntityRegistry | None = None) -> list[RegistryEntity]:
    return list((registry or load_registry()).entities)


def get_entities_by_type(
    entity_type: str, registry: EntityRegistry | None = None
) -> list[RegistryEntity]:
    normalized_type = entity_type.upper()
    return [
        entity
        for entity in get_all_entities(registry)
        if entity.entity_type == normalized_type
    ]


def get_room_entities(registry: EntityRegistry | None = None) -> list[RegistryEntity]:
    return get_entities_by_type("ROOM", registry)


def get_sensor_metadata(
    entity_id: str, registry: EntityRegistry | None = None
) -> RegistrySensor:
    for sensor in (registry or load_registry()).sensors:
        if sensor.entity_id == entity_id:
            return sensor
    raise KeyError(f"No sensor registered for entity_id {entity_id!r}")


def get_all_sensor_metadata(
    registry: EntityRegistry | None = None,
) -> list[RegistrySensor]:
    return list((registry or load_registry()).sensors)