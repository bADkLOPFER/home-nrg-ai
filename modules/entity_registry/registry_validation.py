"""Structural and semantic validation for the YAML entity registry."""

from collections.abc import Mapping
import math
from typing import Any

CATEGORY_ENTITY_TYPES = {
    "rooms": "ROOM",
    "environment": "ENVIRONMENT",
    "technical": "TECHNICAL",
    "energy": "ENERGY",
}
VALID_SENSOR_TYPES = {"numeric", "boolean", "event", "string"}
VALID_QUERY_GROUPS = {"numeric", "boolean", "string"}
VALID_AGGREGATIONS = {"mean", "last"}
VALID_ANALYSIS_DOMAINS = {"warm_water", "room_climate", "energy"}
REQUIRED_SENSOR_FIELDS = {"entity_id", "sensor_type"}
SUPPORTED_HEATING_CIRCUITS = {1}


def validate_registry(registry: Any) -> dict[str, Any]:
    """Validate registry categories, entries, required fields, types, and IDs."""
    if not isinstance(registry, Mapping):
        raise ValueError("Registry root must be a mapping")

    unknown_categories = set(registry) - set(CATEGORY_ENTITY_TYPES)
    if unknown_categories:
        raise ValueError(
            "Unknown registry categories: " + ", ".join(sorted(unknown_categories))
        )

    seen_ids: set[str] = set()
    for category, entities in registry.items():
        if not isinstance(entities, Mapping):
            raise ValueError(f"Category {category!r} must contain a mapping of entities")
        for entity_name, entity_config in entities.items():
            if not isinstance(entity_name, str) or not entity_name.strip():
                raise ValueError(f"Category {category!r} has an empty entity name")
            if not isinstance(entity_config, Mapping):
                raise ValueError(
                    f"Entity {entity_name!r} in {category!r} must be a mapping"
                )
            if category == "rooms":
                heating_circuit = entity_config.get("heating_circuit")
                if heating_circuit is not None:
                    if isinstance(heating_circuit, bool) or not isinstance(
                        heating_circuit, int
                    ):
                        raise ValueError(
                            f"Room {entity_name!r} heating_circuit must be an integer"
                        )
                    if heating_circuit not in SUPPORTED_HEATING_CIRCUITS:
                        raise ValueError(
                            "Only heating_circuit 1 is currently supported; "
                            f"room {entity_name!r} specifies {heating_circuit}"
                        )
                sensors = {
                    name: value
                    for name, value in entity_config.items()
                    if name != "heating_circuit"
                }
            else:
                if "heating_circuit" in entity_config:
                    raise ValueError(
                        f"heating_circuit is only valid for room entities: {entity_name!r}"
                    )
                sensors = entity_config
            if not sensors:
                raise ValueError(
                    f"Entity {entity_name!r} in {category!r} must contain sensors"
                )
            for sensor_name, metadata in sensors.items():
                if not isinstance(sensor_name, str) or not sensor_name.strip():
                    raise ValueError(f"Entity {entity_name!r} has an empty sensor name")
                if not isinstance(metadata, Mapping):
                    raise ValueError(
                        f"Sensor {category}.{entity_name}.{sensor_name} must be a mapping"
                    )
                missing_fields = REQUIRED_SENSOR_FIELDS - set(metadata)
                if missing_fields:
                    raise ValueError(
                        f"Sensor {category}.{entity_name}.{sensor_name} is missing: "
                        + ", ".join(sorted(missing_fields))
                    )
                entity_id = metadata["entity_id"]
                if not isinstance(entity_id, str) or not entity_id.strip():
                    raise ValueError(
                        f"Sensor {category}.{entity_name}.{sensor_name} has an empty entity_id"
                    )
                if entity_id in seen_ids:
                    raise ValueError(f"Duplicate entity_id: {entity_id}")
                seen_ids.add(entity_id)

                sensor_type = metadata["sensor_type"]
                if sensor_type not in VALID_SENSOR_TYPES:
                    raise ValueError(
                        f"Unknown sensor_type {sensor_type!r} for entity_id {entity_id!r}"
                    )
                if "query_group" in metadata and metadata["query_group"] not in VALID_QUERY_GROUPS:
                    raise ValueError(
                        f"Unknown query_group {metadata['query_group']!r} for entity_id {entity_id!r}"
                    )
                if "aggregation" in metadata and metadata["aggregation"] not in VALID_AGGREGATIONS:
                    raise ValueError(
                        f"Unknown aggregation {metadata['aggregation']!r} for entity_id {entity_id!r}"
                    )
                analysis_domains = metadata.get("analysis_domains", [])
                if not isinstance(analysis_domains, list) or any(
                    domain not in VALID_ANALYSIS_DOMAINS
                    for domain in analysis_domains
                ):
                    raise ValueError(
                        f"Unknown analysis_domains for entity_id {entity_id!r}; "
                        f"supported values: {', '.join(sorted(VALID_ANALYSIS_DOMAINS))}"
                    )
                if "quality_required" in metadata and not isinstance(
                    metadata["quality_required"], bool
                ):
                    raise ValueError(
                        f"quality_required must be a boolean for entity_id {entity_id!r}"
                    )
                numeric_state_values = metadata.get("numeric_state_values", {})
                if sensor_type != "string" and numeric_state_values:
                    raise ValueError(
                        f"numeric_state_values is only valid for string sensors: {entity_id!r}"
                    )
                if not isinstance(numeric_state_values, Mapping) or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not isinstance(state, str)
                    or not state.strip()
                    for value, state in numeric_state_values.items()
                ):
                    raise ValueError(
                        f"numeric_state_values must map finite numbers to non-empty strings for {entity_id!r}"
                    )
                if sensor_type == "numeric" and metadata.get("query_group", "numeric") != "numeric":
                    raise ValueError(f"Numeric sensor {entity_id!r} must use numeric query_group")
                if sensor_type in {"boolean", "event"} and metadata.get("query_group", "boolean") != "boolean":
                    raise ValueError(
                        f"{sensor_type.title()} sensor {entity_id!r} must use boolean query_group"
                    )
                if sensor_type == "string" and metadata.get("query_group", "string") != "string":
                    raise ValueError(f"String sensor {entity_id!r} must use string query_group")
                if sensor_type == "string" and metadata.get("aggregation", "last") != "last":
                    raise ValueError(f"String sensor {entity_id!r} must use last aggregation")

    return dict(registry)