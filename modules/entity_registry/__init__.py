"""Configuration-driven registry for sensors and logical entities."""

from modules.entity_registry.registry import (
    EntityRegistry,
    RegistryEntity,
    RegistrySensor,
    get_all_entities,
    get_all_sensor_metadata,
    get_entities_by_type,
    get_room_entities,
    get_sensor_metadata,
    load_registry,
)

__all__ = [
    "EntityRegistry",
    "RegistryEntity",
    "RegistrySensor",
    "get_all_entities",
    "get_all_sensor_metadata",
    "get_entities_by_type",
    "get_room_entities",
    "get_sensor_metadata",
    "load_registry",
]