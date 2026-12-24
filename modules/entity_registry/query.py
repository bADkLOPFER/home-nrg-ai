"""Build the legacy wide-table Flux query from registry metadata."""

import json

from modules.entity_registry.registry import EntityRegistry, load_registry


def _entity_filter(entity_ids: list[str]) -> str:
    return " or ".join(
        f'r["entity_id"] == {json.dumps(entity_id)}' for entity_id in entity_ids
    ) or "false"


def _column_mapping(registry: EntityRegistry) -> str:
    mapping = "r.entity_id"
    for sensor in reversed(registry.sensors):
        mapping = (
            f'if r.entity_id == {json.dumps(sensor.entity_id)} '
            f'then {json.dumps(sensor.output_column)} else {mapping}'
        )
    return mapping


def build_legacy_flux_query(
    bucket: str, days_back: int = 7, registry: EntityRegistry | None = None
) -> str:
    """Return a query matching the POC's mean/last aggregation behavior."""
    loaded_registry = registry or load_registry()
    numeric_ids = [
        sensor.entity_id
        for sensor in loaded_registry.sensors
        if sensor.query_group == "numeric"
    ]
    boolean_ids = [
        sensor.entity_id
        for sensor in loaded_registry.sensors
        if sensor.query_group == "boolean"
    ]
    string_ids = [
        sensor.entity_id
        for sensor in loaded_registry.sensors
        if sensor.query_group == "string"
    ]
    return f'''import "math"

numeric =
  from(bucket: {json.dumps(bucket)})
    |> range(start: -{days_back}d)
    |> filter(fn: (r) => r["_field"] == "value" and ({_entity_filter(numeric_ids)}))
    |> aggregateWindow(every: 15m, fn: mean, createEmpty: false)
    |> map(fn: (r) => ({{ r with _value: math.round(x: r._value * 100.0) / 100.0 }}))

boolean =
  from(bucket: {json.dumps(bucket)})
    |> range(start: -{days_back}d)
    |> filter(fn: (r) => r["_field"] == "value" and ({_entity_filter(boolean_ids)}))
    |> aggregateWindow(every: 15m, fn: last, createEmpty: false)
    |> map(fn: (r) => ({{ r with _value: if r._value > 0.0 then 1.0 else 0.0 }}))

string =
    from(bucket: {json.dumps(bucket)})
        |> range(start: -{days_back}d)
        |> filter(fn: (r) => r["_field"] == "value" and ({_entity_filter(string_ids)}))
        |> aggregateWindow(every: 15m, fn: last, createEmpty: false)

union(tables: [numeric, boolean, string])
  |> map(fn: (r) => ({{ r with entity_id: {_column_mapping(loaded_registry)} }}))
  |> keep(columns: ["_time", "_value", "entity_id"])
  |> group()
  |> pivot(rowKey: ["_time"], columnKey: ["entity_id"], valueColumn: "_value")
  |> sort(columns: ["_time"])
'''