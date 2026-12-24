# Registry Migration Guide

## Configure sensors

The versioned `config/registry.yaml` is a fictional example. For a real
installation, copy the three example configuration files to the ignored
`config/local/` directory, set `HOME_ENERGY_CONFIG_DIR=config/local` in `.env`,
and edit the private `registry.yaml`. Each category contains logical entities,
and each entity contains one or more logical sensor names:

```yaml
rooms:
  bathroom:
    heating_circuit: 1
    temperature:
      entity_id: sensor.bathroom_temperature
      sensor_type: numeric
      role: temperature
      query_group: numeric
      aggregation: mean
      output_column: bathroom_temperature
      report_label: Bathroom temperature
```

Supported categories are `rooms`, `environment`, `technical`, and `energy`. `entity_id` values must be unique. `sensor_type` is one of `numeric`, `boolean`, or `event`. Optional query fields default from the sensor type; set `role`, `output_column`, and `report_label` when downstream consumers need a stable semantic role or legacy-compatible column name.

Room entities may have a room-level `heating_circuit` assignment. Only circuit `1` is currently supported; any other value is rejected during registry validation. The assignment is copied into every normalized row for that room and included in the daily feature entity metadata.

The registry API is exported from `modules.entity_registry`:

```python
from modules.entity_registry import (
    get_all_entities,
    get_entities_by_type,
    get_room_entities,
    get_sensor_metadata,
    load_registry,
)

registry = load_registry()
rooms = get_room_entities(registry)
sensor = get_sensor_metadata("sensor.bathroom_temperature", registry)
```

Invalid categories, duplicate IDs, missing required fields, unknown sensor types, and invalid query choices fail registry loading with a `ValueError`.