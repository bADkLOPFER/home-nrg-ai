"""Aggregate seven consecutive daily feature artifacts without source access."""

import argparse
from collections import defaultdict
from datetime import date, timedelta
import json
import logging
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

import pyarrow.parquet as pq

from modules.entity_registry import EntityRegistry, load_registry

logger = logging.getLogger(__name__)
WEEK_DAYS = 7
MINIMUM_DAILY_QUALITY_SCORE = 50.0
METRIC_FIELDS = {
    "value",
    "records_used",
    "data_quality_score",
    "missing_percentage",
    "interpolated_percentage",
}


def calendar_week_bounds(day: date) -> tuple[date, date]:
    """Return the ISO calendar week (Monday through Sunday) containing day."""
    start_date = day - timedelta(days=day.weekday())
    return start_date, start_date + timedelta(days=WEEK_DAYS - 1)


def _metric_nodes(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, Mapping):
        if METRIC_FIELDS <= value.keys():
            return [dict(value)]
        nodes: list[dict[str, Any]] = []
        for child in value.values():
            nodes.extend(_metric_nodes(child))
        return nodes
    if isinstance(value, list):
        nodes = []
        for child in value:
            nodes.extend(_metric_nodes(child))
        return nodes
    return []


def _daily_quality(features: Mapping[str, Any]) -> dict[str, float | None]:
    metrics = _metric_nodes(features.get("entities", []))
    quality_metrics = [
        metric
        for metric in metrics
        if metric.get("data_quality_score") is not None
    ]
    if not quality_metrics:
        return {
            "data_quality_score": None,
            "missing_percentage": None,
            "interpolated_percentage": None,
        }
    return {
        key: round(
            statistics.mean(
                metric[key]
                for metric in quality_metrics
                if metric.get(key) is not None
            ),
            2,
        )
        if any(metric.get(key) is not None for metric in quality_metrics)
        else None
        for key in (
            "data_quality_score",
            "missing_percentage",
            "interpolated_percentage",
        )
    }


def _quality_summary(
    daily_by_date: Mapping[date, Mapping[str, Any]],
    expected_dates: Sequence[date],
    minimum_daily_quality_score: float,
) -> dict[str, Any]:
    missing_dates = [day for day in expected_dates if day not in daily_by_date]
    available_quality = {
        day: _daily_quality(features)
        for day, features in daily_by_date.items()
        if day in expected_dates
    }
    scored_days = {
        day: float(quality["data_quality_score"])
        for day, quality in available_quality.items()
        if quality["data_quality_score"] is not None
    }
    score_sum = sum(float(score) for score in scored_days.values())
    weekly_score = round(score_sum / len(expected_dates), 2)

    def average_quality_field(field: str) -> float | None:
        missing_value = 100.0 if field == "missing_percentage" else 0.0
        values = []
        for day in expected_dates:
            quality = available_quality.get(day)
            if quality is None:
                values.append(missing_value)
            else:
                value = quality[field]
                values.append(
                    missing_value if value is None else float(value)
                )
        return round(sum(values) / len(expected_dates), 2)

    damaged_days = [
        {
            "date": day.isoformat(),
            "data_quality_score": round(float(score), 2),
        }
        for day, score in sorted(scored_days.items())
        if float(score) < minimum_daily_quality_score
    ]
    unscored_days = [
        day.isoformat()
        for day in expected_dates
        if day in daily_by_date and day not in scored_days
    ]
    return {
        "overall_quality_score": weekly_score,
        "missing_days": len(missing_dates),
        "missing_dates": [day.isoformat() for day in missing_dates],
        "damaged_days": damaged_days,
        "unscored_days": unscored_days,
        "missing_percentage": average_quality_field("missing_percentage"),
        "interpolated_percentage": average_quality_field(
            "interpolated_percentage"
        ),
        "days_below_quality_threshold": len(damaged_days),
        "minimum_daily_quality_score": minimum_daily_quality_score,
    }


def _weighted_mean(metrics: Sequence[Mapping[str, Any]]) -> float | None:
    values = [
        (float(metric["value"]), max(0, int(metric.get("records_used", 0))))
        for metric in metrics
        if isinstance(metric.get("value"), (int, float))
    ]
    if not values:
        return None
    total_weight = sum(weight for _, weight in values)
    if total_weight == 0:
        return round(statistics.mean(value for value, _ in values), 4)
    return round(sum(value * weight for value, weight in values) / total_weight, 4)


def _values(metrics: Sequence[Mapping[str, Any]]) -> list[float]:
    return [
        float(metric["value"])
        for metric in metrics
        if isinstance(metric.get("value"), (int, float))
    ]


def _sum_values(metrics: Sequence[Mapping[str, Any]]) -> float | int | None:
    values = _values(metrics)
    if not values:
        return None
    total = sum(values)
    return int(total) if total.is_integer() else round(total, 4)


def _aggregate_room(daily_metrics: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    temperature_metrics = [
        metrics["temperature"]
        for metrics in daily_metrics
        if isinstance(metrics.get("temperature"), Mapping)
    ]
    thermal_metrics = [
        metrics["thermal_phases"]
        for metrics in daily_metrics
        if isinstance(metrics.get("thermal_phases"), Mapping)
    ]

    temperatures = {
        name: [metrics[name] for metrics in temperature_metrics]
        for name in ("minimum", "maximum", "mean")
    }
    weekly_minima = _values(temperatures["minimum"])
    weekly_maxima = _values(temperatures["maximum"])
    total_records = sum(
        int(metric.get("records_used", 0)) for metric in temperatures["mean"]
    )
    weekly_min = min(weekly_minima) if weekly_minima else None
    weekly_max = max(weekly_maxima) if weekly_maxima else None

    def phase_summary(phase_name: str) -> dict[str, Any]:
        phases = [
            item[phase_name]
            for item in thermal_metrics
            if isinstance(item.get(phase_name), Mapping)
        ]
        count_metrics = [item["count"] for item in phases]
        counts = _values(count_metrics)
        phase_count = int(sum(counts)) if counts else 0
        weighted_durations = []
        weighted_rates = []
        for phase, count_metric in zip(phases, count_metrics):
            count = count_metric.get("value")
            if not isinstance(count, (int, float)) or count <= 0:
                continue
            duration = phase["average_duration_minutes"].get("value")
            rate = phase["average_rate_per_hour"].get("value")
            if isinstance(duration, (int, float)):
                weighted_durations.append((float(duration), int(count)))
            if isinstance(rate, (int, float)):
                weighted_rates.append((float(rate), int(count)))

        return {
            "total_count": phase_count,
            "average_duration_minutes": round(
                sum(value * weight for value, weight in weighted_durations)
                / sum(weight for _, weight in weighted_durations),
                4,
            ) if weighted_durations else None,
            "longest_duration_minutes": max(
                (
                    float(phase["longest_duration_minutes"]["value"])
                    for phase in phases
                    if isinstance(
                        phase["longest_duration_minutes"].get("value"),
                        (int, float),
                    )
                ),
                default=None,
            ),
            "average_rate_per_hour": round(
                sum(value * weight for value, weight in weighted_rates)
                / sum(weight for _, weight in weighted_rates),
                4,
            ) if weighted_rates else None,
            "maximum_rate_per_hour": max(
                (
                    float(phase["maximum_rate_per_hour"]["value"])
                    for phase in phases
                    if isinstance(
                        phase["maximum_rate_per_hour"].get("value"),
                        (int, float),
                    )
                ),
                default=None,
            ),
        }

    return {
        "avg_temperature": _weighted_mean(temperatures["mean"]),
        "minimum_temperature": weekly_min,
        "maximum_temperature": weekly_max,
        "weekly_amplitude": (
            round(weekly_max - weekly_min, 4)
            if weekly_min is not None and weekly_max is not None
            else None
        ),
        "records_used": total_records,
        "heating_phases": phase_summary("heating"),
        "cooling_phases": phase_summary("cooling"),
    }


def _aggregate_energy(
    daily_metrics: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    sensor_names = sorted(
        {
            sensor_name
            for metrics in daily_metrics
            for sensor_name in metrics.get("sensors", {})
        }
    )
    sensors: dict[str, Any] = {}
    for sensor_name in sensor_names:
        metric_sets = [
            metrics["sensors"][sensor_name]
            for metrics in daily_metrics
            if sensor_name in metrics.get("sensors", {})
        ]
        minima = [item["minimum"] for item in metric_sets]
        maxima = [item["maximum"] for item in metric_sets]
        means = [item["mean"] for item in metric_sets]
        totals = [item["total"] for item in metric_sets]
        sensors[sensor_name] = {
            "minimum": min(_values(minima), default=None),
            "maximum": max(_values(maxima), default=None),
            "mean": _weighted_mean(means),
            "total": _sum_values(totals),
            "records_used": sum(
                int(item.get("records_used", 0)) for item in means
            ),
        }
    return {"sensors": sensors}


def _aggregate_technical(
    daily_metrics: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    component_names = sorted(
        {
            name
            for metrics in daily_metrics
            for name in metrics.get("components", {})
        }
    )
    components = {}
    for name in component_names:
        component_days = [
            metrics["components"][name]
            for metrics in daily_metrics
            if name in metrics.get("components", {})
        ]
        components[name] = {
            "starts": _sum_values([day["starts"] for day in component_days]),
            "stops": _sum_values([day["stops"] for day in component_days]),
            "cycles": _sum_values([day["cycles"] for day in component_days]),
            "runtime_minutes": _sum_values(
                [day["runtime_minutes"] for day in component_days]
            ),
            "shortest_runtime_minutes": min(
                _values([day["shortest_runtime_minutes"] for day in component_days]),
                default=None,
            ),
            "longest_runtime_minutes": max(
                _values([day["longest_runtime_minutes"] for day in component_days]),
                default=None,
            ),
        }

    flows = [metrics["flow"] for metrics in daily_metrics if "flow" in metrics]
    flow_summary = None
    if flows:
        flow_summary = {
            "average_flow": _weighted_mean([day["average_flow"] for day in flows]),
            "average_return": _weighted_mean([day["average_return"] for day in flows]),
            "average_delta_t": _weighted_mean([day["average_delta_t"] for day in flows]),
            "minimum_delta_t": min(
                _values([day["minimum_delta_t"] for day in flows]), default=None
            ),
            "maximum_delta_t": max(
                _values([day["maximum_delta_t"] for day in flows]), default=None
            ),
        }

    event_names = sorted(
        {
            name
            for metrics in daily_metrics
            for name in metrics.get("events", {})
        }
    )
    events = {}
    for name in event_names:
        event_days = [
            metrics["events"][name]
            for metrics in daily_metrics
            if name in metrics.get("events", {})
        ]
        events[name] = {
            "event_count": _sum_values([day["event_count"] for day in event_days]),
            "average_duration_minutes": _weighted_mean(
                [day["average_duration_minutes"] for day in event_days]
            ),
            "longest_duration_minutes": max(
                _values([day["longest_duration_minutes"] for day in event_days]),
                default=None,
            ),
        }
    energy_days = [
        metrics["heat_pump_energy"]
        for metrics in daily_metrics
        if "heat_pump_energy" in metrics
    ]
    result = {"components": components, "flow": flow_summary, "events": events}
    if energy_days:
        electricity = _sum_values(
            [day["electricity_consumption"] for day in energy_days]
        )
        thermal_energy = _sum_values([day["thermal_energy"] for day in energy_days])
        result["heat_pump_energy"] = {
            "electricity_consumption": electricity,
            "thermal_energy": thermal_energy,
            "cop": (
                round(thermal_energy / electricity, 4)
                if thermal_energy is not None
                and electricity is not None
                and electricity > 0
                else None
            ),
        }
    return result


def _aggregate_generic(
    daily_metrics: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate future entity metric trees without assuming sensor names."""
    metric_names = sorted(
        {
            name
            for metrics in daily_metrics
            for name in metrics
            if isinstance(metrics[name], Mapping)
        }
    )
    result: dict[str, Any] = {}
    for name in metric_names:
        days = [metrics[name] for metrics in daily_metrics if name in metrics]
        if days and all(METRIC_FIELDS <= day.keys() for day in days):
            values = _values(days)
            if name in {"minimum", "min", "minimum_temperature"}:
                result[name] = min(values, default=None)
            elif name in {"maximum", "max", "maximum_temperature"}:
                result[name] = max(values, default=None)
            elif name in {"total", "count", "starts", "stops", "cycles", "event_count", "runtime_minutes"}:
                result[name] = _sum_values(days)
            else:
                result[name] = _weighted_mean(days)
        else:
            result[name] = _aggregate_generic(days)
    return result


def _entity_quality(
    daily_entities: Sequence[Mapping[str, Any]],
) -> dict[str, float | None]:
    metrics = [
        metric
        for entity in daily_entities
        for metric in _metric_nodes(entity.get("metrics", {}))
    ]
    if not metrics:
        return {
            "data_quality_score": None,
            "missing_percentage": None,
            "interpolated_percentage": None,
        }
    return {
        field: round(
            statistics.mean(
                float(metric[field])
                for metric in metrics
                if metric.get(field) is not None
            ),
            2,
        )
        if any(metric.get(field) is not None for metric in metrics)
        else None
        for field in (
            "data_quality_score",
            "missing_percentage",
            "interpolated_percentage",
        )
    }


def _validate_daily_entities(
    daily_features: Mapping[str, Any],
    registry_entities: Mapping[tuple[str, str], Any],
) -> None:
    for entity in daily_features.get("entities", []):
        key = (entity.get("entity_type"), entity.get("entity_name"))
        registered_entity = registry_entities.get(key)
        if registered_entity is None:
            raise ValueError(
                f"Daily features contain unregistered entity {key[0]!r}/{key[1]!r}"
            )
        artifact_circuit = entity.get("heating_circuit")
        if (
            artifact_circuit is not None
            and artifact_circuit != registered_entity.heating_circuit
        ):
            raise ValueError(
                f"Heating circuit mismatch for {key[0]!r}/{key[1]!r}: "
                f"artifact={artifact_circuit}, registry={registered_entity.heating_circuit}"
            )
        registered_sensor_names = {
            sensor.sensor_name for sensor in registered_entity.sensors
        }
        metrics = entity.get("metrics", {})
        for collection_name in ("sensors", "components", "events"):
            collection = metrics.get(collection_name, {})
            unknown_sensor_names = set(collection) - registered_sensor_names
            if unknown_sensor_names:
                raise ValueError(
                    f"Daily features contain unregistered {collection_name} for "
                    f"{key[0]!r}/{key[1]!r}: "
                    + ", ".join(sorted(unknown_sensor_names))
                )


def aggregate_weekly_features(
    daily_features: Sequence[Mapping[str, Any]],
    end_date: date,
    registry: EntityRegistry | None = None,
    minimum_daily_quality_score: float = MINIMUM_DAILY_QUALITY_SCORE,
) -> dict[str, Any]:
    """Aggregate available daily features for the calendar week containing end_date."""
    if minimum_daily_quality_score < 0 or minimum_daily_quality_score > 100:
        raise ValueError("minimum_daily_quality_score must be between 0 and 100")
    loaded_registry = registry or load_registry()
    registry_entities = {
        (entity.entity_type, entity.entity_name): entity
        for entity in loaded_registry.entities
    }
    start_date, week_end = calendar_week_bounds(end_date)
    expected_dates = [start_date + timedelta(days=offset) for offset in range(WEEK_DAYS)]
    expected_set = set(expected_dates)
    daily_by_date: dict[date, Mapping[str, Any]] = {}

    for features in daily_features:
        try:
            feature_date = date.fromisoformat(str(features["date"]))
        except (KeyError, ValueError) as error:
            raise ValueError("Each daily feature artifact must contain ISO date") from error
        if feature_date not in expected_set:
            continue
        if feature_date in daily_by_date:
            raise ValueError(f"Duplicate daily feature artifact for {feature_date}")
        _validate_daily_entities(features, registry_entities)
        daily_by_date[feature_date] = features

    entity_days: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for day in expected_dates:
        features = daily_by_date.get(day)
        if features is None:
            continue
        for entity in features.get("entities", []):
            key = (entity["entity_type"], entity["entity_name"])
            entity_days[key].append(entity)

    entities = []
    technical_runtime = 0.0
    technical_cycles = 0.0
    energy_totals: dict[str, dict[str, float]] = defaultdict(dict)
    for key, entity_artifacts in sorted(entity_days.items()):
        registered_entity = registry_entities[key]
        daily_metrics = [entity.get("metrics", {}) for entity in entity_artifacts]
        if key[0] == "ROOM":
            weekly_metrics = _aggregate_room(daily_metrics)
        elif key[0] == "ENERGY":
            weekly_metrics = _aggregate_energy(daily_metrics)
            for sensor_name, sensor_metrics in weekly_metrics["sensors"].items():
                if sensor_metrics["total"] is not None:
                    energy_totals[key[1]][sensor_name] = sensor_metrics["total"]
        elif key[0] == "TECHNICAL":
            weekly_metrics = _aggregate_technical(daily_metrics)
            for component in weekly_metrics["components"].values():
                technical_runtime += component["runtime_minutes"] or 0
                technical_cycles += component["cycles"] or 0
        else:
            weekly_metrics = _aggregate_generic(daily_metrics)

        entity_quality = _entity_quality(entity_artifacts)
        entities.append(
            {
                "entity_type": registered_entity.entity_type,
                "entity_name": registered_entity.entity_name,
                "heating_circuit": registered_entity.heating_circuit,
                "analysis_domains": list(registered_entity.analysis_domains),
                "sensor_analysis_domains": {
                    sensor.sensor_name: list(sensor.analysis_domains)
                    for sensor in registered_entity.sensors
                },
                "sensor_roles": {
                    sensor.sensor_name: sensor.role
                    for sensor in registered_entity.sensors
                },
                "weekly_metrics": weekly_metrics,
                "weekly_quality": entity_quality,
            }
        )

    weekly_quality = _quality_summary(
        daily_by_date, expected_dates, minimum_daily_quality_score
    )
    system_patterns_by_day = [
        {
            "date": day.isoformat(),
            "patterns": daily_by_date[day]["system_patterns"],
        }
        for day in expected_dates
        if isinstance(daily_by_date.get(day, {}).get("system_patterns"), Mapping)
    ]
    return {
        "period": {
            "start_date": start_date.isoformat(),
            "end_date": week_end.isoformat(),
            "days_included": WEEK_DAYS,
            "days_available": len(daily_by_date),
        },
        "weekly_quality": weekly_quality,
        "entities": entities,
        "system_patterns_by_day": system_patterns_by_day,
        "system_summary": {
            "technical_total_runtime_minutes": round(technical_runtime, 4),
            "technical_total_cycles": int(technical_cycles),
            "energy_totals_by_entity": dict(energy_totals),
            "energy_total_units": "same as daily feature totals; no unit conversion applied",
        },
    }


def load_daily_features(
    features_root: str | Path,
    start_date: date,
    end_date: date,
    normalized_root: str | Path = "data",
    quality_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load daily JSON or derive it from normalized Parquet plus quality JSON."""
    root = Path(features_root)
    normalized_base = Path(normalized_root)
    quality_base = Path(quality_root) if quality_root is not None else root
    results = []
    for offset in range((end_date - start_date).days + 1):
        day = start_date + timedelta(days=offset)
        feature_path = root / day.isoformat() / "daily_features.json"
        if feature_path.exists():
            with feature_path.open(encoding="utf-8") as feature_file:
                results.append(json.load(feature_file))
            continue

        normalized_path = (
            normalized_base / day.isoformat() / "normalized_day.parquet"
        )
        quality_path = quality_base / day.isoformat() / "data_quality_report.json"
        if not normalized_path.exists() and not quality_path.exists():
            continue
        if not normalized_path.exists() or not quality_path.exists():
            raise FileNotFoundError(
                f"Parquet fallback for {day} requires both {normalized_path} "
                f"and {quality_path}"
            )

        from modules.mathematics import compute_daily_features

        normalized_table = pq.read_table(normalized_path)
        with quality_path.open(encoding="utf-8") as quality_file:
            quality_report = json.load(quality_file)
        previous_path = (
            normalized_base
            / (day - timedelta(days=1)).isoformat()
            / "normalized_day.parquet"
        )
        previous_table = pq.read_table(previous_path) if previous_path.exists() else None
        results.append(
            compute_daily_features(normalized_table, quality_report, previous_table)
        )
    return results


def write_weekly_features(features: Mapping[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output:
        json.dump(features, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    temporary_path.replace(path)
    return path


def run_weekly_aggregation(
    features_root: str | Path,
    end_date: date,
    output_path: str | Path | None = None,
    registry: EntityRegistry | None = None,
    minimum_daily_quality_score: float = MINIMUM_DAILY_QUALITY_SCORE,
    normalized_root: str | Path = "data",
    quality_root: str | Path | None = None,
) -> Path:
    start_date, week_end = calendar_week_bounds(end_date)
    daily_features = load_daily_features(
        features_root,
        start_date,
        week_end,
        normalized_root=normalized_root,
        quality_root=quality_root,
    )
    weekly_features = aggregate_weekly_features(
        daily_features,
        end_date,
        registry=registry,
        minimum_daily_quality_score=minimum_daily_quality_score,
    )
    destination = (
        Path(output_path)
        if output_path is not None
        else Path(features_root) / week_end.isoformat() / "weekly_features.json"
    )
    return write_weekly_features(weekly_features, destination)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end-date", required=True, type=date.fromisoformat)
    parser.add_argument("--features-root", default="reports")
    parser.add_argument("--normalized-root", default="data")
    parser.add_argument("--quality-root")
    parser.add_argument("--output")
    parser.add_argument(
        "--minimum-daily-quality-score",
        type=float,
        default=MINIMUM_DAILY_QUALITY_SCORE,
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        path = run_weekly_aggregation(
            args.features_root,
            args.end_date,
            args.output,
            minimum_daily_quality_score=args.minimum_daily_quality_score,
            normalized_root=args.normalized_root,
            quality_root=args.quality_root,
        )
    except Exception as error:
        logger.error(
            "Weekly aggregation failed (%s): %s", type(error).__name__, error
        )
        return 1
    logger.info("Wrote %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())