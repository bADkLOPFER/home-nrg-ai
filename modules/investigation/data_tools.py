"""Read a single day's quality-gated artifacts through the entity registry."""

from collections import defaultdict
from dataclasses import asdict
from datetime import date
import json
import math
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from config.settings import settings
from modules.entity_registry import EntityRegistry, load_registry
from modules.interpretation import DailyFeatures
from modules.investigation.models import (
    DailyEvidence,
    EvidencePoint,
    EvidenceSeries,
)
from modules.visualization.quality_gate import evaluate_quality_report


class DailyEvidenceUnavailable(RuntimeError):
    """The selected day has no complete, quality-approved evidence archive."""


_VALUE_COLUMNS = {
    "int": "value_int",
    "float": "value_float",
    "bool": "value_bool",
    "string": "value_string",
}


def _finite_or_none(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _event_value(event: dict[str, Any]) -> Any:
    value_type = event.get("value_type")
    column = _VALUE_COLUMNS.get(value_type) if isinstance(value_type, str) else None
    value = event.get(column) if column else None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    timestamp = event.get("_time")
    return {
        "time": timestamp.isoformat() if timestamp is not None else None,
        "value": value,
        "value_type": value_type,
    }


def _row_value(row: dict[str, Any], sensor_type: str) -> Any:
    if row.get("status") == "missing":
        return None
    if sensor_type == "event":
        return [
            _event_value(event)
            for event in (row.get("event_values") or [])
            if isinstance(event, dict)
        ]
    value_type = row.get("value_type")
    column = _VALUE_COLUMNS.get(value_type) if isinstance(value_type, str) else None
    return _finite_or_none(row.get(column)) if column else None


def build_daily_evidence(
    target_date: date,
    data_root: str | Path,
    reports_root: str | Path,
    *,
    registry: EntityRegistry | None = None,
    min_quality_score: float = settings.visualization_min_quality_score,
    max_missing_percentage: float = settings.visualization_max_missing_percentage,
    timezone_name: str = "Europe/Berlin",
) -> DailyEvidence:
    """Build model evidence only from the selected date and registered sensors."""
    data_dir = Path(data_root) / target_date.isoformat()
    reports_dir = Path(reports_root) / target_date.isoformat()
    normalized_path = data_dir / "normalized_day.parquet"
    features_path = reports_dir / "daily_features.json"
    quality_path = reports_dir / "data_quality_report.json"
    for path in (normalized_path, features_path, quality_path):
        if not path.is_file():
            raise DailyEvidenceUnavailable(
                f"Required daily artifact is missing: {path.name}."
            )

    try:
        with features_path.open(encoding="utf-8") as features_file:
            raw_features = json.load(features_file)
        with quality_path.open(encoding="utf-8") as quality_file:
            quality_report = json.load(quality_file)
    except (OSError, json.JSONDecodeError) as error:
        raise DailyEvidenceUnavailable(
            f"Daily artifacts could not be read ({type(error).__name__})."
        ) from error
    if not isinstance(raw_features, dict) or not isinstance(quality_report, dict):
        raise DailyEvidenceUnavailable("Daily artifacts must contain JSON objects.")

    try:
        features = DailyFeatures.model_validate(raw_features)
    except ValueError as error:
        raise DailyEvidenceUnavailable("Daily features have an invalid structure.") from error
    if features.date != target_date:
        raise DailyEvidenceUnavailable(
            "Daily feature date does not match the requested date."
        )

    quality_status = evaluate_quality_report(
        quality_report,
        target_date,
        min_quality_score=min_quality_score,
        max_missing_percentage=max_missing_percentage,
    )
    if quality_status.status != "ready":
        reasons = "; ".join(quality_status.reasons) or quality_status.status
        raise DailyEvidenceUnavailable(
            f"Daily quality gate is not ready: {reasons}"
        )

    loaded_registry = registry or load_registry()
    registered_sensors = {
        sensor.entity_id: sensor for sensor in loaded_registry.sensors
    }
    registered_entities = {
        (entity.entity_type, entity.entity_name) for entity in loaded_registry.entities
    }
    stale_feature_entities = sorted(
        {
            f"{entity.entity_type}/{entity.entity_name}"
            for entity in features.entities
            if (entity.entity_type, entity.entity_name) not in registered_entities
        }
    )
    if stale_feature_entities:
        raise DailyEvidenceUnavailable(
            "Daily features reference entities absent from the current registry; "
            "refresh or rebuild the daily artifacts before investigating."
        )
    try:
        rows = pq.read_table(normalized_path).to_pylist()
    except (OSError, ValueError) as error:
        raise DailyEvidenceUnavailable(
            f"Normalized data could not be read ({type(error).__name__})."
        ) from error

    unregistered_ids = set()
    stale_sensor_metadata = set()
    for row in rows:
        sensor = registered_sensors.get(row.get("entity_id"))
        if sensor is None:
            unregistered_ids.add(str(row.get("entity_id")))
            continue
        if (
            row.get("entity_type") != sensor.entity_type
            or row.get("entity_name") != sensor.entity_name
            or row.get("sensor_name") != sensor.sensor_name
            or row.get("sensor_type") != sensor.sensor_type
            or row.get("sensor_role") != sensor.role
            or tuple(row.get("analysis_domains") or ()) != sensor.analysis_domains
            or row.get("heating_circuit") != sensor.heating_circuit
        ):
            stale_sensor_metadata.add(sensor.entity_id)
    if unregistered_ids:
        raise DailyEvidenceUnavailable(
            "Normalized archive contains sensors absent from the current registry; "
            "refresh or rebuild the daily artifacts before investigating."
        )
    if stale_sensor_metadata:
        raise DailyEvidenceUnavailable(
            "Normalized archive metadata differs from the current registry; "
            "refresh or rebuild the daily artifacts before investigating."
        )

    points_by_sensor: dict[str, list[EvidencePoint]] = defaultdict(list)
    for row in rows:
        entity_id = row.get("entity_id")
        sensor = registered_sensors.get(entity_id)
        timestamp = row.get("_time")
        if timestamp is None:
            continue
        points_by_sensor[entity_id].append(
            EvidencePoint(
                time=timestamp.isoformat(),
                value=_row_value(row, sensor.sensor_type),
                status=str(row.get("status", "unknown")),
            )
        )

    series = tuple(
        EvidenceSeries(
            reference=f"sensor:{sensor.entity_id}",
            entity_type=sensor.entity_type,
            entity_name=sensor.entity_name,
            sensor_name=sensor.sensor_name,
            sensor_type=sensor.sensor_type,
            role=sensor.role,
            analysis_domains=sensor.analysis_domains,
            points=tuple(points_by_sensor.get(sensor.entity_id, ())),
        )
        for sensor in loaded_registry.sensors
        if sensor.entity_id in points_by_sensor
    )
    return DailyEvidence(
        target_date=target_date,
        timezone=timezone_name,
        quality={
            "status": quality_status.status,
            "score": quality_status.data_quality_score,
            "missing_percentage": quality_status.missing_percentage,
            "reasons": quality_status.reasons,
        },
        features=features.model_dump(mode="json"),
        series=series,
    )


def evidence_payload(evidence: DailyEvidence) -> dict[str, Any]:
    """Convert typed evidence to a JSON-compatible payload for prompts/storage."""
    payload = asdict(evidence)
    payload["target_date"] = evidence.target_date.isoformat()
    payload["valid_evidence_refs"] = [
        "features:daily",
        *(series.reference for series in evidence.series),
    ]
    return payload
