from datetime import date, timedelta
import json

import pytest
import yaml
import pyarrow.parquet as pq

from modules.data_quality import build_data_quality_report
from modules.entity_registry import load_registry
from modules.pull_data import build_normalized_table, day_bounds
from modules.sensors import SENSORS
from modules.weekly_aggregation import (
    aggregate_weekly_features,
    load_daily_features,
    run_weekly_aggregation,
)


def _daily_features(
    day: date,
    temperature: float,
    quality: float = 90.0,
    heating_count: int = 2,
) -> dict[str, object]:
    metric = lambda value, records=96: {
        "value": value,
        "records_used": records,
        "data_quality_score": quality,
        "missing_percentage": round(100 - quality, 2),
        "interpolated_percentage": 0.0,
    }
    return {
        "date": day.isoformat(),
        "entities": [
            {
                "entity_type": "ROOM",
                "entity_name": "Raum_A",
                "heating_circuit": 1,
                "metrics": {
                    "temperature": {
                        "minimum": metric(temperature - 1),
                        "maximum": metric(temperature + 1),
                        "mean": metric(temperature),
                    },
                    "thermal_phases": {
                        "heating": {
                            "count": metric(heating_count),
                            "average_duration_minutes": metric(30),
                            "longest_duration_minutes": metric(45),
                            "average_rate_per_hour": metric(0.4),
                            "maximum_rate_per_hour": metric(0.7),
                        },
                        "cooling": {
                            "count": metric(1),
                            "average_duration_minutes": metric(60),
                            "longest_duration_minutes": metric(60),
                            "average_rate_per_hour": metric(0.2),
                            "maximum_rate_per_hour": metric(0.2),
                        },
                    },
                },
            },
            {
                "entity_type": "TECHNICAL",
                "entity_name": "heatpump",
                "heating_circuit": None,
                "metrics": {
                    "components": {
                        "heat_request": {
                            "starts": metric(3),
                            "stops": metric(3),
                            "cycles": metric(3),
                            "runtime_minutes": metric(120),
                            "shortest_runtime_minutes": metric(20),
                            "longest_runtime_minutes": metric(50),
                        }
                    },
                    "flow": {
                        "average_flow": metric(35),
                        "average_return": metric(30),
                        "average_delta_t": metric(5),
                        "minimum_delta_t": metric(4),
                        "maximum_delta_t": metric(6),
                    },
                    "heat_pump_energy": {
                        "electricity_consumption": metric(2),
                        "thermal_energy": metric(5),
                        "cop": metric(2.5),
                    },
                },
            },
            {
                "entity_type": "ENERGY",
                "entity_name": "pv",
                "heating_circuit": None,
                "metrics": {
                    "sensors": {
                        "power": {
                            "minimum": metric(0),
                            "maximum": metric(2000),
                            "mean": metric(500),
                            "total": metric(48000),
                        }
                    }
                },
            },
        ],
    }


def test_rolling_window_uses_exactly_seven_consecutive_dates_and_reports_gap() -> None:
    end_date = date(2026, 10, 18)
    daily = [
        _daily_features(end_date - timedelta(days=offset), 20 + offset)
        for offset in range(7)
        if offset != 3
    ]

    weekly = aggregate_weekly_features(daily, end_date)

    assert weekly["period"] == {
        "start_date": "2026-10-12",
        "end_date": "2026-10-18",
        "days_included": 7,
        "days_available": 6,
    }
    assert weekly["weekly_quality"]["missing_days"] == 1
    assert weekly["weekly_quality"]["missing_dates"] == ["2026-10-15"]
    assert weekly["weekly_quality"]["overall_quality_score"] == round(90 * 6 / 7, 2)
    assert weekly["weekly_quality"]["missing_percentage"] == round(
        (10 * 6 + 100) / 7, 2
    )


def test_date_inside_week_uses_monday_through_sunday_calendar_week() -> None:
    selected_date = date(2026, 10, 14)
    daily = [
        _daily_features(date(2026, 10, 12) + timedelta(days=offset), 20.0)
        for offset in range(7)
    ]

    weekly = aggregate_weekly_features(daily, selected_date)

    assert weekly["period"] == {
        "start_date": "2026-10-12",
        "end_date": "2026-10-18",
        "days_included": 7,
        "days_available": 7,
    }


def test_weekly_aggregation_preserves_daily_system_patterns() -> None:
    monday = date(2026, 10, 12)
    daily = [
        _daily_features(monday + timedelta(days=offset), 20.0)
        for offset in range(7)
    ]
    daily[0]["system_patterns"] = {
        "room_heating_response": [{"room": "Raum_A", "sample_count": 12}],
        "flow_delta_by_heating_state": [],
        "room_reference_comparisons": [
            {"room": "Raum_B", "non_usage_2200_0600": {"paired_intervals": 12}}
        ],
    }

    weekly = aggregate_weekly_features(daily, monday)

    assert weekly["system_patterns_by_day"] == [
        {
            "date": monday.isoformat(),
            "patterns": daily[0]["system_patterns"],
        }
    ]


def test_weekly_room_phases_and_circuit_are_aggregated() -> None:
    end_date = date(2026, 10, 18)
    daily = [
        _daily_features(end_date - timedelta(days=offset), 20 + offset)
        for offset in range(7)
    ]

    weekly = aggregate_weekly_features(daily, end_date)
    room = next(entity for entity in weekly["entities"] if entity["entity_type"] == "ROOM")

    assert room["heating_circuit"] == 1
    assert room["weekly_metrics"]["avg_temperature"] == 23.0
    assert room["weekly_metrics"]["weekly_amplitude"] == 8.0
    assert room["weekly_metrics"]["heating_phases"]["total_count"] == 14
    assert room["weekly_metrics"]["heating_phases"]["average_duration_minutes"] == 30


def test_technical_and_energy_summaries_are_generic() -> None:
    end_date = date(2026, 10, 18)
    daily = [
        _daily_features(end_date - timedelta(days=offset), 20.0)
        for offset in range(7)
    ]

    weekly = aggregate_weekly_features(daily, end_date)
    technical = next(
        entity for entity in weekly["entities"] if entity["entity_type"] == "TECHNICAL"
    )
    energy = next(
        entity for entity in weekly["entities"] if entity["entity_type"] == "ENERGY"
    )

    assert technical["weekly_metrics"]["components"]["heat_request"]["runtime_minutes"] == 840
    assert technical["weekly_metrics"]["components"]["heat_request"]["cycles"] == 21
    assert technical["weekly_metrics"]["flow"]["average_delta_t"] == 5
    assert technical["weekly_metrics"]["heat_pump_energy"] == {
        "electricity_consumption": 14,
        "thermal_energy": 35,
        "cop": 2.5,
    }
    assert energy["weekly_metrics"]["sensors"]["power"]["total"] == 336000
    assert weekly["system_summary"]["technical_total_runtime_minutes"] == 840
    assert weekly["system_summary"]["energy_totals_by_entity"]["pv"]["power"] == 336000


def test_duplicate_daily_artifacts_are_rejected() -> None:
    end_date = date(2026, 10, 18)
    one_day = _daily_features(end_date, 20.0)

    with pytest.raises(ValueError, match="Duplicate daily feature artifact"):
        aggregate_weekly_features([one_day, one_day], end_date)


def test_unscored_daily_artifact_is_not_treated_as_zero_missing() -> None:
    end_date = date(2026, 10, 18)
    unscored = _daily_features(end_date, 20.0)
    unscored["entities"] = []

    weekly = aggregate_weekly_features([unscored], end_date)

    assert weekly["weekly_quality"]["unscored_days"] == ["2026-10-18"]
    assert weekly["weekly_quality"]["overall_quality_score"] == 0.0
    assert weekly["weekly_quality"]["missing_percentage"] == 100.0


def test_artifacts_must_match_registry_entity_and_circuit() -> None:
    end_date = date(2026, 10, 18)
    bad_entity = _daily_features(end_date, 20.0)
    bad_entity["entities"][0]["entity_name"] = "unregistered_room"

    with pytest.raises(ValueError, match="unregistered entity"):
        aggregate_weekly_features([bad_entity], end_date)

    bad_circuit = _daily_features(end_date, 20.0)
    bad_circuit["entities"][0]["heating_circuit"] = 2
    with pytest.raises(ValueError, match="Heating circuit mismatch"):
        aggregate_weekly_features([bad_circuit], end_date)


def test_daily_metric_sensor_names_must_exist_in_registry() -> None:
    end_date = date(2026, 10, 18)
    daily = _daily_features(end_date, 20.0)
    daily["entities"][1]["metrics"]["components"]["unregistered_component"] = (
        daily["entities"][1]["metrics"]["components"].pop("heat_request")
    )

    with pytest.raises(ValueError, match="unregistered components"):
        aggregate_weekly_features([daily], end_date)


def test_loader_and_runner_read_date_partitioned_feature_files(tmp_path) -> None:
    end_date = date(2026, 10, 18)
    features = _daily_features(end_date, 20.0)
    feature_dir = tmp_path / end_date.isoformat()
    feature_dir.mkdir()
    (feature_dir / "daily_features.json").write_text(
        json.dumps(features), encoding="utf-8"
    )

    loaded = load_daily_features(tmp_path, end_date, end_date)
    output_path = run_weekly_aggregation(
        tmp_path,
        end_date,
        output_path=tmp_path / "weekly_features.json",
        normalized_root=tmp_path / "normalized",
        quality_root=tmp_path / "quality",
    )
    output = json.loads(output_path.read_text(encoding="utf-8"))

    assert loaded == [features]
    assert output_path.exists()
    assert output["period"]["days_available"] == 1


def test_runner_stores_calendar_week_features_under_sunday(tmp_path) -> None:
    selected_date = date(2026, 10, 14)
    monday = date(2026, 10, 12)
    sunday = date(2026, 10, 18)
    for offset in range(7):
        day = monday + timedelta(days=offset)
        feature_dir = tmp_path / day.isoformat()
        feature_dir.mkdir()
        (feature_dir / "daily_features.json").write_text(
            json.dumps(_daily_features(day, 20.0)), encoding="utf-8"
        )

    output_path = run_weekly_aggregation(tmp_path, selected_date)

    assert output_path == tmp_path / sunday.isoformat() / "weekly_features.json"
    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert output["period"]["start_date"] == monday.isoformat()
    assert output["period"]["end_date"] == sunday.isoformat()


def test_loader_derives_features_from_normalized_parquet_and_quality_json(
    tmp_path,
) -> None:
    day = date(2026, 10, 18)
    start, _ = day_bounds(day, "Europe/Berlin")
    room_sensor = next(
        sensor
        for sensor in SENSORS
        if sensor.entity_type == "ROOM" and sensor.role == "temperature"
    )
    records = [
        {
            "_time": start + timedelta(minutes=15 * index),
            "_field": "value",
            "entity_id": room_sensor.entity_id,
            "_value": 20.0 + index / 100,
        }
        for index in range(96)
    ]
    normalized = build_normalized_table(records, day)
    quality = build_data_quality_report(normalized, day, "Europe/Berlin")
    normalized_path = tmp_path / "data" / day.isoformat() / "normalized_day.parquet"
    quality_path = tmp_path / "reports" / day.isoformat() / "data_quality_report.json"
    normalized_path.parent.mkdir(parents=True)
    quality_path.parent.mkdir(parents=True)
    pq.write_table(normalized, normalized_path)
    quality_path.write_text(json.dumps(quality), encoding="utf-8")

    loaded = load_daily_features(
        tmp_path / "reports",
        day,
        day,
        normalized_root=tmp_path / "data",
    )

    assert len(loaded) == 1
    assert loaded[0]["date"] == day.isoformat()
    assert any(entity["entity_type"] == "ROOM" for entity in loaded[0]["entities"])


def test_registry_allows_multiple_room_names_on_the_supported_circuit(tmp_path) -> None:
    registry_data = {
        "rooms": {
            "room_alpha": {
                "heating_circuit": 1,
                "temperature": {
                    "entity_id": "sensor.alpha.temperature",
                    "sensor_type": "numeric",
                },
            },
            "room_beta": {
                "heating_circuit": 1,
                "temperature": {
                    "entity_id": "sensor.beta.temperature",
                    "sensor_type": "numeric",
                },
            },
        }
    }
    path = tmp_path / "registry.yaml"
    path.write_text(yaml.safe_dump(registry_data), encoding="utf-8")

    registry = load_registry(path)

    assert [entity.heating_circuit for entity in registry.entities] == [1, 1]