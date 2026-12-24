from types import SimpleNamespace

from modules.interpretation.domain_prompts import (
    registry_domain_guidance,
    weekly_feature_domain_guidance,
)


def _sensor(
    entity_type: str,
    entity_name: str,
    role: str,
    label: str,
    analysis_domains: tuple[str, ...] = (),
) -> SimpleNamespace:
    return SimpleNamespace(
        entity_type=entity_type,
        entity_name=entity_name,
        role=role,
        report_label=label,
        output_column=label,
        analysis_domains=analysis_domains,
    )


def test_registry_prompt_separates_water_from_room_climate_and_pv() -> None:
    sensors = [
        _sensor("ROOM", "arbitrary_room", "temperature", "Room temperature", ("room_climate",)),
        _sensor("ENVIRONMENT", "outdoor", "temperature", "Outdoor temperature", ("room_climate",)),
        _sensor("ENVIRONMENT", "occupancy", "presence", "Presence", ("warm_water",)),
        _sensor("TECHNICAL", "system_alpha", "event", "Water draw event", ("warm_water",)),
        _sensor("TECHNICAL", "system_alpha", "flow_temperature", "Supply temperature", ("room_climate",)),
        _sensor("TECHNICAL", "system_alpha", "brine_input_temperature", "Brine input", ("room_climate",)),
        _sensor("ENERGY", "source_alpha", "power", "PV power", ("energy",)),
    ]

    guidance = registry_domain_guidance(
        sensors,
        {
            "Room temperature",
            "Outdoor temperature",
            "Presence",
            "Water draw event",
            "Supply temperature",
            "Brine input",
            "PV power",
        },
    )

    water_domain, climate_domain = guidance.split("2. RAUMKLIMA & HEIZUNG")
    assert "Water draw event" in water_domain
    assert "Presence" in water_domain
    assert "Room temperature" not in water_domain
    assert "Supply temperature" in climate_domain
    assert "Brine input" in climate_domain
    assert "Outdoor temperature" in climate_domain
    assert "PV-Ertrag ist kein Ersatz für Solarstrahlung" in guidance
    assert "Keine explizite Solarstrahlung" in guidance


def test_explicit_solar_metadata_enables_solar_context_without_room_names() -> None:
    guidance = registry_domain_guidance(
        [
            _sensor(
                "ENVIRONMENT",
                "arbitrary_environment",
                "solar_irradiance",
                "Irradiance signal",
                ("room_climate",),
            )
        ],
        {"Irradiance signal"},
    )

    assert "Explizite Solar-/Geometriesignale: Irradiance signal" in guidance
    assert "arbitrary_environment" not in guidance


def test_weekly_prompt_uses_only_explicitly_registered_solar_feature() -> None:
    features = {
        "entities": [
            {
                "entity_type": "ENVIRONMENT",
                "entity_name": "weather_source",
                "analysis_domains": ["room_climate"],
                "sensor_analysis_domains": {"sun_measurement": ["room_climate"]},
                "sensor_roles": {"sun_measurement": "solar_irradiance"},
                "weekly_metrics": {},
            }
        ]
    }

    guidance = weekly_feature_domain_guidance(features)

    assert "Explizite Solar-/Geometriesignale: weather_source.sun_measurement" in guidance
    assert "PV-Ertrag ist kein Ersatz für Solarstrahlung" not in guidance