"""Prompt guidance that separates domestic-hot-water and room-climate domains."""

from collections.abc import Iterable
from typing import Any

SOLAR_ROLES = {
    "solar_irradiance",
    "solar_radiation",
    "irradiance",
    "solar_azimuth",
    "solar_elevation",
    "azimuth",
    "elevation",
}
HEATING_ROLES = {
    "flow_temperature",
    "return_temperature",
    "operating_state",
    "heating_phase",
    "selected_target_temperature",
    "compressor_speed",
    "brine_input_temperature",
    "brine_output_temperature",
    "electrical_energy_consumption_counter",
    "thermal_energy_counter",
}
ROOM_TEMPERATURE_ROLES = {"temperature", "room_temperature", "reference_temperature"}
ENVIRONMENT_CONTEXT_ROLES = {
    "temperature",
    "outdoor_temperature",
    "wind_speed",
    "humidity",
    "weather",
    "solar_irradiance",
    "solar_radiation",
    "irradiance",
    "solar_azimuth",
    "solar_elevation",
    "azimuth",
    "elevation",
}


def _names(values: Iterable[str]) -> str:
    names = sorted({value for value in values if value})
    return ", ".join(names) if names else "keine expliziten Signale vorhanden"


def registry_domain_guidance(
    sensors: Iterable[Any], available_columns: set[str] | None = None
) -> str:
    water_signals = []
    room_signals = []
    technical_signals = []
    environment_signals = []
    solar_signals = []
    energy_signals = []
    available = available_columns

    for sensor in sensors:
        label = sensor.report_label
        if available is not None and label not in available and sensor.output_column not in available:
            continue
        signal_name = label if available is None or label in available else sensor.output_column
        role = sensor.role.lower()
        entity_type = sensor.entity_type.upper()
        domains = set(getattr(sensor, "analysis_domains", ()))
        if "warm_water" in domains:
            water_signals.append(signal_name)
        if "room_climate" in domains and (
            entity_type != "ROOM" or role in ROOM_TEMPERATURE_ROLES
        ):
            room_signals.append(signal_name)
        if "room_climate" in domains and entity_type == "TECHNICAL" and role in HEATING_ROLES:
            technical_signals.append(signal_name)
        if (
            "room_climate" in domains
            and entity_type == "ENVIRONMENT"
            and role in ENVIRONMENT_CONTEXT_ROLES
        ):
            environment_signals.append(signal_name)
        if "room_climate" in domains and role in SOLAR_ROLES:
            solar_signals.append(signal_name)
        if "energy" in domains or entity_type == "ENERGY":
            energy_signals.append(signal_name)

    return build_domain_guidance(
        water_signals=water_signals,
        room_signals=room_signals,
        technical_signals=technical_signals,
        environment_signals=environment_signals,
        solar_signals=solar_signals,
        energy_signals=energy_signals,
    )


def _collect_feature_signals(features: dict[str, Any]) -> dict[str, list[str]]:
    water_signals = []
    room_signals = []
    technical_signals = []
    environment_signals = []
    solar_signals = []
    energy_signals = []
    for entity in features.get("entities", []):
        entity_type = str(entity.get("entity_type", "")).upper()
        entity_name = str(entity.get("entity_name", ""))
        metrics = entity.get("weekly_metrics", {})
        domains = set(entity.get("analysis_domains", []))
        sensor_domains = entity.get("sensor_analysis_domains", {})
        sensor_roles = entity.get("sensor_roles", {})
        for sensor_name, sensor_domain_values in sensor_domains.items():
            signal = f"{entity_name}.{sensor_name}"
            sensor_domain_set = set(sensor_domain_values)
            role = str(sensor_roles.get(sensor_name, "")).lower()
            if "warm_water" in sensor_domain_set:
                water_signals.append(signal)
            if "room_climate" in sensor_domain_set:
                if entity_type == "ROOM":
                    room_signals.append(signal)
                elif entity_type == "TECHNICAL":
                    technical_signals.append(signal)
                elif entity_type == "ENVIRONMENT":
                    environment_signals.append(signal)
                if role in SOLAR_ROLES:
                    solar_signals.append(signal)
            if "energy" in sensor_domain_set:
                energy_signals.append(signal)
        if "warm_water" in domains and not sensor_domains and metrics.get("events"):
            water_signals.extend(
                f"{entity_name}.{sensor_name}"
                for sensor_name in metrics["events"]
            )
        if "room_climate" in domains and not sensor_domains:
            if entity_type == "ROOM":
                room_signals.append(entity_name)
            elif entity_type == "TECHNICAL":
                technical_signals.append(entity_name)
            elif entity_type == "ENVIRONMENT":
                environment_signals.append(entity_name)
        if "energy" in domains and not sensor_domains and entity_type == "ENERGY":
            energy_signals.extend(
                f"{entity_name}.{sensor_name}"
                for sensor_name in metrics.get("sensors", {})
            )

    return {
        "water_signals": water_signals,
        "room_signals": room_signals,
        "technical_signals": technical_signals,
        "environment_signals": environment_signals,
        "solar_signals": solar_signals,
        "energy_signals": energy_signals,
    }


def weekly_feature_domain_guidance(features: dict[str, Any]) -> str:
    return build_domain_guidance(**_collect_feature_signals(features))


def heating_curve_domain_guidance(features: dict[str, Any]) -> str:
    """Guidance restricted to room, outdoor and heat-pump signals."""
    signals = _collect_feature_signals(features)
    return f"""FACHLICHER RAHMEN: HEIZKURVENOPTIMIERUNG. Betrachte ausschließlich Heizung und Raumklima; weitere Bereiche liegen nicht vor.
Raum-Temperatursignale (Innentemperatur): {_names(signals["room_signals"])}.
Wärmepumpen-/Heizkreissignale (Heizanforderung, Vor-/Rücklauf, Solltemperatur, Verdichter, Takten, Strom- und Wärmemengenzähler): {_names(signals["technical_signals"])}.
Umwelt-/Wettersignale (Außentemperatur, Wind): {_names(signals["environment_signals"])}.
Die Wärmepumpe ist rücklaufgesteuert: Die Anforderung erfolgt über die geforderte Rücklauftemperatur. Beurteile die Heizkurve daher anhand der Rücklauftemperatur und des Rücklauf-Sollwerts; Vorlauf und Spreizung sind ergänzende Größen zur Wärmeabgabe.
`heat_pump_energy.electricity_consumption` und `thermal_energy` sind Tagesdifferenzen aus dem jeweils letzten gemessenen Datenbankwert des Tages minus dem letzten gemessenen Wert des Vortags; es wird keine feste Uhrzeit angenommen. `cop` ist Wärmeenergie geteilt durch Stromverbrauch und bei gleicher Energieeinheit und Bilanzgrenze dimensionslos. Gib ihn als „COP 5,1“ aus, niemals als „5,1 %“; ein Prozentzeichen ist für COP falsch. Fehlende Vortagswerte, Zählerrückgänge oder fehlender Stromverbrauch dürfen nicht geschätzt werden.
`heating_curve_comparison` vergleicht den gemessenen Rücklauf während aktiver Heizanforderung mit dem aus der Außentemperatur und Heizkurve abgeleiteten Rücklauf-Sollwert. Die Abweichung ist Ist minus Soll: positiv bedeutet wärmerer Rücklauf als Soll, negativ kühler. Bewerte die Außentemperaturbereiche einzeln und beachte immer die Stichprobenzahl; außerhalb der konfigurierten Kurvenpunkte wird kein Sollwert abgeleitet.
Die Kompressordrehzahl in `heating_curve_comparison` ist nur für zeitlich passende Heizphasen ausgewiesen. Wiederholt niedrige positive Drehzahl bei gleichzeitig über dem Rücklauf-Soll liegendem Rücklauf ist mit einer Mindestleistungsgrenze vereinbar, beweist sie aber nicht. Eine eingestellte minimale Verdichterleistung ist nicht bekannt; unterscheide Messbefund und Hypothese.
Fragen: Passt die Rücklauftemperatur zur Außentemperatur und zur Heizlast, oder ist die Heizkurve zu hoch (Überheizen, kurze Takte) oder zu niedrig (Raumtemperatur sinkt trotz Heizanforderung)? Nutze Vorlauf und Spreizung ergänzend zur Einordnung der Wärmeabgabe. Wie schnell reagieren die Räume nach Heizstart? Stelle Sonneneinstrahlung nicht als Ursache dar, da keine Strahlungsdaten vorliegen.
Wenn `heating_request_state_distribution` Zustandslabels enthält, nenne sie wörtlich als vom Heizkreis-Regler gemeldeten Zustand und unterscheide gemessene von fortgeschriebenen Intervallen. `room_off` ist für sich allein kein Nachweis einer Übertemperatur; gleiche Raumtemperatur und Sollwert ab.
Nutze `heating_request_intervals` für Beginn und Ende einer Heizanforderung. Nenne `end_reason` nur, wenn im JSON angegeben, und leite keinen Abschaltgrund selbst ab. `continues_at_day_end` bedeutet, dass am Tagesende kein Abschaltgrund beobachtet wurde.
Korrelation ist kein Kausalnachweis; nenne nur durch die Features belegte Zusammenhänge."""


def build_domain_guidance(
    *,
    water_signals: Iterable[str],
    room_signals: Iterable[str],
    technical_signals: Iterable[str],
    environment_signals: Iterable[str],
    solar_signals: Iterable[str],
    energy_signals: Iterable[str],
) -> str:
    solar_names = list(solar_signals)
    solar_note = (
        f"Explizite Solar-/Geometriesignale: {_names(solar_names)}. "
        "Nutze sie nur für belegte Einstrahlungs- oder Geometriehinweise."
        if solar_names
        else "Keine explizite Solarstrahlung sowie kein Fenster-Azimut oder "
        "keine Elevation vorhanden. Leite keinen Südfenster-Effekt oder "
        "solare Überhitzung ab. PV-Ertrag ist kein Ersatz für "
        "Solarstrahlung und belegt keine solaren Raumgewinne."
    )
    return f"""FACHLICHE TRENNUNG: Analysiere die folgenden Domänen getrennt. Übertrage keine Ursache aus einer Domäne in die andere.

1. WARMES WASSER (präsenz- und verbrauchsabhängig)
Verfügbare Zapf-/Event-/Präsenzsignale: {_names(water_signals)}.
Untersuche Speicherzyklen, Zapfprofile und thermische Speicherverluste nur, soweit passende Temperatur- und Eventmessungen vorhanden sind. Frage: Gibt es Auffälligkeiten beim Warmwasserverbrauch oder unnötige Aufheizzyklen außerhalb der typischen Präsenzzeiten? Verwende Raumtemperaturen, Fensterzustände und Sonneneinstrahlung NICHT als Erklärung für Warmwasserzyklen. Fehlen Präsenz- oder Speichertemperaturdaten, benenne diese Lücke ausdrücklich.

2. RAUMKLIMA & HEIZUNG (wetter- und geometrieabhängig)
Raum-Temperatursignale: {_names(room_signals)}.
Technische Heizsignale wie Vor-/Rücklauf, Delta T und Heizphasen: {_names(technical_signals)}.
Umwelt-/Wettersignale: {_names(environment_signals)}.
Energiesignale als möglicher Kontext, nicht als Einstrahlungsmessung: {_names(energy_signals)}.
{solar_note}
Frage: Wie reagieren die Räume auf die verfügbaren Heizkreise im Verhältnis zu Außentemperatur und Wind? Gibt es belegte Anzeichen von Überhitzung durch Sonneneinstrahlung? Stelle eine solche Verbindung nur her, wenn explizite Solarstrahlungs- oder passende Fenstergeometrie-/Expositionsdaten vorliegen. Sonst kennzeichne sie als nicht beurteilbar.

Berichte Warmwasser- und Raumklima/Heizungsergebnisse in separaten Abschnitten. Korrelation ist kein Kausalnachweis; nenne nur durch die Features belegte Zusammenhänge."""