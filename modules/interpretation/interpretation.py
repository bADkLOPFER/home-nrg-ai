"""Interpret heating features using the configured llama.cpp server."""

import argparse
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator
import requests

from config.settings import Settings, settings
from config.paths import config_path
from modules.interpretation.domain_prompts import heating_curve_domain_guidance
from modules.interpretation.gpu_memory import GpuMemoryCheckError, GpuMemoryGuard

logger = logging.getLogger(__name__)
SYSTEM_DESCRIPTION_PATH = config_path("system_description.md")
PROMPT_EXCLUDED_FIELDS = {
    "data_quality_score",
    "missing_percentage",
    "interpolated_percentage",
    "weekly_quality",
}


def load_system_description() -> str:
    return SYSTEM_DESCRIPTION_PATH.read_text(encoding="utf-8").strip()


def _heating_curve_view(features: dict[str, Any]) -> dict[str, Any]:
    """Keep only room-climate/heating entities; drop DHW, PV, battery, grid, prices."""
    view = {key: value for key, value in features.items() if key != "system_summary"}
    view["entities"] = [
        entity
        for entity in features.get("entities", [])
        if "room_climate" in entity.get("analysis_domains", [])
    ]
    patterns = view.get("system_patterns")
    if isinstance(patterns, dict):
        patterns.pop("room_reference_comparisons", None)
    for day in view.get("system_patterns_by_day", []):
        day_patterns = day.get("patterns")
        if isinstance(day_patterns, dict):
            day_patterns.pop("room_reference_comparisons", None)
    return view


def _without_quality_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_quality_fields(item)
            for key, item in value.items()
            if key not in PROMPT_EXCLUDED_FIELDS
        }
    if isinstance(value, list):
        return [_without_quality_fields(item) for item in value]
    return value


def _hourly_table(rows: list[dict[str, Any]], step_hours: int) -> str:
    room_names = sorted({name for row in rows for name in row.get("rooms", {})})
    columns = [
        ("Außen", "outdoor_c"),
        ("Vorlauf", "flow_c"),
        ("Rücklauf", "return_c"),
        ("ΔT", "delta_t_c"),
        ("Rücklauf-Soll", "return_target_c"),
        ("Kompr. %", "compressor_speed_pct"),
    ]

    def cell(values: list[float | None]) -> str:
        present = [value for value in values if value is not None]
        return f"{sum(present) / len(present):.1f}" if present else "–"

    header = ["Zeit", *(label for label, _ in columns), *room_names]
    lines = [" | ".join(header)]
    for start in range(0, 24, step_hours):
        group = [row for row in rows if start <= row["hour"] < start + step_hours]
        if not group:
            continue
        cells = [f"{start:02d}h"]
        cells += [cell([row.get(key) for row in group]) for _, key in columns]
        cells += [cell([row.get("rooms", {}).get(name) for row in group]) for name in room_names]
        lines.append(" | ".join(cells))
    return "\n".join(lines)


def _extract_hourly_tables(prompt_features: dict[str, Any], step_hours: int) -> str:
    """Move hourly profiles out of the JSON payload into compact text tables."""
    day_patterns: list[tuple[str, dict[str, Any]]] = []
    if isinstance(prompt_features.get("system_patterns"), dict):
        day_patterns.append((str(prompt_features.get("date", "")), prompt_features["system_patterns"]))
    for item in prompt_features.get("system_patterns_by_day", []):
        if isinstance(item.get("patterns"), dict):
            day_patterns.append((str(item.get("date", "")), item["patterns"]))
    tables = []
    for day, patterns in day_patterns:
        rows = patterns.pop("hourly_profile", None)
        if rows:
            tables.append(f"{day}\n{_hourly_table(rows, step_hours)}")
    if not tables:
        return ""
    return (
        "STUNDENPROFIL (lokale Zeit, Mittelwerte je Zeitraum; Temperaturen in °C, Kompressor in %; ΔT = Vorlauf minus "
        "Rücklauf; Rücklauf-Soll = gemeldeter Heizkreis-Sollwert; weitere Spalten sind Raumtemperaturen; – = kein Wert):\n"
        + "\n\n".join(tables)
        + "\n\n"
    )


def _heating_interval_summary(prompt_features: dict[str, Any]) -> str:
    intervals_by_day = []
    system_patterns = prompt_features.get("system_patterns")
    if isinstance(system_patterns, dict):
        intervals_by_day.append(
            (str(prompt_features.get("date", "")), system_patterns.get("heating_request_intervals", []))
        )
    for item in prompt_features.get("system_patterns_by_day", []):
        patterns = item.get("patterns")
        if isinstance(patterns, dict):
            intervals_by_day.append(
                (str(item.get("date", "")), patterns.get("heating_request_intervals", []))
            )

    lines = []
    for day, intervals in intervals_by_day:
        for interval in intervals:
            start = datetime.fromisoformat(interval["start"]).strftime("%H:%M")
            end = interval.get("end")
            if end is None:
                description = (
                    f"Heizung startet um {start} und bleibt bis Tagesende aktiv; "
                    "ein Abschaltzeitpunkt wurde nicht beobachtet."
                )
            else:
                end_time = datetime.fromisoformat(end).strftime("%H:%M")
                reason = interval.get("end_reason") or interval.get("end_reason_code")
                end_text = (
                    f" mit dem Abschaltgrund „{reason}“"
                    if reason
                    else "; der Abschaltgrund ist unbekannt"
                )
                description = (
                    f"Heizung startet um {start} und wird um {end_time}"
                    f"{end_text} beendet."
                )
            lines.append(f"- {day}: {description}")
    if not lines:
        return ""
    return (
        "HEIZZEITEN (maßgeblich sind die gemeldeten Schaltzustände; Start und Ende "
        "nicht aus Temperaturkurven ableiten):\n"
        + "\n".join(lines)
        + "\n\n"
    )


def _weekly_day_summary(prompt_features: dict[str, Any]) -> str:
    lines = []
    for item in prompt_features.get("system_patterns_by_day", []):
        day = str(item.get("date", ""))
        patterns = item.get("patterns")
        if not isinstance(patterns, dict):
            continue
        outdoor = patterns.get("outdoor_day_profile", {})

        def temperature_value(value: Any) -> str:
            return f"{value:.1f} °C" if isinstance(value, (int, float)) else "n. v."

        def temperature(key: str) -> str:
            value = outdoor.get(key) if isinstance(outdoor, dict) else None
            return f"{value:.1f} °C" if isinstance(value, (int, float)) else "n. v."

        def speed_value(value: Any) -> str:
            return f"{value:.1f} %" if isinstance(value, (int, float)) else "n. v."

        room_response = []
        for room in patterns.get("room_heating_response", []):
            changes = room.get("temperature_change_by_heating_state", {})
            active = changes.get("heating_on", {})
            inactive = changes.get("heating_off", {})
            room_response.append(
                f"{room.get('room')}: an {temperature_value(active.get('mean_c_per_hour'))} "
                f"(n={active.get('interval_count', 0)}), aus "
                f"{temperature_value(inactive.get('mean_c_per_hour'))} "
                f"(n={inactive.get('interval_count', 0)})"
            )

        flow_patterns = patterns.get("flow_delta_by_heating_state", [])
        flow_summary = ""
        if flow_patterns:
            flow = flow_patterns[0]
            flow_summary = (
                f"; ΔT an {temperature_value(flow.get('heating_on', {}).get('mean_delta_t_c'))} "
                f"(n={flow.get('heating_on', {}).get('sample_count', 0)}), aus "
                f"{temperature_value(flow.get('heating_off', {}).get('mean_delta_t_c'))} "
                f"(n={flow.get('heating_off', {}).get('sample_count', 0)})"
            )

        curve_comparisons = patterns.get("heating_curve_comparison", [])
        curve_summary = ""
        if curve_comparisons:
            curve = curve_comparisons[0]
            bands = [
                f"{band['outdoor_min_c']:g} bis {band['outdoor_max_c']:g} °C: "
                f"Ist minus Soll {temperature_value(band.get('mean_deviation_c'))} "
                f"(n={band.get('sample_count', 0)}), Kompressor "
                f"{speed_value(band.get('mean_compressor_speed_pct'))} im Mittel "
                f"(n={band.get('compressor_speed_sample_count', 0)}), "
                f"kleinster positiver Wert "
                f"{speed_value(band.get('minimum_nonzero_compressor_speed_pct'))}"
                for band in curve.get("outdoor_bands", [])
                if band.get("sample_count", 0)
            ]
            curve_summary = (
                "; Heizkurvenabweichung: " + ", ".join(bands)
                if bands
                else "; Heizkurvenvergleich ohne Werte innerhalb des Kurvenbereichs"
            )

        intervals = patterns.get("heating_request_intervals", [])
        if intervals:
            heating = []
            for interval in intervals:
                start = datetime.fromisoformat(interval["start"]).strftime("%H:%M")
                end = interval.get("end")
                reason = interval.get("end_reason") or interval.get("end_reason_code")
                if end is None:
                    heating.append(f"ab {start} bis Tagesende aktiv")
                else:
                    end_time = datetime.fromisoformat(end).strftime("%H:%M")
                    reason_text = f", Ende: {reason}" if reason else ", Ende ohne bekannten Grund"
                    heating.append(f"{start}–{end_time}{reason_text}")
            heating_text = "; ".join(heating)
        else:
            heating_text = "keine Heizphase im Tagesfeature ausgewiesen"

        lines.append(
            f"- {day}: Außen 06:00 {temperature('temperature_0600_c')}, "
            f"15:00 {temperature('temperature_1500_c')}, "
            f"Änderung {temperature('rise_0600_to_1500_c')}; Heizung: {heating_text}. "
            f"Raumreaktion: {'; '.join(room_response)}{flow_summary}{curve_summary}."
        )
    if not lines:
        return ""
    return (
        "TAGESÜBERSICHT (alle aufgeführten Tage müssen in der Antwort vorkommen):\n"
        + "\n".join(lines)
        + "\n\n"
    )


def _compact_weekly_prompt_features(prompt_features: dict[str, Any]) -> dict[str, Any]:
    compact_days = []
    configured_curve = {}
    for item in prompt_features.get("system_patterns_by_day", []):
        patterns = item.get("patterns")
        if not isinstance(patterns, dict):
            continue
        if not configured_curve:
            configured_curve = patterns.get("configured_heating_curve", {})
        distributions = [
            {
                "heating_signal": distribution.get("heating_signal"),
                "records_used": distribution.get("records_used"),
                "measured_records": distribution.get("measured_records"),
                "carried_forward_records": distribution.get("carried_forward_records"),
                "states": [
                    {
                        "state": state.get("state"),
                        "interval_count": state.get("interval_count"),
                        "share": state.get("share"),
                    }
                    for state in distribution.get("states", [])
                ],
            }
            for distribution in patterns.get("heating_request_state_distribution", [])
        ]
        compact_days.append(
            {
                "date": item.get("date"),
                "patterns": {
                    "outdoor_day_profile": patterns.get("outdoor_day_profile", {}),
                    "heating_curve_comparison": patterns.get(
                        "heating_curve_comparison", []
                    ),
                    "heating_request_intervals": patterns.get(
                        "heating_request_intervals", []
                    ),
                    "heating_request_state_distribution": distributions,
                },
            }
        )

    return {
        "period": prompt_features.get("period"),
        "entities": prompt_features.get("entities", []),
        "configured_heating_curve": configured_curve,
        "system_patterns_by_day": compact_days,
    }


def _round_prompt_floats(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 1)
    if isinstance(value, dict):
        return {key: _round_prompt_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_prompt_floats(item) for item in value]
    return value


class WeeklyPeriod(BaseModel):
    model_config = ConfigDict(extra="allow")

    start_date: date
    end_date: date
    days_included: int
    days_available: int | None = None

    @model_validator(mode="after")
    def validate_seven_day_period(self) -> "WeeklyPeriod":
        if self.days_included != 7:
            raise ValueError("weekly_features.period.days_included must equal 7")
        if self.start_date.weekday() != 0 or self.end_date.weekday() != 6:
            raise ValueError("weekly_features period must run Monday through Sunday")
        if self.end_date - self.start_date != timedelta(days=6):
            raise ValueError("weekly_features period must span exactly seven dates")
        if self.days_available is not None and not 0 <= self.days_available <= 7:
            raise ValueError("days_available must be between 0 and 7")
        return self


class WeeklyEntity(BaseModel):
    model_config = ConfigDict(extra="allow")

    entity_type: str = Field(min_length=1)
    entity_name: str = Field(min_length=1)
    heating_circuit: int | None = None
    weekly_metrics: dict[str, Any] = Field(default_factory=dict)
    weekly_quality: dict[str, Any] = Field(default_factory=dict)


class WeeklyFeatures(BaseModel):
    model_config = ConfigDict(extra="allow")

    period: WeeklyPeriod
    weekly_quality: dict[str, Any] = Field(default_factory=dict)
    entities: list[WeeklyEntity] = Field(default_factory=list)
    system_summary: dict[str, Any] = Field(default_factory=dict)


class DailyEntity(BaseModel):
    model_config = ConfigDict(extra="allow")

    entity_type: str = Field(min_length=1)
    entity_name: str = Field(min_length=1)
    heating_circuit: int | None = None
    analysis_domains: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class DailyFeatures(BaseModel):
    model_config = ConfigDict(extra="allow")

    date: date
    entities: list[DailyEntity] = Field(default_factory=list)


class InterpretationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_date: date
    report_type: Literal["daily", "weekly", "room_response"] = "weekly"
    period_start: date | None = None
    period_end: date | None = None
    days_included: int = 7
    days_available: int = 7
    features_fingerprint: str | None = None
    generated_at: datetime
    model_used: str | None
    raw_prompt: str
    ai_analysis: str
    status: Literal["success", "fallback", "insufficient_data"]
    error: str | None = None


class LlamaServerUnavailable(RuntimeError):
    """The llama.cpp server did not return a usable completion."""


class LlamaServerClient:
    """Small, mockable client for llama.cpp's OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        config: Settings = settings,
        post: Callable[..., Any] | None = None,
        gpu_memory_check: Callable[[], int | None] | None = None,
    ) -> None:
        self._config = config
        self._post = post or requests.post
        self._gpu_memory_check = (
            gpu_memory_check
            if gpu_memory_check is not None
            else GpuMemoryGuard(
                max_other_process_mb=config.llama_gpu_other_process_max_mb,
                gpu_index=config.llama_gpu_index,
            ).check
        )
        self._review_gpu_memory_check = self._gpu_memory_check
        if (
            gpu_memory_check is None
            and config.llama_review_gpu_other_process_max_mb is not None
        ):
            self._review_gpu_memory_check = GpuMemoryGuard(
                max_other_process_mb=config.llama_review_gpu_other_process_max_mb,
                gpu_index=config.llama_gpu_index,
            ).check

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: str | None = None,
        review: bool = False,
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        review_limit = self._config.llama_review_gpu_other_process_max_mb
        limit = (
            review_limit
            if review and review_limit is not None
            else self._config.llama_gpu_other_process_max_mb
        )
        try:
            check = self._review_gpu_memory_check if review else self._gpu_memory_check
            other_process_mb = check()
        except GpuMemoryCheckError as error:
            logger.warning("llama-server request blocked by GPU memory guard: %s", error)
            raise LlamaServerUnavailable(
                f"GPU memory guard blocked the model request: {error}"
            ) from error
        logger.info(
            "GPU memory guard passed: non-llama usage=%s MB, limit=%s MB",
            other_process_mb,
            limit,
        )
        selected_model = model or self._config.llama_model
        payload = {
            "model": selected_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "temperature": 0.2,
            "max_tokens": self._config.llama_max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "review", "schema": response_schema},
            }
        logger.info(
            "Sending prompt to llama-server: model=%s, max_tokens=%s",
            selected_model,
            self._config.llama_max_tokens,
        )
        read_timeout_seconds = self._config.llama_read_timeout_seconds
        if (
            model is not None
            and model == self._config.llama_review_model
            and self._config.llama_review_read_timeout_seconds is not None
        ):
            read_timeout_seconds = (
                self._config.llama_review_read_timeout_seconds
            )
        try:
            response = self._post(
                self._config.llama_server_url,
                json=payload,
                timeout=(
                    self._config.llama_connect_timeout_seconds,
                    read_timeout_seconds,
                ),
            )
            response.raise_for_status()
            response_body = response.json()
            choices = response_body.get("choices")
            if (
                not isinstance(choices, list)
                or not choices
                or not isinstance(choices[0], dict)
            ):
                raise LlamaServerUnavailable(
                    "llama-server returned no completion choices"
                )
            choice = choices[0]
            if choice.get("finish_reason") == "length":
                raise LlamaServerUnavailable(
                    "llama-server response reached max_tokens and may be truncated"
                )
            message = choice.get("message")
            answer = message.get("content") if isinstance(message, dict) else None
            if not isinstance(answer, str) or not answer.strip():
                raise LlamaServerUnavailable("llama-server returned an empty response")
            return answer.strip()
        except LlamaServerUnavailable:
            raise
        except (requests.RequestException, ValueError, TypeError, AttributeError) as error:
            raise LlamaServerUnavailable(
                f"llama-server request failed ({type(error).__name__})"
            ) from error


def build_prompts(features: WeeklyFeatures) -> tuple[str, str]:
    """Create a generic prompt from the complete validated feature artifact."""
    system_description = load_system_description()
    prompt_features = _without_quality_fields(
        _heating_curve_view(features.model_dump(mode="json"))
    )
    domain_guidance = heating_curve_domain_guidance(prompt_features)
    weekly_day_summary = _weekly_day_summary(prompt_features)
    hourly_tables = _extract_hourly_tables(prompt_features, 3)
    heating_intervals = _heating_interval_summary(prompt_features)
    feature_payload = json.dumps(
        _round_prompt_floats(_compact_weekly_prompt_features(prompt_features)),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    system_prompt = (
        "AUSGABESPRACHE VERBINDLICH: Verfasse die gesamte Antwort ausschließlich "
        "auf Deutsch. Englische Überschriften, Sätze und Absätze sind unzulässig; "
        "übersetze englische Sensorlabels in natürliches Deutsch. "
        "Du bist ein erfahrener Energieberater und Effizienzmanager für Gebäude. "
        "Deine einzige Aufgabe ist die Optimierung der Heizkurve und "
        "Heizungssteuerung einer Wärmepumpe bei verlässlichem thermischem "
        "Komfort. Interpretiere "
        "ausschließlich die bereitgestellten aggregierten Wochen-Features zu "
        "Heizanforderung, Außen- und Innentemperatur sowie Vor- und Rücklauf. "
        "Erfinde keine Sensoren, Ursachen, Messwerte, Einheiten oder "
        "Handlungssicherheit. Verwende genau die deutschen Abschnitte "
        "Tagesverlauf, Wochenfazit und Empfehlung. Wenn "
        "Runde jede Mess- und Kennzahl in der Antwort auf höchstens zwei "
        "Nachkommastellen; Zählwerte bleiben ganzzahlig. Verwende das "
        "Dezimalkomma, niemals einen Dezimalpunkt (8,2 statt 8.2). "
        "eine Einheit unbekannt ist, nenne den Zahlenwert ohne eine Einheit "
        "zu unterstellen. Schreibe Zahlen und Formeln browserlesbar, zum Beispiel "
        "6,1 °C oder ΔT = 8,8 °C; verwende keine LaTeX-Delimiter oder "
        "LaTeX-Befehle."
    )
    user_prompt = (
        "ANLAGENBESCHREIBUNG DES BETREIBERS:\n"
        f"{system_description}\n\n"
        "Analysiere die Messinhalte wie ein Energieberater, nicht den "
        "Aufbereitungsprozess. Beginne mit dem Abschnitt `Tagesverlauf` und "
        "berichte dort für JEDES der sieben Kalenderdaten vom Wochenanfang bis "
        "zum Wochenende mindestens einen Befund. Schreibe genau sieben "
        "chronologische Aufzählungspunkte, einen für jedes Datum. Lasse keinen "
        "Tag aus; wenn ein "
        "Tageswert fehlt, benenne das ausdrücklich. Schließe mit `Wochenfazit` "
        "und `Empfehlung`. Die gesamte Antwort muss Deutsch sein. "
        "Beginne danach mit den wichtigsten quantitativen Befunden: "
        "Nutze vorrangig das STUNDENPROFIL und `system_patterns_by_day`: "
        "vergleiche dort den Verlauf von Außentemperatur, Rücklauf, Rücklauf-Soll, "
        "Vorlauf und ΔT über die Tageszeit und zwischen den Tagen. Berücksichtige "
        "außerdem die Heizkurvenabweichung Ist minus Soll je Außentemperaturbereich "
        "nur bei ausreichender Stichprobe. Verwende die "
        "HEIZZEITEN für Start, Ende und Abschaltgrund; leite Heizphasen nicht aus "
        "Temperaturkurven oder stündlichen Heizanforderungsanteilen ab. Vergleiche "
        "die gemessene "
        "Raumtemperaturänderung bei aktiver und inaktiver Heizanforderung, die "
        "60-Minuten-Reaktion nach Heizstart, die Spreizung im Heizbetrieb und den "
        "Raum-Außen-Abstand. Vergleiche diese Muster zwischen Tagen, sofern "
        "genügend Messintervalle vorhanden sind. Beachte jeweils die Stichprobenzahl. "
        "Nutze Temperaturminimum und -maximum, Mittelwert und Wochenamplitude als "
        "Kontext; setze sie "
        "zu Heizphasen, Laufzeiten, Takten und Vor-/Rücklauf beziehungsweise Delta-T "
        "in Beziehung, soweit diese Kennzahlen vorhanden sind. Beurteile, ob die "
        "Kennzahlen auf Überheizen, unnötige Laufzeit, häufiges Takten oder "
        "auffällige Wärmeabgabe hindeuten. Erkläre mindestens einen belegten "
        "Zusammenhang zwischen Raumtemperatur und Heizungskennzahlen. Verwende "
        "höchstens drei Zahlen als Belege und liste nicht alle Kennzahlen auf. "
        "Behaupte ohne zeitliche Auflösung keine zeitgleiche Abhängigkeit oder "
        "Ursache. Schließe mit "
        "konkreten, vorsichtigen Ansätzen zur Anpassung der Heizkurve (Steilheit, "
        "Niveau, Absenkung) und "
        "nenne jeweils, welche Messgröße den Erfolg prüfen würde. Wenn die "
        "Features keinen belastbaren Zusammenhang hergeben, sage das ausdrücklich.\n\n"
        f"{domain_guidance}\n\n"
        f"{weekly_day_summary}"
        f"{heating_intervals}"
        f"{hourly_tables}"
        "WEEKLY_FEATURES_JSON:\n"
        f"{feature_payload}"
    )
    return system_prompt, user_prompt


def build_daily_prompts(features: DailyFeatures) -> tuple[str, str]:
    """Create a registry/entity-driven prompt for a single daily feature artifact."""
    system_description = load_system_description()
    prompt_features = _without_quality_fields(
        _heating_curve_view(features.model_dump(mode="json"))
    )
    domain_guidance = heating_curve_domain_guidance(
        {
            "entities": [
                {
                    "entity_type": entity["entity_type"],
                    "entity_name": entity["entity_name"],
                    "analysis_domains": entity["analysis_domains"],
                    "weekly_metrics": entity["metrics"],
                }
                for entity in prompt_features["entities"]
            ]
        }
    )
    hourly_tables = _extract_hourly_tables(prompt_features, 1)
    heating_intervals = _heating_interval_summary(prompt_features)
    feature_payload = json.dumps(
        prompt_features,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    system_prompt = (
        "Du bist ein erfahrener Energieberater und Effizienzmanager für Gebäude. "
        "Dein vorrangiges Ziel ist eine möglichst effiziente Heizungssteuerung bei "
        "verlässlichem thermischem Komfort. Interpretiere ausschließlich die "
        "bereitgestellten Tagesfeatures und den darin enthaltenen "
        "`system_patterns`. Erfinde keine Sensoren, Ursachen, "
        "Messwerte, Einheiten oder Handlungssicherheit. Unterscheide Beobachtung "
        "Runde jede Mess- und Kennzahl in der Antwort auf höchstens zwei "
        "Nachkommastellen; Zählwerte bleiben ganzzahlig. Verwende das "
        "Dezimalkomma, niemals einen Dezimalpunkt (8,2 statt 8.2). "
        "von Hypothese. Die Analyse dient ausschließlich der Heizkurvenoptimierung "
        "(Heizanforderung, Außen-/Innentemperatur, Vor-/Rücklauf). "
        "Antworte auf Deutsch. Schreibe Einheiten und Formeln browserlesbar, zum "
        "Beispiel 6,1 °C und ΔT = 8,8 °C; verwende keine LaTeX-Delimiter oder "
        "LaTeX-Befehle."
    )
    user_prompt = (
        "ANLAGENBESCHREIBUNG DES BETREIBERS:\n"
        f"{system_description}\n\n"
        f"Analysiere die Messinhalte des Tages {features.date.isoformat()}, nicht "
        "den Aufbereitungsprozess. Beginne mit den wichtigsten quantitativen "
        "Befunden. Nutze vorrangig das STUNDENPROFIL (Verlauf von Außentemperatur, "
        "Vorlauf, Rücklauf, ΔT und Soll über die Tageszeit). Vergleiche außerdem "
        "den gemessenen Rücklauf mit dem aus der Heizkurve abgeleiteten Rücklauf-Soll je "
        "Außentemperaturbereich und beachte die Stichprobenzahl. Verwende die "
        "HEIZZEITEN für Start, Ende und Abschaltgrund; leite Heizphasen nicht aus "
        "Temperaturkurven oder stündlichen Heizanforderungsanteilen ab. Vergleiche "
        "zusätzlich die Raumtemperaturkurven von 02:00 bis 09:00. Verwende die "
        "bestehende Raumreaktions-Näherung in `room_heating_response` als "
        "ergänzenden Tageskontext und beachte, dass sie nicht auf dieses Zeitfenster "
        "beschränkt ist. Nutze außerdem die unter `system_patterns` berechnete "
        "Temperaturänderung bei aktiver/inaktiver Heizanforderung, die "
        "Temperaturreaktion 60 Minuten nach Heizstart, die Spreizung im "
        "Heizbetrieb sowie den Raum-Außen-Abstand. Berücksichtige die jeweilige "
        "Stichprobenzahl und leite aus wenigen Intervallen keine allgemeine Regel "
        "ab. Nutze Raumtemperatur-Minimum, -Maximum, Mittelwert, Amplitude "
        "und Zeitpunkte sowie Heizphasen, Laufzeiten, Takte und Vor-/Rücklauf- "
        "oder Delta-T-Kennzahlen, soweit vorhanden. Setze diese Signale in "
        "Beziehung und leite daraus vorsichtige Ansätze für eine effizientere "
        "Heizungssteuerung ab; nenne auch, woran sich eine Verbesserung messen "
        "ließe. Erkläre mindestens einen belegten Zusammenhang zwischen "
        "Raumtemperatur und Heizverhalten, "
        "sofern beide Signale vorhanden sind. Behaupte ohne zeitlich passende "
        "Daten keine Korrelation oder Ursache. Solar- oder Fensterursachen nur "
        "bei expliziten Strahlungs-/Geometriedaten benennen.\n\n"
        f"{domain_guidance}\n\n"
        f"{heating_intervals}"
        f"{hourly_tables}"
        "DAILY_FEATURES_JSON:\n"
        f"{feature_payload}"
    )
    return system_prompt, user_prompt


def build_room_response_prompts(
    features: DailyFeatures,
) -> tuple[str, str]:
    """Create a focused prompt comparing room-temperature curves from 02:00 to 09:00."""
    system_description = load_system_description()
    patterns = features.model_dump(mode="json").get("system_patterns", {})
    hourly_profile = (
        patterns.get("hourly_profile", []) if isinstance(patterns, dict) else []
    )
    morning_profile = [
        row
        for row in hourly_profile
        if isinstance(row, dict)
        and isinstance(row.get("hour"), int)
        and 2 <= row["hour"] < 9
    ]
    room_response = (
        patterns.get("room_heating_response", [])
        if isinstance(patterns, dict)
        else []
    )
    response_features = {
        "date": features.date.isoformat(),
        "window_local": "02:00-09:00",
        "hourly_room_curves": morning_profile,
        "room_heating_response_approximation": room_response,
    }
    system_prompt = (
        "Du bist Energieberater und vergleichst die Temperaturreaktion mehrerer "
        "Räume an einem gemeinsamen Heizkreis. Antworte ausschließlich auf "
        "Deutsch. Unterscheide Messbefund und Hypothese, beachte Stichprobenzahlen "
        "und behaupte keine Kausalität aus einer beobachteten Kurve. "
        "Die Raumreaktions-Näherung ist ein ergänzender Tageswert und nicht "
        "ausschließlich für das morgendliche Fenster berechnet."
    )
    user_prompt = (
        "ANLAGENBESCHREIBUNG DES BETREIBERS:\n"
        f"{system_description}\n\n"
        f"Vergleiche für {features.date.isoformat()} die Raumtemperaturkurven "
        "zwischen 02:00 und 09:00 Uhr Ortszeit. Nutze die Stundenmittel von "
        "02:00 bis 08:59 sowie die mitgelieferte mathematische Näherung aus "
        "`room_heating_response_approximation`. Vergleiche Aufwärmverlauf und "
        "Temperaturänderungen der Räume unter Berücksichtigung der gemeinsamen "
        "Heizanforderung. Benenne auffällige Unterschiede und Datenlücken, aber "
        "leite daraus allein keine Ursache oder konkrete Anlagenänderung ab. "
        "Nutze höchstens drei Zahlen als Belege und formuliere vorsichtige, "
        "prüfbare Beobachtungen.\n\n"
        "ROOM_RESPONSE_FEATURES_JSON:\n"
        f"{json.dumps(response_features, ensure_ascii=False, separators=(',', ':'), allow_nan=False)}"
    )
    return system_prompt, user_prompt


def _fallback_analysis(features: WeeklyFeatures, error: str) -> str:
    quality = features.weekly_quality
    missing_days = quality.get("missing_days", "unbekannt")
    score = quality.get("overall_quality_score", "nicht verfügbar")
    return (
        "Keine verwendbare KI-Interpretation verfügbar. Es wurde kein vollständiger "
        "KI-Text gespeichert. "
        f"Validierte Wochenfeatures bleiben erhalten; Datenqualität: {score}, "
        f"fehlende Tage: {missing_days}. Technischer Status: {error}."
    )


def interpret_weekly_features(
    features: WeeklyFeatures,
    client: LlamaServerClient | None = None,
    config: Settings = settings,
) -> InterpretationReport:
    system_prompt, user_prompt = build_prompts(features)
    raw_prompt = f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_prompt}"
    llama_client = client or LlamaServerClient(config)
    try:
        analysis = llama_client.generate(system_prompt, user_prompt)
        status: Literal["success", "fallback"] = "success"
        error = None
    except LlamaServerUnavailable as exception:
        error = str(exception)
        logger.warning("llama-server unavailable; saving explicit fallback report")
        analysis = _fallback_analysis(features, error)
        status = "fallback"

    return InterpretationReport(
        report_date=features.period.end_date,
        report_type="weekly",
        generated_at=datetime.now(timezone.utc),
        model_used=config.llama_model,
        raw_prompt=raw_prompt,
        ai_analysis=analysis,
        status=status,
        error=error,
    )


def interpret_daily_features(
    features: DailyFeatures,
    client: LlamaServerClient | None = None,
    config: Settings = settings,
) -> InterpretationReport:
    system_prompt, user_prompt = build_daily_prompts(features)
    raw_prompt = f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_prompt}"
    llama_client = client or LlamaServerClient(config)
    try:
        analysis = llama_client.generate(system_prompt, user_prompt)
        status: Literal["success", "fallback"] = "success"
        error = None
    except LlamaServerUnavailable as exception:
        error = str(exception)
        logger.warning("llama-server unavailable; saving explicit daily fallback")
        analysis = (
            "Keine vollständige Tagesinterpretation verfügbar; es wurde kein "
            f"vollständiger KI-Text gespeichert. Technischer Status: {error}."
        )
        status = "fallback"

    return InterpretationReport(
        report_date=features.date,
        report_type="daily",
        period_start=features.date,
        period_end=features.date,
        days_included=1,
        days_available=1,
        generated_at=datetime.now(timezone.utc),
        model_used=config.llama_model,
        raw_prompt=raw_prompt,
        ai_analysis=analysis,
        status=status,
        error=error,
    )


def interpret_room_response_features(
    features: DailyFeatures,
    client: LlamaServerClient | None = None,
    config: Settings = settings,
) -> InterpretationReport:
    system_prompt, user_prompt = build_room_response_prompts(features)
    raw_prompt = f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_prompt}"
    llama_client = client or LlamaServerClient(config)
    try:
        analysis = llama_client.generate(system_prompt, user_prompt)
        status: Literal["success", "fallback"] = "success"
        error = None
    except LlamaServerUnavailable as exception:
        error = str(exception)
        logger.warning("llama-server unavailable; saving room-response fallback")
        analysis = (
            "Keine vollständige Raumreaktionsanalyse verfügbar; es wurde kein "
            f"vollständiger KI-Text gespeichert. Technischer Status: {error}."
        )
        status = "fallback"

    return InterpretationReport(
        report_date=features.date,
        report_type="room_response",
        period_start=features.date,
        period_end=features.date,
        days_included=1,
        days_available=1,
        generated_at=datetime.now(timezone.utc),
        model_used=config.llama_model,
        raw_prompt=raw_prompt,
        ai_analysis=analysis,
        status=status,
        error=error,
    )


def load_weekly_features(path: str | Path) -> WeeklyFeatures:
    with Path(path).open(encoding="utf-8") as feature_file:
        payload = json.load(feature_file)
    return WeeklyFeatures.model_validate(payload)


def load_daily_features(path: str | Path) -> DailyFeatures:
    with Path(path).open(encoding="utf-8") as feature_file:
        payload = json.load(feature_file)
    return DailyFeatures.model_validate(payload)


def _features_fingerprint(features: BaseModel) -> str:
    if isinstance(features, DailyFeatures):
        system_prompt, user_prompt = build_daily_prompts(features)
    elif isinstance(features, WeeklyFeatures):
        system_prompt, user_prompt = build_prompts(features)
    else:
        raise TypeError(f"Unsupported feature model: {type(features).__name__}")
    return _prompt_fingerprint(system_prompt, user_prompt)


def _prompt_fingerprint(system_prompt: str, user_prompt: str) -> str:
    payload = json.dumps(
        {"system_prompt": system_prompt, "user_prompt": user_prompt},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_interpretation_report(
    report: InterpretationReport, output_path: str | Path
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output:
        json.dump(
            report.model_dump(mode="json"),
            output,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        output.write("\n")
    temporary_path.replace(path)
    return path


def run_interpretation(
    weekly_features_path: str | Path,
    output_path: str | Path | None = None,
    client: LlamaServerClient | None = None,
    config: Settings = settings,
) -> Path:
    features = load_weekly_features(weekly_features_path)
    features_fingerprint = _features_fingerprint(features)
    destination = (
        Path(output_path)
        if output_path is not None
        else Path(config.reports_dir)
        / (
            f"weekly_report_{features.period.start_date.isoformat()}_bis_"
            f"{features.period.end_date.isoformat()}.json"
        )
    )
    if destination.exists():
        try:
            existing_report = InterpretationReport.model_validate_json(
                destination.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as error:
            raise ValueError(
                f"Existing weekly report is invalid; refusing to overwrite: {destination}"
            ) from error
        if (
            existing_report.features_fingerprint == features_fingerprint
            and existing_report.status in {"success", "insufficient_data"}
        ):
            logger.info(
                "Weekly report already exists; skipping interpretation: %s",
                destination,
            )
            return destination
        logger.info("Weekly features changed or previous run was incomplete; recalculating")

    if features.period.days_available != features.period.days_included:
        available = features.period.days_available or 0
        total = features.period.days_included
        analysis = (
            f"Wocheninterpretation übersprungen: Es liegen nur {available} von "
            f"{total} Tagen vor. Für einen Wochenbericht werden sieben vollständige "
            "Tagesfeatures benötigt. Erzeuge zuerst die fehlenden Tagesartefakte."
        )
        report = InterpretationReport(
            report_date=features.period.end_date,
            period_start=features.period.start_date,
            period_end=features.period.end_date,
            days_included=total,
            days_available=available,
            features_fingerprint=features_fingerprint,
            generated_at=datetime.now(timezone.utc),
            model_used=None,
            raw_prompt="",
            ai_analysis=analysis,
            status="insufficient_data",
        )
    else:
        report = interpret_weekly_features(features, client=client, config=config)
        report = report.model_copy(
            update={
                "period_start": features.period.start_date,
                "period_end": features.period.end_date,
                "days_included": features.period.days_included,
                "days_available": features.period.days_available or 0,
                "features_fingerprint": features_fingerprint,
            }
        )
    return write_interpretation_report(report, destination)


def run_daily_interpretation(
    daily_features_path: str | Path,
    output_path: str | Path | None = None,
    client: LlamaServerClient | None = None,
    config: Settings = settings,
) -> Path:
    features = load_daily_features(daily_features_path)
    features_fingerprint = _features_fingerprint(features)
    destination = (
        Path(output_path)
        if output_path is not None
        else Path(config.reports_dir)
        / f"daily_report_{features.date.isoformat()}.json"
    )
    if destination.exists():
        try:
            existing_report = InterpretationReport.model_validate_json(
                destination.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as error:
            raise ValueError(
                f"Existing daily report is invalid; refusing to overwrite: {destination}"
            ) from error
        if (
            existing_report.features_fingerprint == features_fingerprint
            and existing_report.status == "success"
        ):
            logger.info("Daily report already exists; skipping interpretation: %s", destination)
            return destination
        logger.info("Daily features changed or prior report was incomplete; recalculating")

    report = interpret_daily_features(features, client=client, config=config)
    report = report.model_copy(update={"features_fingerprint": features_fingerprint})
    return write_interpretation_report(report, destination)


def run_room_response_interpretation(
    daily_features_path: str | Path,
    output_path: str | Path | None = None,
    client: LlamaServerClient | None = None,
    config: Settings = settings,
) -> Path:
    features = load_daily_features(daily_features_path)
    system_prompt, user_prompt = build_room_response_prompts(features)
    features_fingerprint = _prompt_fingerprint(system_prompt, user_prompt)
    destination = (
        Path(output_path)
        if output_path is not None
        else Path(config.reports_dir)
        / f"room_response_report_{features.date.isoformat()}.json"
    )
    if destination.exists():
        try:
            existing_report = InterpretationReport.model_validate_json(
                destination.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as error:
            raise ValueError(
                f"Existing room-response report is invalid; refusing to overwrite: {destination}"
            ) from error
        if (
            existing_report.features_fingerprint == features_fingerprint
            and existing_report.status == "success"
        ):
            logger.info(
                "Room-response report already exists; skipping interpretation: %s",
                destination,
            )
            return destination

    report = interpret_room_response_features(features, client=client, config=config)
    report = report.model_copy(update={"features_fingerprint": features_fingerprint})
    return write_interpretation_report(report, destination)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--daily-features")
    inputs.add_argument("--room-response-features")
    inputs.add_argument("--weekly-features")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        if args.daily_features:
            path = run_daily_interpretation(
                args.daily_features,
                output_path=args.output,
            )
        elif args.room_response_features:
            path = run_room_response_interpretation(
                args.room_response_features,
                output_path=args.output,
            )
        else:
            path = run_interpretation(
                args.weekly_features,
                output_path=args.output,
            )
    except Exception as error:
        logger.error(
            "Interpretation failed (%s): %s", type(error).__name__, error
        )
        return 1
    logger.info("Saved interpretation to %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())