from datetime import date
import json

import pytest
import requests
from pydantic import ValidationError

import modules.interpretation.interpretation as interpretation_module
from config.settings import Settings
from modules.interpretation import (
    DailyFeatures,
    LlamaServerClient,
    LlamaServerUnavailable,
    WeeklyFeatures,
    build_daily_prompts,
    build_prompts,
    build_room_response_prompts,
    interpret_daily_features,
    run_room_response_interpretation,
    interpret_weekly_features,
    run_daily_interpretation,
    run_interpretation,
)


def _weekly_payload() -> dict[str, object]:
    return {
        "period": {
            "start_date": "2026-10-12",
            "end_date": "2026-10-18",
            "days_included": 7,
            "days_available": 7,
        },
        "weekly_quality": {
            "overall_quality_score": 81.4,
            "missing_days": 0,
            "missing_dates": [],
            "missing_percentage": 8.6,
            "interpolated_percentage": 0.5,
        },
        "entities": [
            {
                "entity_type": "ROOM",
                "entity_name": "room_alpha",
                "heating_circuit": 1,
                "analysis_domains": ["room_climate"],
                "sensor_analysis_domains": {"temperature": ["room_climate"]},
                "sensor_roles": {"temperature": "temperature"},
                "weekly_metrics": {
                    "avg_temperature": 21.3,
                    "weekly_amplitude": 2.1,
                },
                "weekly_quality": {"data_quality_score": 82.0},
            },
            {
                "entity_type": "ENERGY",
                "entity_name": "source_beta",
                "analysis_domains": ["energy"],
                "sensor_analysis_domains": {"sensor_gamma": ["energy"]},
                "sensor_roles": {"sensor_gamma": "power"},
                "weekly_metrics": {"sensors": {"sensor_gamma": {"total": 47.2}}},
                "weekly_quality": {"data_quality_score": 90.0},
            },
            {
                "entity_type": "TECHNICAL",
                "entity_name": "water_system",
                "analysis_domains": ["warm_water"],
                "sensor_analysis_domains": {"draw_event": ["warm_water"]},
                "sensor_roles": {"draw_event": "event"},
                "weekly_metrics": {"events": {"draw_event": {"event_count": 4}}},
                "weekly_quality": {"data_quality_score": 90.0},
            },
        ],
        "system_summary": {
            "technical_total_runtime_minutes": 1240,
            "technical_total_cycles": 42,
            "energy_totals_by_entity": {"source_beta": {"sensor_gamma": 47.2}},
        },
    }


def _daily_payload() -> dict[str, object]:
    return {
        "date": "2026-10-24",
        "entities": [
            {
                "entity_type": "ROOM",
                "entity_name": "arbitrary_room",
                "heating_circuit": 1,
                "analysis_domains": ["room_climate"],
                "metrics": {
                    "temperature": {
                        "mean": {
                            "value": 21.2,
                            "records_used": 90,
                            "data_quality_score": 96.0,
                            "missing_percentage": 4.0,
                            "interpolated_percentage": 2.0,
                        }
                    }
                },
            },
            {
                "entity_type": "TECHNICAL",
                "entity_name": "water_system_alpha",
                "analysis_domains": ["warm_water"],
                "metrics": {
                    "events": {
                        "draw_sensor": {
                            "event_count": {
                                "value": 4,
                                "records_used": 4,
                                "data_quality_score": None,
                                "missing_percentage": None,
                                "interpolated_percentage": None,
                            }
                        }
                    }
                },
            },
        ],
    }


def _settings(reports_dir: str = "reports") -> Settings:
    return Settings(
        llama_server_url="http://localhost:8080/v1/chat/completions",
        llama_model="unsloth/Qwen3.6-35B-A3B-GGUF",
        llama_gpu_index=0,
        llama_gpu_other_process_max_mb=350,
        llama_connect_timeout_seconds=2,
        llama_read_timeout_seconds=9,
        llama_max_tokens=4096,
        reports_dir=reports_dir,
    )


class FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return self.payload


def test_weekly_features_validate_exact_period_and_keep_dynamic_entities() -> None:
    features = WeeklyFeatures.model_validate(_weekly_payload())

    assert features.period.days_included == 7
    assert [entity.entity_name for entity in features.entities] == [
        "room_alpha",
        "source_beta",
        "water_system",
    ]

    invalid = _weekly_payload()
    invalid["period"]["days_included"] = 6
    with pytest.raises(ValidationError, match="days_included must equal 7"):
        WeeklyFeatures.model_validate(invalid)


def test_weekly_features_require_monday_through_sunday_period() -> None:
    invalid = _weekly_payload()
    invalid["period"]["start_date"] = "2026-10-13"
    invalid["period"]["end_date"] = "2026-10-19"

    with pytest.raises(ValidationError, match="Monday through Sunday"):
        WeeklyFeatures.model_validate(invalid)


def test_system_description_is_injected_into_daily_and_weekly_prompts() -> None:
    daily = DailyFeatures.model_validate(_daily_payload())
    weekly = WeeklyFeatures.model_validate(_weekly_payload())
    prompts = [build_daily_prompts(daily), build_prompts(weekly)]

    for system_prompt, user_prompt in prompts:
        combined = f"{system_prompt}\n{user_prompt}"
        assert "Fiktive Beispielanlage" in combined
        assert "überprüfbare" in combined
        assert "Datenqualität" not in combined
        assert "höchstens zwei Nachkommastellen" in system_prompt
        assert "Zählwerte bleiben ganzzahlig" in system_prompt
        assert "Dezimalkomma, niemals einen Dezimalpunkt (8,2 statt 8.2)" in system_prompt


def test_room_response_prompt_uses_morning_curves_and_existing_response_math(
    tmp_path,
) -> None:
    daily = _daily_payload()
    daily["system_patterns"] = {
        "hourly_profile": [
            {"hour": hour, "rooms": {"Bad": 20.0 + hour / 10}}
            for hour in (1, 2, 8, 9, 10)
        ],
        "room_heating_response": [
            {
                "room": "Bad",
                "temperature_change_by_heating_state": {
                    "heating_on": {"mean_c_per_hour": 0.12, "interval_count": 8},
                    "heating_off": {"mean_c_per_hour": -0.02, "interval_count": 12},
                },
            }
        ],
    }
    features = DailyFeatures.model_validate(daily)
    _, room_prompt = build_room_response_prompts(features)
    room_data = json.loads(
        room_prompt.split("ROOM_RESPONSE_FEATURES_JSON:\n", 1)[1]
    )

    assert [row["hour"] for row in room_data["hourly_room_curves"]] == [2, 8]
    assert room_data["room_heating_response_approximation"][0]["room"] == "Bad"
    assert "02:00 und 09:00 Uhr" in room_prompt

    _, daily_prompt = build_daily_prompts(features)
    assert "bestehende Raumreaktions-Näherung" in daily_prompt
    assert "mean_c_per_hour" in daily_prompt


def test_run_room_response_interpretation_writes_separate_report(tmp_path) -> None:
    input_path = tmp_path / "daily_features.json"
    input_path.write_text(json.dumps(_daily_payload()), encoding="utf-8")

    class SuccessfulClient(LlamaServerClient):
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            assert "ROOM_RESPONSE_FEATURES_JSON" in user_prompt
            return "Raumreaktion ausgewertet."

    report_path = run_room_response_interpretation(
        input_path,
        client=SuccessfulClient(config=_settings()),
        config=_settings(reports_dir=str(tmp_path)),
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report_path.name == "room_response_report_2026-10-24.json"
    assert report["report_type"] == "room_response"
    assert report["status"] == "success"
    assert report["ai_analysis"] == "Raumreaktion ausgewertet."


def test_reference_comparison_is_excluded_from_daily_and_weekly_prompts() -> None:
    comparison = {
        "room": "Buero",
        "non_usage_2200_0600": {
            "paired_intervals": 12,
            "carried_forward_intervals": 8,
            "mean_control_minus_reference_c": 1.5,
        },
    }
    daily = _daily_payload()
    daily["system_patterns"] = {"room_reference_comparisons": [comparison]}
    weekly = _weekly_payload()
    weekly["system_patterns_by_day"] = [{
        "date": "2026-10-12",
        "patterns": {"room_reference_comparisons": [comparison]},
    }]

    for prompt in (
        build_daily_prompts(DailyFeatures.model_validate(daily))[1],
        build_prompts(WeeklyFeatures.model_validate(weekly))[1],
    ):
        assert '"room_reference_comparisons"' not in prompt
        assert '"mean_control_minus_reference_c":1.5' not in prompt.replace(" ", "")
        assert "Regelungsfühler minus Referenzfühler" not in prompt


def test_system_description_changes_the_analysis_fingerprint(tmp_path, monkeypatch) -> None:
    description_path = tmp_path / "system_description.md"
    monkeypatch.setattr(
        interpretation_module, "SYSTEM_DESCRIPTION_PATH", description_path
    )
    features = DailyFeatures.model_validate(_daily_payload())
    description_path.write_text("PVT source A", encoding="utf-8")
    first_fingerprint = interpretation_module._features_fingerprint(features)
    description_path.write_text("PVT source B", encoding="utf-8")

    second_fingerprint = interpretation_module._features_fingerprint(features)

    assert first_fingerprint != second_fingerprint


def test_prompt_template_changes_the_analysis_fingerprint(monkeypatch) -> None:
    features = DailyFeatures.model_validate(_daily_payload())
    monkeypatch.setattr(
        interpretation_module,
        "build_daily_prompts",
        lambda _features: ("system", "first prompt"),
    )
    first_fingerprint = interpretation_module._features_fingerprint(features)
    monkeypatch.setattr(
        interpretation_module,
        "build_daily_prompts",
        lambda _features: ("system", "updated prompt"),
    )

    second_fingerprint = interpretation_module._features_fingerprint(features)

    assert first_fingerprint != second_fingerprint


def test_daily_features_validate_and_build_day_specific_dynamic_prompts() -> None:
    features = DailyFeatures.model_validate(_daily_payload())
    system_prompt, user_prompt = build_daily_prompts(features)

    assert features.date == date(2026, 10, 24)
    assert "arbitrary_room" in user_prompt
    assert "water_system_alpha" not in user_prompt
    assert "draw_sensor" not in user_prompt
    assert "2026-10-24" in user_prompt
    assert "Heizkurvenoptimierung" in system_prompt
    assert "Energieberater und Effizienzmanager" in system_prompt
    assert "keine LaTeX-Delimiter" in system_prompt
    assert "Heizungssteuerung" in system_prompt
    assert "Zusammenhänge" in user_prompt
    assert "system_patterns" in user_prompt
    assert "höchstens zwei" not in user_prompt
    assert "data_quality_score" not in user_prompt
    assert "missing_percentage" not in user_prompt
    assert "interpolated_percentage" not in user_prompt
    assert features.entities[0].metrics["temperature"]["mean"]["data_quality_score"] == 96.0
    assert "qualit" not in f"{system_prompt} {user_prompt}".lower()
    assert "interpol" not in f"{system_prompt} {user_prompt}".lower()


def test_controller_reason_states_reach_daily_and_weekly_prompts() -> None:
    state_distribution = {
        "heating_signal": "plant_alpha.heat_request",
        "records_used": 4,
        "measured_records": 1,
        "carried_forward_records": 3,
        "states": [
            {"state": "room_off", "interval_count": 3, "share": 0.75},
            {"state": "on", "interval_count": 1, "share": 0.25},
        ],
    }
    state_interval = {
        "heating_signal": "plant_alpha.heat_request",
        "start": "2026-10-12T06:00:00+02:00",
        "end": "2026-10-12T07:30:00+02:00",
        "end_reason_code": "temporary_off",
        "end_reason": "Warmwasser Vorrang",
        "continues_at_day_end": False,
    }
    daily = _daily_payload()
    daily["system_patterns"] = {
        "heating_request_state_distribution": [state_distribution],
        "heating_request_intervals": [state_interval],
    }
    weekly = _weekly_payload()
    weekly["system_patterns_by_day"] = [
        {
            "date": "2026-10-12",
            "patterns": {
                "heating_request_state_distribution": [state_distribution],
                "heating_request_intervals": [state_interval],
            },
        }
    ]

    _, daily_prompt = build_daily_prompts(DailyFeatures.model_validate(daily))
    system_prompt, weekly_prompt = build_prompts(
        WeeklyFeatures.model_validate(weekly)
    )

    assert "room_off" in daily_prompt
    assert "carried_forward_records" in daily_prompt
    assert "room_off" in weekly_prompt
    assert "carried_forward_records" in weekly_prompt
    assert "Warmwasser Vorrang" in daily_prompt
    assert "Warmwasser Vorrang" in weekly_prompt
    assert "Heizung startet um 06:00 und wird um 07:30 mit dem Abschaltgrund „Warmwasser Vorrang“ beendet." in daily_prompt
    assert "Heizung startet um 06:00 und wird um 07:30 mit dem Abschaltgrund „Warmwasser Vorrang“ beendet." in weekly_prompt
    assert "leite Heizphasen nicht aus Temperaturkurven" in daily_prompt
    assert "leite Heizphasen nicht aus Temperaturkurven" in weekly_prompt
    assert "Anf. = Anteil der Zeit" not in daily_prompt
    assert "Anf. = Anteil der Zeit" not in weekly_prompt
    assert "kein Nachweis einer Übertemperatur" in weekly_prompt


def test_weekly_prompt_requires_german_and_all_seven_daily_entries() -> None:
    weekly = _weekly_payload()
    weekly["entities"][0]["weekly_metrics"]["avg_temperature"] = 21.26
    weekly["period"] = {
        "start_date": "2026-10-19",
        "end_date": "2026-10-25",
        "days_included": 7,
        "days_available": 7,
    }
    weekly["system_patterns_by_day"] = [
        {
            "date": f"2026-10-{day}",
            "patterns": {
                "configured_heating_curve": {
                    "maximum_return_temperature_c": 40.0,
                    "points": [{"outdoor_c": 0.0, "return_c": 31.0}],
                },
                "outdoor_day_profile": {
                    "temperature_0600_c": float(day),
                    "temperature_1500_c": float(day + 1),
                    "rise_0600_to_1500_c": 1.0,
                },
                "heating_curve_comparison": [
                    {
                        "outdoor_bands": [
                            {
                                "outdoor_min_c": -7.5,
                                "outdoor_max_c": 0.0,
                                "mean_deviation_c": 1.5,
                                "sample_count": 4,
                                "compressor_speed_sample_count": 3,
                                "mean_compressor_speed_pct": 42.0,
                                "minimum_nonzero_compressor_speed_pct": 42.0,
                            }
                        ]
                    }
                ],
                "heating_request_intervals": [],
                "hourly_profile": [],
            },
        }
        for day in range(19, 26)
    ]

    system_prompt, user_prompt = build_prompts(WeeklyFeatures.model_validate(weekly))
    prompt_features = json.loads(user_prompt.split("WEEKLY_FEATURES_JSON:\n", 1)[1])

    for day in range(19, 26):
        assert f"2026-10-{day}" in user_prompt
    assert prompt_features["entities"][0]["weekly_metrics"]["avg_temperature"] == 21.3
    assert prompt_features["system_patterns_by_day"][0]["patterns"][
        "heating_curve_comparison"
    ][0]["outdoor_bands"][0]["mean_deviation_c"] == 1.5
    assert prompt_features["configured_heating_curve"][
        "maximum_return_temperature_c"
    ] == 40.0
    assert weekly["entities"][0]["weekly_metrics"]["avg_temperature"] == 21.26
    assert "ausschließlich auf Deutsch" in system_prompt
    assert "berichte dort für JEDES der sieben Kalenderdaten" in user_prompt
    assert "Tagesverlauf, Wochenfazit und Empfehlung" in system_prompt
    assert "Heizkurvenabweichung Ist minus Soll" in user_prompt
    assert "Ist minus Soll 1.5 °C (n=4)" in user_prompt
    assert "Kompressor 42.0 % im Mittel (n=3)" in user_prompt


def test_daily_interpretation_writes_dated_json_report(tmp_path) -> None:
    input_path = tmp_path / "daily_features.json"
    input_path.write_text(json.dumps(_daily_payload()), encoding="utf-8")

    class SuccessfulClient(LlamaServerClient):
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            assert "arbitrary_room" in user_prompt
            return "Tagesanalyse aus den Tagesfeatures."

    output_path = run_daily_interpretation(
        input_path,
        client=SuccessfulClient(config=_settings()),
        config=_settings(reports_dir=str(tmp_path / "reports")),
    )
    report = json.loads(output_path.read_text(encoding="utf-8"))

    assert output_path.name == "daily_report_2026-10-24.json"
    assert report["report_type"] == "daily"
    assert report["report_date"] == "2026-10-24"
    assert report["days_included"] == 1
    assert report["status"] == "success"


def test_existing_successful_daily_report_skips_second_llm_call(tmp_path) -> None:
    input_path = tmp_path / "daily_features.json"
    input_path.write_text(json.dumps(_daily_payload()), encoding="utf-8")
    output_path = tmp_path / "daily_report_2026-10-24.json"

    class FirstClient(LlamaServerClient):
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            return "stored daily analysis"

    run_daily_interpretation(
        input_path,
        output_path=output_path,
        client=FirstClient(config=_settings()),
        config=_settings(),
    )
    existing_content = output_path.read_text(encoding="utf-8")

    class MustNotCallClient(LlamaServerClient):
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            raise AssertionError("Successful daily report must be reused")

    result = run_daily_interpretation(
        input_path,
        output_path=output_path,
        client=MustNotCallClient(config=_settings()),
        config=_settings(),
    )

    assert result == output_path
    assert output_path.read_text(encoding="utf-8") == existing_content


def test_prompt_includes_registry_driven_entities_without_quality_fields() -> None:
    features = WeeklyFeatures.model_validate(_weekly_payload())

    system_prompt, user_prompt = build_prompts(features)

    assert "room_alpha" in user_prompt
    assert "source_beta" not in user_prompt
    assert "sensor_gamma" not in user_prompt
    assert "water_system" not in user_prompt
    assert "technical_total_runtime_minutes" not in user_prompt
    assert "21.3" in user_prompt
    assert "Erfinde keine Sensoren" in system_prompt
    assert "HEIZKURVENOPTIMIERUNG" in user_prompt
    assert "dimensionslos" in user_prompt
    assert "Gib ihn als „COP 5,1“ aus" in user_prompt
    assert "WARMES WASSER" not in user_prompt
    assert "Energieberater und Effizienzmanager" in system_prompt
    assert "Heizungssteuerung" in system_prompt
    assert "Temperaturminimum und -maximum" in user_prompt
    assert "zeitliche Auflösung" in user_prompt
    assert "system_patterns_by_day" in user_prompt
    assert "höchstens drei Zahlen" in user_prompt
    assert "81.4" not in user_prompt
    assert "data_quality_score" not in user_prompt
    assert "missing_percentage" not in user_prompt
    assert "interpolated_percentage" not in user_prompt
    assert "weekly_quality" not in user_prompt
    assert "qualit" not in f"{system_prompt} {user_prompt}".lower()
    assert "interpol" not in f"{system_prompt} {user_prompt}".lower()


def test_llama_server_client_uses_settings_and_mocked_http_response(caplog) -> None:
    caplog.set_level("INFO", logger="modules.interpretation.interpretation")
    captured: list[dict[str, object]] = []

    def fake_post(url: str, **kwargs: object) -> FakeResponse:
        captured.append({"url": url, **kwargs})
        return FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Analyse aus Wochenfeatures."},
                    }
                ]
            }
        )

    client = LlamaServerClient(
        config=_settings(), post=fake_post, gpu_memory_check=lambda: 0
    )
    result = client.generate("system prompt", "test prompt")

    assert result == "Analyse aus Wochenfeatures."
    assert len(captured) == 1
    assert captured[0]["url"] == "http://localhost:8080/v1/chat/completions"
    assert captured[0]["timeout"] == (2, 9)
    assert captured[0]["json"]["model"] == "unsloth/Qwen3.6-35B-A3B-GGUF"
    assert captured[0]["json"]["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "test prompt"},
    ]
    assert captured[0]["json"]["stream"] is False
    assert captured[0]["json"]["temperature"] == 0.2
    assert captured[0]["json"]["max_tokens"] == 4096
    assert captured[0]["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "model=unsloth/Qwen3.6-35B-A3B-GGUF, max_tokens=4096" in caplog.text


def test_llama_server_client_can_select_a_role_specific_model() -> None:
    captured: list[dict[str, object]] = []

    def fake_post(url: str, **kwargs: object) -> FakeResponse:
        captured.append({"url": url, **kwargs})
        return FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Review"},
                    }
                ]
            }
        )

    client = LlamaServerClient(
        config=_settings(), post=fake_post, gpu_memory_check=lambda: 0
    )
    assert client.generate("system", "question", model="llama_review") == "Review"
    assert captured[0]["json"]["model"] == "llama_review"


def test_llama_server_client_sends_optional_response_schema() -> None:
    captured = []

    def fake_post(url: str, **kwargs: object) -> FakeResponse:
        captured.append(kwargs["json"])
        return FakeResponse(
            {"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]}
        )

    client = LlamaServerClient(
        config=_settings(), post=fake_post, gpu_memory_check=lambda: 0
    )
    schema = {"type": "object", "properties": {"verdict": {"type": "string"}}}
    client.generate("system", "question", response_schema=schema)
    assert captured[0]["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "review", "schema": schema},
    }


def test_llama_client_uses_reviewer_timeout_only_for_reviewer_model() -> None:
    captured_timeouts: list[tuple[float, float]] = []

    def fake_post(url: str, **kwargs: object) -> FakeResponse:
        captured_timeouts.append(kwargs["timeout"])
        return FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "OK"},
                    }
                ]
            }
        )

    client = LlamaServerClient(
        config=Settings(
            llama_review_model="glimmer-heavy",
            llama_connect_timeout_seconds=2,
            llama_read_timeout_seconds=300,
            llama_review_read_timeout_seconds=7200,
        ),
        post=fake_post,
        gpu_memory_check=lambda: 0,
    )

    client.generate("system", "analyst question", model="qwen4-heavy")
    client.generate("system", "review question", model="glimmer-heavy")

    assert captured_timeouts == [(2, 300), (2, 7200)]


def test_llama_server_client_does_not_send_a_memory_release_request() -> None:
    calls = 0

    def fake_post(url: str, **kwargs: object) -> FakeResponse:
        nonlocal calls
        calls += 1
        return FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Analyse aus Wochenfeatures."},
                    }
                ]
            }
        )

    client = LlamaServerClient(
        config=_settings(), post=fake_post, gpu_memory_check=lambda: 0
    )

    assert client.generate("system prompt", "test prompt") == "Analyse aus Wochenfeatures."
    assert calls == 1


def test_llama_server_truncation_reason_is_not_accepted_as_complete_analysis() -> None:
    client = LlamaServerClient(
        config=_settings(),
        gpu_memory_check=lambda: 0,
        post=lambda url, **kwargs: FakeResponse(
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": "cut off"},
                    }
                ]
            }
        ),
    )

    with pytest.raises(LlamaServerUnavailable, match="may be truncated"):
        client.generate("system prompt", "large prompt")


def test_unavailable_llama_server_returns_explicit_fallback_report() -> None:
    def failed_post(url: str, **kwargs: object) -> FakeResponse:
        raise requests.Timeout("mock timeout")

    features = WeeklyFeatures.model_validate(_weekly_payload())
    report = interpret_weekly_features(
        features,
        client=LlamaServerClient(
            config=_settings(), post=failed_post, gpu_memory_check=lambda: 0
        ),
        config=_settings(),
    )

    assert report.status == "fallback"
    assert report.report_date == date(2026, 10, 18)
    assert report.model_used == "unsloth/Qwen3.6-35B-A3B-GGUF"
    assert "Keine verwendbare KI-Interpretation verfügbar" in report.ai_analysis
    assert report.error == "llama-server request failed (Timeout)"


def test_client_wraps_timeout_as_llama_server_unavailable() -> None:
    def failed_post(url: str, **kwargs: object) -> FakeResponse:
        raise requests.Timeout("mock timeout")

    with pytest.raises(LlamaServerUnavailable, match="Timeout"):
        LlamaServerClient(
            config=_settings(),
            post=failed_post,
            gpu_memory_check=lambda: 0,
        ).generate(
            "system prompt", "test prompt"
        )


def test_run_writes_structured_report_json_from_weekly_artifact(tmp_path) -> None:
    input_path = tmp_path / "weekly_features.json"
    input_path.write_text(json.dumps(_weekly_payload()), encoding="utf-8")
    output_path = tmp_path / "reports" / "weekly_report_2026-10-18.json"

    class SuccessfulClient(LlamaServerClient):
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            assert "room_alpha" in user_prompt
            return "Die Wochenfeatures zeigen eine stabile Temperatur."

    result = run_interpretation(
        input_path,
        output_path=output_path,
        client=SuccessfulClient(config=_settings()),
        config=_settings(),
    )
    report = json.loads(result.read_text(encoding="utf-8"))

    assert result == output_path
    assert report["report_date"] == "2026-10-18"
    assert report["model_used"] == "unsloth/Qwen3.6-35B-A3B-GGUF"
    assert report["status"] == "success"
    assert "SYSTEM:" in report["raw_prompt"]
    assert "room_alpha" in report["raw_prompt"]
    assert report["ai_analysis"].startswith("Die Wochenfeatures")


def test_default_output_path_uses_configured_reports_directory(tmp_path) -> None:
    input_path = tmp_path / "weekly_features.json"
    input_path.write_text(json.dumps(_weekly_payload()), encoding="utf-8")

    class SuccessfulClient(LlamaServerClient):
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            return "Mock interpretation."

    result = run_interpretation(
        input_path,
        client=SuccessfulClient(config=_settings()),
        config=_settings(reports_dir=str(tmp_path / "reports")),
    )

    assert result == (
        tmp_path
        / "reports"
        / "weekly_report_2026-10-12_bis_2026-10-18.json"
    )
    assert result.exists()


def test_incomplete_week_writes_insufficient_data_without_calling_llama_server(
    tmp_path,
) -> None:
    payload = _weekly_payload()
    payload["period"]["days_available"] = 1
    input_path = tmp_path / "weekly_features.json"
    input_path.write_text(json.dumps(payload), encoding="utf-8")

    class MustNotCallClient(LlamaServerClient):
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            raise AssertionError("Incomplete week must not call llama-server")

    output_path = run_interpretation(
        input_path,
        client=MustNotCallClient(config=_settings()),
        config=_settings(reports_dir=str(tmp_path / "reports")),
    )
    report = json.loads(output_path.read_text(encoding="utf-8"))

    assert output_path.name == "weekly_report_2026-10-12_bis_2026-10-18.json"
    assert report["report_type"] == "weekly"
    assert report["period_start"] == "2026-10-12"
    assert report["period_end"] == "2026-10-18"
    assert report["days_available"] == 1
    assert report["model_used"] is None
    assert report["status"] == "insufficient_data"
    assert "1 von 7 Tagen" in report["ai_analysis"]


def test_legacy_weekly_report_without_fingerprint_is_recalculated(tmp_path) -> None:
    input_path = tmp_path / "weekly_features.json"
    input_path.write_text(json.dumps(_weekly_payload()), encoding="utf-8")
    output_path = tmp_path / "weekly_report_2026-10-12_bis_2026-10-18.json"
    existing_content = json.dumps(
        {
            "report_date": "2026-10-18",
            "generated_at": "2026-10-18T12:00:00Z",
            "model_used": "qwen3.5:9b",
            "raw_prompt": "previous prompt",
            "ai_analysis": "previous analysis",
            "status": "success",
            "error": None,
        }
    ) + "\n"
    output_path.write_text(existing_content, encoding="utf-8")

    class SuccessfulClient(LlamaServerClient):
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            assert "Fiktive Beispielanlage" in user_prompt
            return "Analyse mit aktualisiertem Anlagenkontext."

    result = run_interpretation(
        input_path,
        output_path=output_path,
        client=SuccessfulClient(config=_settings()),
        config=_settings(),
    )
    regenerated = json.loads(result.read_text(encoding="utf-8"))

    assert result == output_path
    assert output_path.read_text(encoding="utf-8") != existing_content
    assert regenerated["ai_analysis"] == "Analyse mit aktualisiertem Anlagenkontext."
    assert regenerated["features_fingerprint"]


def test_existing_fallback_report_is_retried(tmp_path) -> None:
    input_path = tmp_path / "weekly_features.json"
    input_path.write_text(json.dumps(_weekly_payload()), encoding="utf-8")
    output_path = tmp_path / "weekly_report_2026-10-18.json"
    output_path.write_text(
        json.dumps(
            {
                "report_date": "2026-10-18",
                "generated_at": "2026-10-18T12:00:00Z",
                "model_used": "qwen3.5:9b",
                "raw_prompt": "previous prompt",
                "ai_analysis": "fallback",
                "status": "fallback",
                "error": "llama-server unavailable",
            }
        ),
        encoding="utf-8",
    )

    class SuccessfulClient(LlamaServerClient):
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            return "New successful analysis."

    run_interpretation(
        input_path,
        output_path=output_path,
        client=SuccessfulClient(config=_settings()),
        config=_settings(),
    )

    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["status"] == "success"
    assert report["ai_analysis"] == "New successful analysis."