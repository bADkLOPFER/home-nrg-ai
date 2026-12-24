from datetime import date, datetime, timedelta, timezone
import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

import modules.investigation.data_tools as data_tools
from config.settings import Settings
from modules.entity_registry import load_registry
from modules.interpretation import LlamaServerUnavailable
from modules.interpretation.gpu_memory import GpuMemoryLimitExceeded
from modules.investigation import (
    DailyEvidence,
    DailyEvidenceUnavailable,
    DailyInvestigationService,
    EvidencePoint,
    EvidenceSeries,
    InvestigationFailed,
    InvestigationStore,
)
from modules.investigation.service import _prompt_evidence


DAY = date(2026, 10, 24)


def _settings() -> Settings:
    return Settings(
        llama_server_url="http://localhost:8080/v1/chat/completions",
        llama_model="legacy-model",
        llama_analyze_model="llama_analyze",
        llama_review_model="llama_review",
        llama_review_response_format="json_schema",
        timezone="Europe/Berlin",
    )


def _evidence() -> DailyEvidence:
    return DailyEvidence(
        target_date=DAY,
        timezone="Europe/Berlin",
        quality={"status": "ready", "score": 95.0},
        features={"date": DAY.isoformat(), "entities": []},
        series=(
            EvidenceSeries(
                reference="sensor:room.temperature",
                entity_type="ROOM",
                entity_name="Bad",
                sensor_name="temperature",
                sensor_type="numeric",
                role="temperature",
                analysis_domains=("room_climate",),
                points=(
                    EvidencePoint(
                        time="2026-10-24T05:00:00+00:00",
                        value=20.5,
                        status="measured",
                    ),
                ),
            ),
        ),
    )


class FakeModelClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = iter(responses)
        self.models: list[str] = []
        self.prompts: list[str] = []
        self.review_calls: list[bool] = []
        self.response_schemas: list[dict | None] = []

    def generate(
        self, system_prompt: str, user_prompt: str, *, model: str,
        review: bool = False, response_schema: dict | None = None
    ) -> str:
        self.models.append(model)
        self.prompts.append(f"{system_prompt}\n{user_prompt}")
        self.review_calls.append(review)
        self.response_schemas.append(response_schema)
        return next(self.responses)


def _model_responses() -> list[str]:
    return [
        json.dumps(
            {
                "answer": "Die Raumtemperatur lag bei 20,5 °C.",
                "observations": [
                    {
                        "claim": "Im Bad wurden 20,5 °C gemessen.",
                        "evidence_refs": ["sensor:room.temperature"],
                    }
                ],
                "hypotheses": [
                    {
                        "claim": "Der Raum könnte leicht unter dem Komfortziel liegen.",
                        "evidence_refs": ["sensor:room.temperature"],
                        "alternatives": ["Der Messpunkt könnte nicht repräsentativ sein."],
                        "proposed_test": "Weitere Morgenwerte mit dem Komfortziel vergleichen.",
                    }
                ],
                "open_questions": [],
            }
        ),
        json.dumps(
            {
                "verdict": "partially_supported",
                "findings": [
                    {
                        "claim": "Der Messwert ist belegt; ein Komfortdefizit ist nicht bewiesen.",
                        "evidence_refs": ["sensor:room.temperature"],
                    }
                ],
                "counterarguments": ["Es liegt nur ein Messpunkt vor."],
                "missing_data": ["Weitere Messpunkte im Tagesverlauf."],
            }
        ),
    ]


def test_prompt_evidence_samples_series_and_preserves_citations_and_counts() -> None:
    points = []
    for index in range(96):
        value = float(index)
        if index == 23:
            value = -12.0
        elif index == 71:
            value = 999.0
        status = "missing" if index == 48 else "measured"
        points.append(
            {
                "time": (
                    datetime(2026, 10, 24, tzinfo=timezone.utc)
                    + timedelta(minutes=15 * index)
                ).isoformat(),
                "value": None if status == "missing" else value,
                "status": status,
            }
        )
    evidence = {
        "target_date": DAY.isoformat(),
        "timezone": "Europe/Berlin",
        "quality": {"status": "ready", "score": 95.0},
        "knowledge": {"reference": "knowledge:operator_system_description"},
        "features": {"date": DAY.isoformat()},
        "valid_evidence_refs": [
            "features:daily",
            "sensor:room.temperature",
            "knowledge:operator_system_description",
        ],
        "series": [
            {
                "reference": "sensor:room.temperature",
                "entity_type": "ROOM",
                "entity_name": "Bad",
                "sensor_name": "temperature",
                "sensor_type": "numeric",
                "role": "temperature",
                "analysis_domains": ["room_climate"],
                "points": points,
            }
        ],
    }

    prompt_evidence = _prompt_evidence(evidence)
    prompt_series = prompt_evidence["series"][0]
    sampled = prompt_series["sampled_points"]
    sampled_times = {point[0] for point in sampled}

    assert prompt_evidence["valid_evidence_refs"] == evidence["valid_evidence_refs"]
    assert prompt_series["reference"] == "sensor:room.temperature"
    assert prompt_series["point_count"] == 96
    assert prompt_series["status_counts"] == {"measured": 95, "missing": 1}
    assert len(sampled) == 8
    assert points[0]["time"] in sampled_times
    assert points[-1]["time"] in sampled_times
    assert points[23]["time"] in sampled_times
    assert points[71]["time"] in sampled_times
    assert len(evidence["series"][0]["points"]) == 96


def test_daily_investigation_runs_both_aliases_and_persists_evidence(
    tmp_path,
) -> None:
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    client = FakeModelClient(_model_responses())
    service = DailyInvestigationService(
        tmp_path / "data",
        tmp_path / "reports",
        store,
        client=client,
        config=_settings(),
        evidence_loader=lambda _day: _evidence(),
    )

    record = service.run(DAY, "Wie war die Temperatur im Bad?")

    assert client.models == ["llama_analyze", "llama_review"]
    assert client.review_calls == [False, True]
    assert client.response_schemas[0] is None
    schema = client.response_schemas[1]
    assert set(schema["required"]) == {
        "verdict", "findings", "counterarguments", "missing_data"
    }
    assert "unknown_evidence_refs" not in schema["properties"]
    assert record["status"] == "completed"
    assert record["analysis"]["hypotheses"][0]["proposed_test"]
    assert record["review"]["verdict"] == "partially_supported"
    assert record["evidence"]["target_date"] == DAY.isoformat()
    assert len(record["evidence"]["series"][0]["points"]) == 1
    assert record["evidence"]["knowledge"]["source"] == "system_description.md"
    assert '"sampled_points"' in client.prompts[0]
    assert "Fasse dich kurz." in client.prompts[0]
    assert "Fasse dich kurz." in client.prompts[1]
    assert "Fiktive Beispielanlage" in client.prompts[0]
    assert store.list_for_day(DAY)[0]["id"] == record["id"]


def test_reviewer_schema_is_optional(tmp_path) -> None:
    client = FakeModelClient(_model_responses())
    service = DailyInvestigationService(
        tmp_path / "data",
        tmp_path / "reports",
        InvestigationStore(tmp_path / "investigations.sqlite3"),
        client=client,
        config=Settings(llama_review_response_format="text"),
        evidence_loader=lambda _day: _evidence(),
    )
    service.run(DAY, "Tagesprüfung")
    assert client.response_schemas == [None, None]


def test_invalid_reviewer_response_format_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="LLAMA_REVIEW_RESPONSE_FORMAT"):
        DailyInvestigationService(
            tmp_path / "data",
            tmp_path / "reports",
            InvestigationStore(tmp_path / "investigations.sqlite3"),
            config=Settings(llama_review_response_format="invalid"),
        )


def test_pipeline_runs_chronologically_and_carries_reviewed_hypotheses(
    tmp_path,
) -> None:
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    client = FakeModelClient(_model_responses() * 2)

    def evidence_loader(target_date: date) -> DailyEvidence:
        evidence = _evidence()
        return DailyEvidence(
            target_date=target_date,
            timezone=evidence.timezone,
            quality=evidence.quality,
            features={"date": target_date.isoformat(), "entities": []},
            series=evidence.series,
        )

    service = DailyInvestigationService(
        tmp_path / "data",
        tmp_path / "reports",
        store,
        client=client,
        config=_settings(),
        evidence_loader=evidence_loader,
    )
    first = service.enqueue(DAY, "Tagesprüfung")
    assert first["analysis_status"] == "open"
    assert first["review_status"] == "open"
    assert service.process_pipeline_stage(first["id"]) == "review_open"
    assert service.process_pipeline_stage(first["id"]) == "completed"

    second_day = DAY + timedelta(days=1)
    second = service.enqueue(second_day, "Tagesprüfung")
    assert service.process_pipeline_stage(second["id"]) == "review_open"
    assert "Der Raum könnte leicht unter dem Komfortziel liegen." in client.prompts[2]
    assert service.process_pipeline_stage(second["id"]) == "completed"

    memory = store.hypothesis_memory(before_date=second_day)
    assert len(memory) == 1
    assert memory[0]["target_date"] == DAY.isoformat()
    assert memory[0]["investigation_verdict"] == "partially_supported"
    assert store.get_pipeline(second["id"])["hypothesis_count"] == 1


def test_pipeline_records_reviewer_used_after_configuration_changes(tmp_path) -> None:
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    client = FakeModelClient(_model_responses())
    service = DailyInvestigationService(
        tmp_path / "data",
        tmp_path / "reports",
        store,
        client=client,
        config=_settings(),
        evidence_loader=lambda _day: _evidence(),
    )
    job = service.enqueue(DAY, "Tagesprüfung")
    assert service.process_pipeline_stage(job["id"]) == "review_open"

    updated_service = DailyInvestigationService(
        tmp_path / "data",
        tmp_path / "reports",
        store,
        client=client,
        config=Settings(llama_review_model="cascade-heavy"),
    )
    assert updated_service.process_pipeline_stage(job["id"]) == "completed"
    assert client.models[-1] == "cascade-heavy"
    assert store.get(job["id"])["reviewer_model"] == "cascade-heavy"


def test_pipeline_waits_for_vram_without_failing_the_investigation(tmp_path) -> None:
    class BusyOnceClient:
        def __init__(self) -> None:
            self.busy = True

        def generate(
            self, system_prompt: str, user_prompt: str, *, model: str, review: bool = False
        ) -> str:
            if self.busy:
                self.busy = False
                try:
                    raise GpuMemoryLimitExceeded("GPU is busy")
                except GpuMemoryLimitExceeded as error:
                    raise LlamaServerUnavailable("GPU memory guard blocked request") from error
            return _model_responses()[0]

    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    service = DailyInvestigationService(
        tmp_path / "data",
        tmp_path / "reports",
        store,
        client=BusyOnceClient(),
        config=_settings(),
        evidence_loader=lambda _day: _evidence(),
    )
    job = service.enqueue(DAY, "Tagesprüfung")

    assert service.process_pipeline_stage(job["id"]) == "waiting_vram"
    assert store.get_pipeline(job["id"])["analysis_status"] == "waiting_vram"
    assert store.get(job["id"])["status"] == "running"
    assert service.process_pipeline_stage(job["id"]) == "review_open"


def test_pipeline_restart_recovery_and_failed_review_retry_preserve_analysis(
    tmp_path,
) -> None:
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    investigation_id, _ = store.create_pipeline(
        DAY, "Tagesprüfung", "analyst", "reviewer", {}
    )
    saved_analysis = {"answer": "Persistierte Analyse"}
    store.save_analysis(investigation_id, saved_analysis)
    store.update_pipeline(
        investigation_id,
        analysis_status="completed",
        review_status="running",
    )

    store.recover_interrupted_pipeline()
    assert store.get_pipeline(investigation_id)["review_status"] == "open"

    store.fail(investigation_id, "temporary reviewer failure")
    store.update_pipeline(
        investigation_id,
        review_status="failed",
        error="temporary reviewer failure",
    )
    assert store.retry_failed_pipeline() == 1

    record = store.get(investigation_id)
    assert record["status"] == "running"
    assert record["analysis"] == saved_analysis
    assert store.get_pipeline(investigation_id)["review_status"] == "open"


def test_reading_empty_store_does_not_create_database(tmp_path) -> None:
    path = tmp_path / "investigations.sqlite3"
    store = InvestigationStore(path)

    assert store.get("missing") is None
    assert store.list_for_day(DAY) == []
    assert not path.exists()


def test_invalid_analyst_response_is_persisted_as_failed(tmp_path) -> None:
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    service = DailyInvestigationService(
        tmp_path / "data",
        tmp_path / "reports",
        store,
        client=FakeModelClient(["not JSON"]),
        config=_settings(),
        evidence_loader=lambda _day: _evidence(),
    )

    with pytest.raises(InvestigationFailed, match="Analyst response was invalid"):
        service.run(DAY, "Was fällt auf?")

    failed = store.list_for_day(DAY)[0]
    assert failed["status"] == "failed"
    assert "AnalystResult" in failed["error"]


@pytest.mark.parametrize(
    ("response", "diagnostic"),
    [
        ('{"verdict":', "invalid JSON at line 1"),
        ('{"verdict":"unknown"}', "verdict: literal_error"),
    ],
)
def test_invalid_reviewer_response_reports_diagnostic_and_blocks_pipeline(
    tmp_path, response, diagnostic
) -> None:
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    client = FakeModelClient([_model_responses()[0], response, response])
    service = DailyInvestigationService(
        tmp_path / "data",
        tmp_path / "reports",
        store,
        client=client,
        config=_settings(),
        evidence_loader=lambda _day: _evidence(),
    )
    job = service.enqueue(DAY, "Tagesprüfung")
    assert service.process_pipeline_stage(job["id"]) == "review_open"
    assert service.process_pipeline_stage(job["id"]) == "failed"
    assert diagnostic in store.get_pipeline(job["id"])["error"]
    assert store.get(job["id"])["analysis"] is not None
    assert client.models == ["llama_analyze", "llama_review", "llama_review"]


def test_reviewer_retries_invalid_counterarguments_without_repeating_analysis(
    tmp_path,
) -> None:
    store = InvestigationStore(tmp_path / "investigations.sqlite3")
    invalid = json.loads(_model_responses()[1])
    invalid["counterarguments"] = [{"claim": "Einwände als Objekt"}]
    client = FakeModelClient(
        [_model_responses()[0], json.dumps(invalid), _model_responses()[1]]
    )
    service = DailyInvestigationService(
        tmp_path / "data",
        tmp_path / "reports",
        store,
        client=client,
        config=_settings(),
        evidence_loader=lambda _day: _evidence(),
    )
    job = service.enqueue(DAY, "Tagesprüfung")

    assert service.process_pipeline_stage(job["id"]) == "review_open"
    assert service.process_pipeline_stage(job["id"]) == "completed"
    assert client.models == ["llama_analyze", "llama_review", "llama_review"]
    assert "counterarguments.0: string_type" in client.prompts[2]
    assert "Arrays aus Zeichenketten" in client.prompts[2]
    assert store.get(job["id"])["review"]["verdict"] == "partially_supported"


def test_unknown_evidence_references_are_flagged_in_review_result(tmp_path) -> None:
    analyst_payload = json.loads(_model_responses()[0])
    analyst_payload["hypotheses"][0]["evidence_refs"].append(
        "sensor:not-in-the-registry"
    )
    client = FakeModelClient(
        [json.dumps(analyst_payload), _model_responses()[1]]
    )
    service = DailyInvestigationService(
        tmp_path / "data",
        tmp_path / "reports",
        InvestigationStore(tmp_path / "investigations.sqlite3"),
        client=client,
        config=_settings(),
        evidence_loader=lambda _day: _evidence(),
    )

    record = service.run(DAY, "Was fällt auf?")

    assert record["review"]["unknown_evidence_refs"] == [
        "sensor:not-in-the-registry"
    ]


def test_daily_evidence_rejects_archives_with_unregistered_sensor_rows(
    tmp_path, monkeypatch
) -> None:
    registry_path = tmp_path / "registry.yaml"
    registry_path.write_text(
        yaml.safe_dump(
            {
                "rooms": {
                    "Bad": {
                        "temperature": {
                            "entity_id": "sensor.room.temperature",
                            "sensor_type": "numeric",
                            "role": "temperature",
                            "analysis_domains": ["room_climate"],
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    registry = load_registry(registry_path)
    data_dir = tmp_path / "data" / DAY.isoformat()
    reports_dir = tmp_path / "reports" / DAY.isoformat()
    data_dir.mkdir(parents=True)
    reports_dir.mkdir(parents=True)
    (reports_dir / "daily_features.json").write_text(
        json.dumps({"date": DAY.isoformat(), "entities": []}),
        encoding="utf-8",
    )
    (reports_dir / "data_quality_report.json").write_text("{}", encoding="utf-8")
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "_time": datetime(2026, 10, 24, 5, tzinfo=timezone.utc),
                    "entity_id": "sensor.room.temperature",
                    "value_type": "float",
                    "value_float": 20.5,
                    "status": "measured",
                },
                {
                    "_time": datetime(2026, 10, 24, 5, tzinfo=timezone.utc),
                    "entity_id": "sensor.unregistered",
                    "value_type": "float",
                    "value_float": 999.0,
                    "status": "measured",
                },
            ]
        ),
        data_dir / "normalized_day.parquet",
    )
    monkeypatch.setattr(
        data_tools,
        "evaluate_quality_report",
        lambda *_args, **_kwargs: SimpleNamespace(
            status="ready",
            data_quality_score=95.0,
            missing_percentage=1.0,
            reasons=[],
        ),
    )

    with pytest.raises(DailyEvidenceUnavailable, match="absent from the current registry"):
        data_tools.build_daily_evidence(
            DAY,
            tmp_path / "data",
            tmp_path / "reports",
            registry=registry,
        )


def test_daily_evidence_rejects_non_ready_quality_gate(tmp_path, monkeypatch) -> None:
    day_data = tmp_path / "data" / DAY.isoformat()
    day_reports = tmp_path / "reports" / DAY.isoformat()
    day_data.mkdir(parents=True)
    day_reports.mkdir(parents=True)
    (day_reports / "daily_features.json").write_text(
        json.dumps({"date": DAY.isoformat(), "entities": []}),
        encoding="utf-8",
    )
    (day_reports / "data_quality_report.json").write_text("{}", encoding="utf-8")
    pq.write_table(pa.table({"entity_id": pa.array([], type=pa.string())}), day_data / "normalized_day.parquet")
    monkeypatch.setattr(
        data_tools,
        "evaluate_quality_report",
        lambda *_args, **_kwargs: SimpleNamespace(
            status="skipped_low_quality",
            data_quality_score=20.0,
            missing_percentage=80.0,
            reasons=["too many missing samples"],
        ),
    )

    with pytest.raises(DailyEvidenceUnavailable, match="too many missing samples"):
        data_tools.build_daily_evidence(
            DAY, tmp_path / "data", tmp_path / "reports"
        )
