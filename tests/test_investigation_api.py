from datetime import date

from httpx import ASGITransport, AsyncClient
import pytest

from modules.visualization.app import create_app


class FakeInvestigationService:
    def __init__(self) -> None:
        self.created: list[tuple[date, str]] = []

    def enqueue(self, target_date: date, question: str) -> dict[str, object]:
        self.created.append((target_date, question))
        return {
            "id": "investigation-1",
            "target_date": target_date.isoformat(),
            "question": question,
            "status": "queued",
            "data_status": "ready",
            "analysis_status": "open",
            "review_status": "open",
        }

    def list_for_day(self, target_date: date, limit: int = 20) -> list[dict[str, object]]:
        return []

    def get(self, investigation_id: str) -> dict[str, object] | None:
        return None


def _app(service: FakeInvestigationService):
    return create_app(
        data_root="data",
        reports_root="reports",
        today_provider=lambda: date(2026, 10, 25),
        write_allowed_cidrs="192.168.10.0/24",
        investigation_service=service,
    )


@pytest.mark.anyio
async def test_daily_investigation_write_is_limited_to_configured_subnet() -> None:
    service = FakeInvestigationService()
    app = _app(service)
    payload = {
        "target_date": "2026-10-24",
        "question": "Was fällt bei der Heizung auf?",
    }

    async with AsyncClient(
        transport=ASGITransport(app=app, client=("192.168.10.50", 1234)),
        base_url="http://test",
    ) as client:
        allowed = await client.post("/api/investigations", json=payload)

    async with AsyncClient(
        transport=ASGITransport(app=app, client=("192.168.11.50", 1234)),
        base_url="http://test",
    ) as client:
        denied = await client.post("/api/investigations", json=payload)

    assert allowed.status_code == 202
    assert allowed.json()["id"] == "investigation-1"
    assert allowed.json()["analysis_status"] == "open"
    assert denied.status_code == 403
    assert service.created == [(date(2026, 10, 24), payload["question"])]


def test_invalid_write_network_configuration_fails_at_startup() -> None:
    with pytest.raises(ValueError, match="WRITE_ALLOWED_CIDRS"):
        create_app(write_allowed_cidrs="not-a-network")


@pytest.mark.anyio
async def test_pipeline_status_endpoint_exposes_persisted_stage_flags(tmp_path) -> None:
    app = create_app(
        data_root=tmp_path / "data",
        reports_root=tmp_path / "reports",
        today_provider=lambda: date(2026, 10, 25),
        investigation_service=FakeInvestigationService(),
    )
    app.state.investigation_store.create_pipeline(
        date(2026, 10, 24),
        "Tagesprüfung",
        "analyst",
        "reviewer",
        {},
    )

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get(
            "/api/investigation-pipeline",
            params={"start_date": "2026-10-24", "end_date": "2026-10-24"},
        )

    assert response.status_code == 200
    job = response.json()["jobs"][0]
    assert job["data_status"] == "ready"
    assert job["analysis_status"] == "open"
    assert job["review_status"] == "open"
    assert job["hypothesis_count"] == 0
