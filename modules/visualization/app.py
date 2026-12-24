"""Local artifact-only API and dashboard for daily and weekly energy data."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from ipaddress import IPv4Network, IPv6Network, ip_address, ip_network
import json
import logging
import math
from pathlib import Path
from threading import Lock
from typing import Any, Callable
from uuid import uuid4

import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from config.settings import settings
from modules.investigation import (
    DailyEvidenceUnavailable,
    DailyInvestigationService,
    InvestigationStore,
)
from modules.weekly_aggregation.aggregation import calendar_week_bounds
from modules.week_refresh import local_today, run_week_refresh, week_refresh_range
from modules.visualization.quality_gate import (
    DailyQualityStatus,
    evaluate_daily_artifacts,
    load_daily_quality_report,
)

RETENTION_DAYS = 365
WEB_ROOT = Path(__file__).resolve().parents[2] / "web"
logger = logging.getLogger(__name__)


class RefreshWeekRequest(BaseModel):
    week_of: date


class DailyInvestigationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_date: date
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("question must not be blank")
        return normalized


def _parse_write_allowed_networks(
    value: str,
) -> tuple[IPv4Network | IPv6Network, ...]:
    try:
        return tuple(
            ip_network(item.strip(), strict=False)
            for item in value.split(",")
            if item.strip()
        )
    except ValueError as error:
        raise ValueError("WRITE_ALLOWED_CIDRS contains an invalid network.") from error


def _require_allowed_network_request(
    request: Request,
    allowed_networks: tuple[IPv4Network | IPv6Network, ...],
) -> None:
    if request.client is None:
        raise HTTPException(
            status_code=403, detail="A trusted local network is required."
        )
    try:
        remote_address = ip_address(request.client.host.split("%", 1)[0])
    except ValueError:
        remote_address = None
    if remote_address is None or not any(
        remote_address.version == network.version and remote_address in network
        for network in allowed_networks
    ):
        raise HTTPException(
            status_code=403, detail="Request is outside the trusted write networks."
        )


def enforce_retention(requested_date: date, today: date | None = None) -> None:
    current_date = today or date.today()
    earliest_allowed = current_date - timedelta(days=RETENTION_DAYS)
    if requested_date < earliest_allowed:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Date {requested_date.isoformat()} is outside the "
                f"{RETENTION_DAYS}-day retention window. Earliest allowed date "
                f"is {earliest_allowed.isoformat()}."
            ),
        )
    if requested_date > current_date:
        raise HTTPException(
            status_code=422,
            detail=f"Future date {requested_date.isoformat()} is not available.",
        )


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as input_file:
            payload = json.load(input_file)
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=500, detail=f"Artifact is unreadable: {path.name}"
        ) from error
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=500, detail=f"Artifact must contain a JSON object: {path.name}"
        )
    return payload


def _status_for_day(
    reports_root: Path,
    day: date,
    min_quality_score: float,
    max_missing_percentage: float,
) -> DailyQualityStatus:
    daily_report = reports_root / "daily" / f"{day.isoformat()}.md"
    daily_json_report = reports_root / f"daily_report_{day.isoformat()}.json"
    daily_payload = _read_json(daily_json_report)
    week_start, week_end = calendar_week_bounds(day)
    weekly_features = _read_json(
        reports_root / week_end.isoformat() / "weekly_features.json"
    )
    period = weekly_features.get("period", {}) if weekly_features is not None else {}
    period_start = period.get("start_date", week_start.isoformat())
    period_end = period.get("end_date", week_end.isoformat())
    weekly_report = reports_root / f"weekly_report_{period_start}_bis_{period_end}.json"
    weekly_payload = _read_json(weekly_report)
    existing_analysis_status = (
        "analysis_success" if daily_report.is_file() else None
    )
    if daily_payload is not None:
        if daily_payload.get("status") == "success":
            existing_analysis_status = "analysis_success"
        elif daily_payload.get("status") == "fallback":
            existing_analysis_status = "analysis_fallback"
    if weekly_payload is not None:
        if weekly_payload.get("status") == "success":
            existing_analysis_status = "analysis_success"
        elif weekly_payload.get("status") == "fallback":
            existing_analysis_status = "analysis_fallback"
        elif weekly_payload.get("status") == "insufficient_data":
            existing_analysis_status = "analysis_incomplete_week"
    return evaluate_daily_artifacts(
        reports_root,
        day,
        min_quality_score=min_quality_score,
        max_missing_percentage=max_missing_percentage,
        analysis_exists=existing_analysis_status is not None,
        existing_analysis_status=existing_analysis_status,
    )


def _row_value(row: dict[str, Any]) -> Any:
    if row.get("status") == "missing":
        return None
    if row.get("data_type") == "event":
        return row.get("event_values") or []
    value_type = row.get("value_type")
    value_columns = {
        "int": "value_int",
        "float": "value_float",
        "bool": "value_bool",
        "string": "value_string",
    }
    value_column = value_columns.get(value_type) if isinstance(value_type, str) else None
    return row.get(value_column) if value_column else None


def _normalized_payload(table: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = table.to_pylist()
    series: dict[tuple[str, str, str], dict[str, Any]] = {}
    samples = []
    for row in rows:
        entity_key = (
            row["entity_type"],
            row["entity_name"],
            row["sensor_name"],
        )
        entry = series.setdefault(
            entity_key,
            {
                "entity_type": row["entity_type"],
                "entity_name": row["entity_name"],
                "heating_circuit": row.get("heating_circuit"),
                "sensor_name": row["sensor_name"],
                "sensor_type": row["sensor_type"],
                "sensor_role": row.get("sensor_role"),
                "points": [],
            },
        )
        value = _row_value(row)
        timestamp = row["_time"].isoformat()
        entry["points"].append(
            {"time": timestamp, "value": value, "status": row["status"]}
        )
        samples.append(
            {
                "time": timestamp,
                "entity_type": row["entity_type"],
                "entity_name": row["entity_name"],
                "sensor_name": row["sensor_name"],
                "sensor_type": row["sensor_type"],
                "sensor_role": row.get("sensor_role"),
                "status": row["status"],
                "value": value,
            }
        )
    return list(series.values()), samples


def _raw_payload(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = pq.read_table(path).to_pylist()
    result = []
    for row in rows:
        try:
            source_record = json.loads(row["source_record_json"])
        except (KeyError, json.JSONDecodeError):
            source_record = None
        value = _row_value(row)
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        result.append(
            {
                "time": row["_time"].isoformat(),
                "entity_id": row["entity_id"],
                "sensor_type": row["sensor_type"],
                "value_type": row["value_type"],
                "value": value,
                "source_record": source_record,
            }
        )
    return result


def _weekly_quality_status(
    weekly_features: dict[str, Any],
    min_quality_score: float,
    max_missing_percentage: float,
) -> tuple[str, list[str]]:
    quality = weekly_features.get("weekly_quality", {})
    score = quality.get("overall_quality_score")
    missing_percentage = quality.get("missing_percentage")
    reasons = []
    if score is None:
        reasons.append("Weekly quality score is unavailable.")
    elif score < min_quality_score:
        reasons.append(
            f"Weekly quality score {score:.2f} is below threshold "
            f"{min_quality_score:.2f}."
        )
    if missing_percentage is None:
        reasons.append("Weekly missing percentage is unavailable.")
    elif missing_percentage > max_missing_percentage:
        reasons.append(
            f"Weekly missing rate {missing_percentage:.2f}% exceeds threshold "
            f"{max_missing_percentage:.2f}%."
        )
    return ("skipped_low_quality", reasons) if reasons else ("ready", [])


def create_app(
    data_root: str | Path | None = None,
    reports_root: str | Path | None = None,
    *,
    today_provider: Callable[[], date] = local_today,
    min_quality_score: float = settings.visualization_min_quality_score,
    max_missing_percentage: float = settings.visualization_max_missing_percentage,
    write_allowed_cidrs: str = settings.write_allowed_cidrs,
    investigation_service: DailyInvestigationService | None = None,
) -> FastAPI:
    project_root = Path(__file__).resolve().parents[2]
    configured_data_root = Path(data_root or settings.data_dir)
    configured_reports_root = Path(reports_root or settings.reports_dir)
    resolved_data_root = (
        configured_data_root
        if configured_data_root.is_absolute()
        else project_root / configured_data_root
    )
    resolved_reports_root = (
        configured_reports_root
        if configured_reports_root.is_absolute()
        else project_root / configured_reports_root
    )
    allowed_write_networks = _parse_write_allowed_networks(write_allowed_cidrs)
    app = FastAPI(
        title="home-energy-ai visualization",
        version="1.0.0",
        description=(
            "Local dashboard and registry-bounded investigation API with "
            "retention and trusted-network write guards."
        ),
    )
    app.state.data_root = resolved_data_root
    app.state.reports_root = resolved_reports_root
    app.state.today_provider = today_provider
    app.state.min_quality_score = min_quality_score
    app.state.max_missing_percentage = max_missing_percentage
    app.state.write_allowed_networks = allowed_write_networks
    app.state.refresh_lock = Lock()
    app.state.refresh_jobs = {}
    app.state.active_refresh_job = None
    app.state.refresh_executor = ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="week-refresh"
    )
    app.state.investigation_store = InvestigationStore(
        resolved_data_root / "investigations.sqlite3"
    )
    app.state.investigation_service = investigation_service or DailyInvestigationService(
        resolved_data_root,
        resolved_reports_root,
        app.state.investigation_store,
    )

    def check_retention(day: date) -> None:
        enforce_retention(day, app.state.today_provider())

    def update_refresh_job(job_id: str, **updates: Any) -> None:
        with app.state.refresh_lock:
            job = app.state.refresh_jobs.get(job_id)
            if job is not None:
                job.update(updates)

    def execute_week_refresh(
        job_id: str, week_start: date, today: date, end_date: date
    ) -> None:
        try:
            update_refresh_job(
                job_id,
                status="running",
                message=f"Aktualisiere {week_start:%d.%m.%Y} bis {end_date:%d.%m.%Y} …",
            )
            run_week_refresh(
                week_start,
                today=today,
                on_progress=lambda message: update_refresh_job(
                    job_id, message=message
                ),
            )
        except Exception as error:
            logger.exception("Calendar-week refresh failed for %s", week_start)
            update_refresh_job(
                job_id,
                status="failed",
                message=f"Aktualisierung fehlgeschlagen: {error}",
            )
        else:
            update_refresh_job(
                job_id,
                status="completed",
                message=f"Woche bis {end_date:%d.%m.%Y} aktualisiert.",
            )
        finally:
            with app.state.refresh_lock:
                if app.state.active_refresh_job == job_id:
                    app.state.active_refresh_job = None

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon_svg() -> FileResponse:
        return FileResponse(WEB_ROOT / "favicon.svg", media_type="image/svg+xml")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon_ico() -> Response:
        return Response(status_code=204)

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(WEB_ROOT / "index.html", media_type="text/html")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "data_source": "local_artifacts"}

    @app.post("/api/refresh-week", status_code=202)
    def start_week_refresh(
        payload: RefreshWeekRequest, request: Request
    ) -> dict[str, Any]:
        _require_allowed_network_request(request, app.state.write_allowed_networks)
        today = app.state.today_provider()
        try:
            week_start, end_date = week_refresh_range(payload.week_of, today)
            check_retention(week_start)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        with app.state.refresh_lock:
            if app.state.active_refresh_job is not None:
                raise HTTPException(
                    status_code=409,
                    detail="A calendar-week refresh is already running.",
                )
            job_id = uuid4().hex
            job = {
                "job_id": job_id,
                "status": "queued",
                "week_start": week_start.isoformat(),
                "through_date": end_date.isoformat(),
                "message": "Refresh queued.",
            }
            app.state.refresh_jobs[job_id] = job
            app.state.active_refresh_job = job_id
            try:
                app.state.refresh_executor.submit(
                    execute_week_refresh, job_id, week_start, today, end_date
                )
            except RuntimeError as error:
                app.state.active_refresh_job = None
                app.state.refresh_jobs.pop(job_id, None)
                raise HTTPException(
                    status_code=503, detail="Refresh service is unavailable."
                ) from error
        return dict(job)

    @app.get("/api/refresh-week/{job_id}")
    def week_refresh_status(job_id: str, request: Request) -> dict[str, Any]:
        _require_allowed_network_request(request, app.state.write_allowed_networks)
        with app.state.refresh_lock:
            job = app.state.refresh_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Refresh job not found.")
            return dict(job)

    @app.post("/api/investigations", status_code=202)
    def create_daily_investigation(
        payload: DailyInvestigationRequest, request: Request
    ) -> dict[str, Any]:
        _require_allowed_network_request(request, app.state.write_allowed_networks)
        check_retention(payload.target_date)
        try:
            return app.state.investigation_service.enqueue(
                payload.target_date, payload.question
            )
        except DailyEvidenceUnavailable as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.get("/api/investigations")
    def list_daily_investigations(
        target_date: date,
        limit: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        check_retention(target_date)
        return {
            "target_date": target_date.isoformat(),
            "investigations": app.state.investigation_service.list_for_day(
                target_date, limit
            ),
        }

    @app.get("/api/investigations/{investigation_id}")
    def get_daily_investigation(investigation_id: str) -> dict[str, Any]:
        record = app.state.investigation_service.get(investigation_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Investigation not found.")
        check_retention(date.fromisoformat(record["target_date"]))
        return record

    @app.get("/api/investigation-pipeline")
    def list_investigation_pipeline(
        start_date: date | None = Query(default=None),
        end_date: date | None = Query(default=None),
        limit: int = Query(default=500, ge=1, le=1000),
    ) -> dict[str, Any]:
        current_date = app.state.today_provider()
        end = end_date or current_date
        start = start_date or end - timedelta(days=30)
        if start > end:
            raise HTTPException(
                status_code=422, detail="start_date must be on or before end_date."
            )
        check_retention(start)
        check_retention(end)
        return {
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "jobs": app.state.investigation_store.list_pipeline(start, end, limit),
        }

    @app.get("/api/investigation-pipeline/{investigation_id}")
    def get_investigation_pipeline(investigation_id: str) -> dict[str, Any]:
        job = app.state.investigation_store.get_pipeline(investigation_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Pipeline job not found.")
        check_retention(date.fromisoformat(job["target_date"]))
        return job

    @app.get("/api/history")
    def history(
        start_date: date | None = Query(default=None),
        end_date: date | None = Query(default=None),
    ) -> dict[str, Any]:
        current_date = app.state.today_provider()
        end = end_date or current_date
        start = start_date or end - timedelta(days=30)
        check_retention(start)
        check_retention(end)
        if start > end:
            raise HTTPException(status_code=422, detail="start_date must not exceed end_date")
        if (end - start).days > RETENTION_DAYS:
            raise HTTPException(
                status_code=422,
                detail=f"History range cannot exceed {RETENTION_DAYS} days.",
            )

        candidates: set[date] = set()
        for root in (app.state.data_root, app.state.reports_root):
            if not root.is_dir():
                continue
            for child in root.iterdir():
                if not child.is_dir():
                    continue
                try:
                    candidates.add(date.fromisoformat(child.name))
                except ValueError:
                    continue
        daily_archive = app.state.reports_root / "daily"
        if daily_archive.is_dir():
            for report_path in daily_archive.glob("*.md"):
                try:
                    candidates.add(date.fromisoformat(report_path.stem))
                except ValueError:
                    continue

        days = []
        for day in sorted(
            (candidate for candidate in candidates if start <= candidate <= end),
            reverse=True,
        ):
            status = _status_for_day(
                app.state.reports_root,
                day,
                app.state.min_quality_score,
                app.state.max_missing_percentage,
            )
            day_data = app.state.data_root / day.isoformat()
            day_reports = app.state.reports_root / day.isoformat()
            days.append(
                {
                    "date": day.isoformat(),
                    "analysis_status": status.analysis_status,
                    "quality_status": status.status,
                    "data_quality_score": status.data_quality_score,
                    "missing_percentage": status.missing_percentage,
                    "has_raw_data": (day_data / "raw_day.parquet").is_file(),
                    "has_normalized_data": (day_data / "normalized_day.parquet").is_file(),
                    "has_daily_features": (day_reports / "daily_features.json").is_file(),
                    "has_weekly_features": (day_reports / "weekly_features.json").is_file(),
                }
            )
        return {"start_date": start.isoformat(), "end_date": end.isoformat(), "days": days}

    @app.get("/api/day/{day}")
    def day_view(day: date) -> dict[str, Any]:
        check_retention(day)
        data_dir = app.state.data_root / day.isoformat()
        reports_dir = app.state.reports_root / day.isoformat()
        normalized_path = data_dir / "normalized_day.parquet"
        if not normalized_path.is_file():
            raise HTTPException(status_code=404, detail="normalized_day.parquet not found")

        status = _status_for_day(
            app.state.reports_root,
            day,
            app.state.min_quality_score,
            app.state.max_missing_percentage,
        )
        quality_report = load_daily_quality_report(app.state.reports_root, day)
        table = pq.read_table(normalized_path)
        series, samples = _normalized_payload(table)
        raw_records = _raw_payload(data_dir / "raw_day.parquet")
        daily_features = _read_json(reports_dir / "daily_features.json")
        daily_json_path = app.state.reports_root / f"daily_report_{day.isoformat()}.json"
        daily_json = _read_json(daily_json_path)
        room_response_json = _read_json(
            app.state.reports_root / f"room_response_report_{day.isoformat()}.json"
        )
        daily_report_path = app.state.reports_root / "daily" / f"{day.isoformat()}.md"
        daily_interpretation = None
        room_response_interpretation = None
        if status.status == "ready":
            if daily_json is not None:
                daily_interpretation = daily_json.get("ai_analysis")
            elif daily_report_path.is_file():
                daily_interpretation = daily_report_path.read_text(encoding="utf-8")
            if room_response_json is not None:
                room_response_interpretation = room_response_json.get("ai_analysis")

        return {
            "date": day.isoformat(),
            "status": status.model_dump(mode="json"),
            "warning": (
                "Unzureichende Datenbasis"
                if status.status != "ready"
                else None
            ),
            "quality_report": quality_report,
            "daily_features": daily_features,
            "series": series,
            "normalized_samples": samples,
            "raw_records": raw_records,
            "interpretation": daily_interpretation,
            "room_response_interpretation": room_response_interpretation,
        }

    @app.get("/api/week/{selected_date}")
    def week_view(selected_date: date) -> dict[str, Any]:
        start_date, end_date = calendar_week_bounds(selected_date)
        check_retention(start_date)
        check_retention(selected_date)
        week_dir = app.state.reports_root / end_date.isoformat()
        features_path = week_dir / "weekly_features.json"
        weekly_features = _read_json(features_path)
        if weekly_features is None:
            raise HTTPException(status_code=404, detail="weekly_features.json not found")

        quality_status, reasons = _weekly_quality_status(
            weekly_features,
            app.state.min_quality_score,
            app.state.max_missing_percentage,
        )
        period_start = weekly_features.get("period", {}).get(
            "start_date", start_date.isoformat()
        )
        period_end = weekly_features.get("period", {}).get(
            "end_date", end_date.isoformat()
        )
        report_path = app.state.reports_root / (
            f"weekly_report_{period_start}_bis_{period_end}.json"
        )
        if not report_path.is_file():
            legacy_report = (
                app.state.reports_root
                / f"weekly_report_{selected_date.isoformat()}.json"
            )
            if legacy_report.is_file():
                report_path = legacy_report
        weekly_report = _read_json(report_path)
        if quality_status != "ready":
            weekly_report = None
        return {
            "period": weekly_features.get("period"),
            "status": quality_status,
            "warning": "Unzureichende Datenbasis" if reasons else None,
            "reasons": reasons,
            "weekly_quality": weekly_features.get("weekly_quality", {}),
            "entities": weekly_features.get("entities", []),
            "system_summary": weekly_features.get("system_summary", {}),
            "interpretation": weekly_report,
        }

    return app


app = create_app()