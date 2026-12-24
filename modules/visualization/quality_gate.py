"""Daily artifact quality gate and persistent visualization status memory."""

import argparse
from datetime import date, datetime, timedelta, timezone
import json
import logging
from pathlib import Path
from typing import Any, Literal, Mapping
import sys

from pydantic import BaseModel, ConfigDict

from config.settings import settings
from modules.entity_registry import get_all_sensor_metadata

logger = logging.getLogger(__name__)


class DailyQualityStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: date
    status: Literal["ready", "skipped_low_quality", "unavailable"]
    analysis_status: Literal[
        "pending",
        "analysis_success",
        "analysis_fallback",
        "analysis_insufficient_data",
        "analysis_incomplete_week",
        "skipped_low_quality",
    ]
    data_quality_score: float | None
    missing_percentage: float | None
    missing_count: int | None
    expected_records: int | None
    missing_by_sensor: list[dict[str, Any]]
    noncritical_missing_by_sensor: list[dict[str, Any]]
    reasons: list[str]
    checked_at: datetime


def evaluate_quality_report(
    report: Mapping[str, Any],
    report_date: date,
    min_quality_score: float = settings.visualization_min_quality_score,
    max_missing_percentage: float = settings.visualization_max_missing_percentage,
    analysis_exists: bool = False,
    existing_analysis_status: Literal[
        "analysis_success",
        "analysis_fallback",
        "analysis_insufficient_data",
        "analysis_incomplete_week",
    ] | None = None,
) -> DailyQualityStatus:
    if not 0 <= min_quality_score <= 100:
        raise ValueError("min_quality_score must be between 0 and 100")
    if not 0 <= max_missing_percentage <= 100:
        raise ValueError("max_missing_percentage must be between 0 and 100")

    sensors = report.get("sensors", [])
    registry_quality_flags = {
        sensor.entity_id: sensor.quality_required
        for sensor in get_all_sensor_metadata()
    }

    def quality_required(sensor: Mapping[str, Any]) -> bool:
        configured_value = sensor.get("quality_required")
        if configured_value is not None:
            return bool(configured_value)
        return registry_quality_flags.get(str(sensor.get("sensor", "")), True)

    applicable = [
        sensor
        for sensor in sensors
        if sensor.get("expected_records") is not None
        and isinstance(sensor.get("expected_records"), int)
        and sensor["expected_records"] > 0
    ]
    critical_sensors = [
        sensor for sensor in applicable if quality_required(sensor)
    ]
    noncritical_sensors = [
        sensor for sensor in applicable if not quality_required(sensor)
    ]

    def missing_details(sensor_items: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
        details = []
        for sensor in sensor_items:
            missing = int(sensor.get("missing_count") or 0)
            if missing <= 0:
                continue
            expected = int(sensor["expected_records"])
            details.append(
                {
                    "artifact": "normalized_day.parquet",
                    "entity_type": sensor.get("entity_type"),
                    "entity_name": sensor.get("entity_name"),
                    "sensor": sensor.get("sensor_name") or sensor.get("sensor"),
                    "missing_count": missing,
                    "expected_records": expected,
                    "missing_percentage": round(100 * missing / expected, 2),
                    "quality_required": quality_required(sensor),
                }
            )
        return details

    critical_missing = missing_details(critical_sensors)
    noncritical_missing = missing_details(noncritical_sensors)
    expected_records = sum(sensor["expected_records"] for sensor in critical_sensors)
    if not critical_sensors or expected_records == 0:
        return DailyQualityStatus(
            date=report_date,
            status="unavailable",
            analysis_status="skipped_low_quality",
            data_quality_score=None,
            missing_percentage=None,
            missing_count=None,
            expected_records=None,
            missing_by_sensor=critical_missing,
            noncritical_missing_by_sensor=noncritical_missing,
            reasons=["No cadence-based sensor quality data is available."],
            checked_at=datetime.now(timezone.utc),
        )

    missing_count = sum(int(sensor.get("missing_count") or 0) for sensor in critical_sensors)
    quality_score = sum(
        float(sensor.get("quality_score") or 0) * sensor["expected_records"]
        for sensor in critical_sensors
    ) / expected_records
    missing_percentage = 100 * missing_count / expected_records
    reasons = []
    if quality_score < min_quality_score:
        reasons.append(
            f"Quality score {quality_score:.2f} is below threshold {min_quality_score:.2f}."
        )
    if missing_percentage > max_missing_percentage:
        reasons.append(
            f"Missing rate {missing_percentage:.2f}% exceeds threshold "
            f"{max_missing_percentage:.2f}%."
        )
        for detail in critical_missing:
            reasons.append(
                f"{detail['artifact']}: {detail['sensor']} "
                f"({detail['entity_type']}/{detail['entity_name']}) is missing "
                f"{detail['missing_count']} of {detail['expected_records']} values "
                f"({detail['missing_percentage']:.2f}%)."
            )

    skipped = bool(reasons)
    return DailyQualityStatus(
        date=report_date,
        status="skipped_low_quality" if skipped else "ready",
        analysis_status=(
            "skipped_low_quality"
            if skipped
            else existing_analysis_status
            or ("analysis_success" if analysis_exists else "pending")
        ),
        data_quality_score=round(quality_score, 2),
        missing_percentage=round(missing_percentage, 2),
        missing_count=missing_count,
        expected_records=expected_records,
        missing_by_sensor=critical_missing,
        noncritical_missing_by_sensor=noncritical_missing,
        reasons=reasons,
        checked_at=datetime.now(timezone.utc),
    )


def load_daily_quality_report(
    reports_root: str | Path, report_date: date
) -> dict[str, Any] | None:
    path = Path(reports_root) / report_date.isoformat() / "data_quality_report.json"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as report_file:
        return json.load(report_file)


def persist_daily_status(
    reports_root: str | Path, status: DailyQualityStatus
) -> Path:
    status_path = (
        Path(reports_root) / status.date.isoformat() / "visualization_status.json"
    )
    status_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = status_path.with_suffix(".json.tmp")
    with temporary_path.open("w", encoding="utf-8") as status_file:
        json.dump(
            status.model_dump(mode="json"),
            status_file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        status_file.write("\n")
    temporary_path.replace(status_path)
    return status_path


def evaluate_daily_artifacts(
    reports_root: str | Path,
    report_date: date,
    *,
    min_quality_score: float = settings.visualization_min_quality_score,
    max_missing_percentage: float = settings.visualization_max_missing_percentage,
    analysis_exists: bool = False,
    existing_analysis_status: Literal[
        "analysis_success",
        "analysis_fallback",
        "analysis_insufficient_data",
        "analysis_incomplete_week",
    ] | None = None,
) -> DailyQualityStatus:
    report = load_daily_quality_report(reports_root, report_date)
    if report is None:
        status = DailyQualityStatus(
            date=report_date,
            status="unavailable",
            analysis_status="skipped_low_quality",
            data_quality_score=None,
            missing_percentage=None,
            missing_count=None,
            expected_records=None,
            missing_by_sensor=[],
            noncritical_missing_by_sensor=[],
            reasons=["Daily data_quality_report.json is missing."],
            checked_at=datetime.now(timezone.utc),
        )
    else:
        status = evaluate_quality_report(
            report,
            report_date,
            min_quality_score=min_quality_score,
            max_missing_percentage=max_missing_percentage,
            analysis_exists=analysis_exists,
            existing_analysis_status=existing_analysis_status,
        )
    persist_daily_status(reports_root, status)
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", required=True, type=date.fromisoformat)
    parser.add_argument("--reports-root", default=settings.reports_dir)
    args = parser.parse_args(argv)
    reports_root = Path(args.reports_root)
    daily_report = reports_root / "daily" / f"{args.day.isoformat()}.md"
    daily_json_report = reports_root / f"daily_report_{args.day.isoformat()}.json"
    week_end = args.day + timedelta(days=6 - args.day.weekday())
    weekly_features_path = (
        reports_root / week_end.isoformat() / "weekly_features.json"
    )
    week_start = week_end - timedelta(days=6)
    if weekly_features_path.is_file():
        try:
            with weekly_features_path.open(encoding="utf-8") as features_file:
                week_start = date.fromisoformat(
                    json.load(features_file).get("period", {}).get(
                        "start_date", week_start.isoformat()
                    )
                )
        except (OSError, ValueError, json.JSONDecodeError):
            logger.warning("Ignoring unreadable weekly features: %s", weekly_features_path)
    weekly_report = (
        reports_root
        / f"weekly_report_{week_start.isoformat()}_bis_{week_end.isoformat()}.json"
    )
    analysis_exists = daily_report.is_file()
    existing_analysis_status: Literal[
        "analysis_success",
        "analysis_fallback",
        "analysis_insufficient_data",
        "analysis_incomplete_week",
    ] | None = (
        "analysis_success" if daily_report.is_file() else None
    )
    if daily_json_report.is_file():
        try:
            daily_status = json.loads(
                daily_json_report.read_text(encoding="utf-8")
            ).get("status")
            if daily_status == "success":
                existing_analysis_status = "analysis_success"
            elif daily_status == "fallback":
                existing_analysis_status = "analysis_fallback"
            analysis_exists = analysis_exists or daily_status in {"success", "fallback"}
        except (OSError, json.JSONDecodeError):
            logger.warning("Ignoring unreadable daily report status: %s", daily_json_report)
    if weekly_report.is_file():
        try:
            with weekly_report.open(encoding="utf-8") as report_file:
                report_status = json.load(report_file).get("status")
                if report_status == "success":
                    existing_analysis_status = "analysis_success"
                elif report_status == "fallback":
                    existing_analysis_status = "analysis_fallback"
                elif report_status == "insufficient_data":
                    existing_analysis_status = "analysis_incomplete_week"
                analysis_exists = analysis_exists or report_status in {
                    "success",
                    "fallback",
                    "insufficient_data",
                }
        except (OSError, json.JSONDecodeError):
            logger.warning("Ignoring unreadable weekly report status: %s", weekly_report)
    status = evaluate_daily_artifacts(
        reports_root,
        args.day,
        analysis_exists=analysis_exists,
        existing_analysis_status=existing_analysis_status,
    )
    if status.status == "ready":
        print(f"Data quality accepted for {args.day}: {status.data_quality_score}")
        return 0
    print(
        f"Analysis skipped for {args.day}: "
        + "; ".join(status.reasons)
        + f" Status saved to {reports_root / args.day.isoformat() / 'visualization_status.json'}",
        file=sys.stderr,
    )
    return 3


if __name__ == "__main__":
    raise SystemExit(main())