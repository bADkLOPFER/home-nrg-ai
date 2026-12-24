#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="${BASH_SOURCE[0]}"
if [[ "$SCRIPT_PATH" != /* ]]; then
  SCRIPT_PATH="$PWD/$SCRIPT_PATH"
fi
PROJECT_DIR="${SCRIPT_PATH%/*}"
PROJECT_DIR="$(cd "$PROJECT_DIR" && pwd)"
DAY="${1:-}"

if [[ -f "$PROJECT_DIR/.env" ]]; then
  set -a
  source "$PROJECT_DIR/.env"
  set +a
fi

if [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  PYTHON="$PROJECT_DIR/.venv/bin/python"
else
  PYTHON="${PYTHON:-python3}"
fi

cd "$PROJECT_DIR"

TIMEZONE="${TIMEZONE:-Europe/Berlin}"
if [[ -z "$DAY" ]]; then
  DAY="$($PYTHON -c 'import sys; from datetime import datetime, timedelta; from zoneinfo import ZoneInfo; print((datetime.now(ZoneInfo(sys.argv[1])).date() - timedelta(days=1)).isoformat())' "$TIMEZONE")"
fi

if [[ ! "$DAY" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] \
  || ! "$PYTHON" -c 'from datetime import date; import sys; date.fromisoformat(sys.argv[1])' "$DAY"; then
  printf 'Usage: %s [YYYY-MM-DD]\n' "$0" >&2
  exit 2
fi

DATA_ROOT="${DATA_DIR:-data}"
REPORTS_ROOT="${REPORTS_DIR:-reports}"
if [[ "$DATA_ROOT" = /* ]]; then
  DATA_PATH="$DATA_ROOT"
else
  DATA_PATH="$PROJECT_DIR/$DATA_ROOT"
fi
if [[ "$REPORTS_ROOT" = /* ]]; then
  REPORTS_PATH="$REPORTS_ROOT"
else
  REPORTS_PATH="$PROJECT_DIR/$REPORTS_ROOT"
fi

DAY_DATA_DIR="$DATA_PATH/$DAY"
DAY_REPORT_DIR="$REPORTS_PATH/$DAY"
RAW_DAY="$DAY_DATA_DIR/raw_day.parquet"
NORMALIZED_DAY="$DAY_DATA_DIR/normalized_day.parquet"
DAILY_FEATURES="$DAY_REPORT_DIR/daily_features.json"
WEEK_END="$($PYTHON -c 'from datetime import date, timedelta; import sys; day = date.fromisoformat(sys.argv[1]); print((day + timedelta(days=6-day.weekday())).isoformat())' "$DAY")"
WEEKLY_FEATURES="$REPORTS_PATH/$WEEK_END/weekly_features.json"

"$PYTHON" -c 'from pathlib import Path; import sys; [Path(path).mkdir(parents=True, exist_ok=True) for path in sys.argv[1:]]' "$DATA_PATH" "$REPORTS_PATH"

if [[ -f "$RAW_DAY" && -f "$NORMALIZED_DAY" ]]; then
  printf 'Using archived day data: %s\n' "$DAY_DATA_DIR"
elif [[ -e "$DAY_DATA_DIR" ]]; then
  printf 'Incomplete day archive exists; refusing to replace it: %s\n' "$DAY_DATA_DIR" >&2
  exit 1
else
  required_variables=(INFLUX_URL INFLUX_TOKEN INFLUX_ORG INFLUX_BUCKET)
  missing_variables=()
  for variable in "${required_variables[@]}"; do
    if [[ -z "${!variable:-}" || "${!variable:-}" == "replace-me" ]]; then
      missing_variables+=("$variable")
    fi
  done

  if (( ${#missing_variables[@]} > 0 )); then
    printf 'Missing required environment variables: %s\n' "${missing_variables[*]}" >&2
    printf 'Set them in %s/.env or export them in the shell.\n' "$PROJECT_DIR" >&2
    exit 1
  fi

  "$PYTHON" -m modules.pull_data --day "$DAY"
fi

"$PYTHON" -m modules.mathematics \
  --day "$DAY" \
  --data-root "$DATA_PATH" \
  --reports-root "$REPORTS_PATH"

"$PYTHON" -m modules.weekly_aggregation.aggregation \
  --end-date "$WEEK_END" \
  --features-root "$REPORTS_PATH" \
  --normalized-root "$DATA_PATH" \
  --quality-root "$REPORTS_PATH"

if "$PYTHON" -m modules.visualization.quality_gate \
  --day "$DAY" \
  --reports-root "$REPORTS_PATH"; then
  "$PYTHON" -m modules.interpretation.interpretation \
    --daily-features "$DAILY_FEATURES"
  "$PYTHON" -m modules.interpretation.interpretation \
    --room-response-features "$DAILY_FEATURES"
  "$PYTHON" -m modules.interpretation.interpretation \
    --weekly-features "$WEEKLY_FEATURES"
  "$PYTHON" -m modules.visualization.quality_gate \
    --day "$DAY" \
    --reports-root "$REPORTS_PATH"
else
  result=$?
  if [[ "$result" -ne 3 ]]; then
    exit "$result"
  fi
fi