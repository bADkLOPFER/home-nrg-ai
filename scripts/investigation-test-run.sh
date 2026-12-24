#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="${BASH_SOURCE[0]}"
if [[ "$SCRIPT_PATH" != /* ]]; then
  SCRIPT_PATH="$PWD/$SCRIPT_PATH"
fi
SCRIPT_DIR="${SCRIPT_PATH%/*}"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

if [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  PYTHON="$PROJECT_DIR/.venv/bin/python"
else
  PYTHON="${PYTHON:-python3}"
fi

DATA_DIR="$("$PYTHON" -c 'from pathlib import Path; from config.settings import settings; p=Path(settings.data_dir); print(p if p.is_absolute() else Path.cwd()/p)')"
REVIEWER_MODEL="$("$PYTHON" -c 'from config.settings import settings; print(settings.llama_review_model)')"
PID_FILE="$DATA_DIR/investigation-worker.pid"
LOG_FILE="$DATA_DIR/investigation-worker.log"
DATABASE_FILE="$DATA_DIR/investigations.sqlite3"
mkdir -p "$DATA_DIR"

worker_matches_pid() {
  local pid="$1"
  [[ -r "/proc/$pid/cmdline" ]] || return 1
  grep -azq -- "modules.investigation.worker" "/proc/$pid/cmdline"
}

read_worker_pid() {
  [[ -f "$PID_FILE" ]] || return 1
  local pid
  IFS= read -r pid < "$PID_FILE"
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  printf '%s\n' "$pid"
}

action="${1:-start}"
if [[ "$#" -gt 0 && "$1" != "start" && "$1" != "stop" && "$1" != "status" ]]; then
  action="start"
else
  shift || true
fi

case "$action" in
  start)
    positionals=()
    retry_args=()
    for argument in "$@"; do
      if [[ "$argument" == "--retry-failed" ]]; then
        retry_args+=(--retry-failed)
      else
        positionals+=("$argument")
      fi
    done
    if [[ "${#positionals[@]}" -gt 2 ]]; then
      echo "Usage: $0 start [FROM_DATE] [THROUGH_DATE] [--retry-failed]" >&2
      exit 2
    fi
    from_date="${positionals[0]:-2026-12-01}"
    through_date="${positionals[1]:-2026-12-21}"
    if pid="$(read_worker_pid)" && kill -0 "$pid" 2>/dev/null \
      && worker_matches_pid "$pid"; then
      echo "Investigation worker already running (PID $pid)."
      exit 0
    fi
    rm -f "$PID_FILE"
    LLAMA_REVIEW_GPU_OTHER_PROCESS_MAX_MB=1749 \
      nohup "$PYTHON" -m modules.investigation.worker \
      --from-date "$from_date" \
      --through-date "$through_date" \
      --database "$DATABASE_FILE" \
      --daemon "${retry_args[@]}" >> "$LOG_FILE" 2>&1 < /dev/null &
    pid="$!"
    printf '%s\n' "$pid" > "$PID_FILE"
    sleep 1
    if ! kill -0 "$pid" 2>/dev/null || ! worker_matches_pid "$pid"; then
      rm -f "$PID_FILE"
      echo "Investigation worker did not stay running; inspect $LOG_FILE." >&2
      exit 1
    fi
    echo "Investigation worker started (PID $pid)."
    echo "Log: $LOG_FILE"
    echo "Database: $DATABASE_FILE"
    echo "Reviewer: $REVIEWER_MODEL"
    ;;
  stop)
    if ! pid="$(read_worker_pid)"; then
      echo "No valid worker PID file found." >&2
      exit 1
    fi
    if ! kill -0 "$pid" 2>/dev/null || ! worker_matches_pid "$pid"; then
      echo "PID file does not identify a running investigation worker." >&2
      exit 1
    fi
    kill -TERM "$pid"
    for _ in {1..50}; do
      if ! kill -0 "$pid" 2>/dev/null; then
        rm -f "$PID_FILE"
        echo "Investigation worker stopped."
        exit 0
      fi
      sleep 0.1
    done
    echo "Worker did not stop within five seconds; PID file retained." >&2
    exit 1
    ;;
  status)
    if pid="$(read_worker_pid)" && kill -0 "$pid" 2>/dev/null \
      && worker_matches_pid "$pid"; then
      echo "Investigation worker running (PID $pid)."
      echo "Log: $LOG_FILE"
    else
      echo "Investigation worker is not running."
      exit 1
    fi
    ;;
esac
