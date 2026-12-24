#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="${BASH_SOURCE[0]}"
if [[ "$SCRIPT_PATH" != /* ]]; then
  SCRIPT_PATH="$PWD/$SCRIPT_PATH"
fi
SCRIPT_DIR="${SCRIPT_PATH%/*}"
PROJECT_DIR="${SCRIPT_DIR%/*}"
PROJECT_DIR="$(cd "$PROJECT_DIR" && pwd)"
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
exec "$PYTHON" -m modules.visualization.serve
