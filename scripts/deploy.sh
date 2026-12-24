#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="${BASH_SOURCE[0]}"
if [[ "$SCRIPT_PATH" != /* ]]; then
  SCRIPT_PATH="$PWD/$SCRIPT_PATH"
fi
SCRIPT_DIR="${SCRIPT_PATH%/*}"
PROJECT_DIR="${SCRIPT_DIR%/*}"
PROJECT_DIR="$(cd "$PROJECT_DIR" && pwd)"
DAY="${1:-}"
IMAGE="${HOME_ENERGY_AI_IMAGE:-home-energy-ai:local}"
ENV_FILE="${HOME_ENERGY_AI_ENV_FILE:-$PROJECT_DIR/.env}"

if [[ ! "$DAY" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
  printf 'Usage: %s YYYY-MM-DD\n' "$0" >&2
  exit 2
fi

if [[ ! -f "$ENV_FILE" ]]; then
  printf 'Environment file not found: %s\n' "$ENV_FILE" >&2
  printf 'Copy .env.example to .env and set the InfluxDB values first.\n' >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  printf 'Docker CLI is required for deployment.\n' >&2
  exit 1
fi

mkdir -p "$PROJECT_DIR/data" "$PROJECT_DIR/reports"
config_mount=()
if [[ -d "$PROJECT_DIR/config/local" ]]; then
  config_mount=(--mount "type=bind,source=$PROJECT_DIR/config/local,target=/app/config/local,readonly")
fi
docker build --tag "$IMAGE" "$PROJECT_DIR"
docker run --rm \
  --user "$(id -u):$(id -g)" \
  --env-file "$ENV_FILE" \
  --mount "type=bind,source=$PROJECT_DIR/data,target=/app/data" \
  --mount "type=bind,source=$PROJECT_DIR/reports,target=/app/reports" \
  "${config_mount[@]}" \
  "$IMAGE" "$DAY"