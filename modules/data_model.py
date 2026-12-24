"""Shared time-grid and provenance definitions for persisted sensor data."""

import json
import tomllib
from typing import Any

from config.paths import config_path

INTERVAL_MINUTES = 15
PROVENANCE_STATES = ("measured", "missing", "interpolated")


def load_mathematics_config() -> dict[str, Any]:
	with config_path("mathematics.toml").open("rb") as config_file:
		return tomllib.load(config_file)


def parquet_analysis_metadata(timezone_name: str) -> dict[bytes, bytes]:
	metadata = {
		"interval_minutes": INTERVAL_MINUTES,
		"timezone": timezone_name,
		"analysis_config": load_mathematics_config(),
	}
	return {b"home_energy_ai": json.dumps(metadata, separators=(",", ":")).encode()}


def pv_night_max_watts() -> float:
	return float(load_mathematics_config().get("interpolation", {}).get("pv_night_max_watts", 20.0))