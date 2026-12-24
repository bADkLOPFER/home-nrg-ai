"""Environment-backed settings; secrets are supplied through the environment."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    influx_url: str = os.getenv("INFLUX_URL", "")
    influx_token: str = os.getenv("INFLUX_TOKEN", "")
    influx_org: str = os.getenv("INFLUX_ORG", "")
    influx_bucket: str = os.getenv("INFLUX_BUCKET", "")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    config_dir: str = os.getenv("HOME_ENERGY_CONFIG_DIR", "config/local")
    data_dir: str = os.getenv("DATA_DIR", "data")
    reports_dir: str = os.getenv("REPORTS_DIR", "reports")
    llama_server_url: str = os.getenv(
        "LLAMA_SERVER_URL", "http://localhost:8080/v1/chat/completions"
    )
    llama_model: str = os.getenv(
        "LLAMA_MODEL", "unsloth/Qwen3.6-35B-A3B-GGUF"
    )
    llama_analyze_model: str = os.getenv("LLAMA_ANALYZE_MODEL", "llama_analyze")
    llama_review_model: str = os.getenv(
        "LLAMA_REVIEW_MODEL", "cascade-heavy"
    )
    llama_review_response_format: str = os.getenv(
        "LLAMA_REVIEW_RESPONSE_FORMAT", "text"
    )
    llama_gpu_index: int = int(os.getenv("LLAMA_GPU_INDEX", "0"))
    llama_gpu_other_process_max_mb: int = int(
        os.getenv("LLAMA_GPU_OTHER_PROCESS_MAX_MB", "350")
    )
    llama_review_gpu_other_process_max_mb: int | None = (
        int(os.getenv("LLAMA_REVIEW_GPU_OTHER_PROCESS_MAX_MB"))
        if os.getenv("LLAMA_REVIEW_GPU_OTHER_PROCESS_MAX_MB") is not None
        else None
    )
    llama_connect_timeout_seconds: float = float(
        os.getenv("LLAMA_CONNECT_TIMEOUT_SECONDS", "5")
    )
    llama_read_timeout_seconds: float = float(
        os.getenv("LLAMA_READ_TIMEOUT_SECONDS", "300")
    )
    llama_review_read_timeout_seconds: float | None = (
        float(os.getenv("LLAMA_REVIEW_READ_TIMEOUT_SECONDS"))
        if os.getenv("LLAMA_REVIEW_READ_TIMEOUT_SECONDS") is not None
        else None
    )
    llama_max_tokens: int = int(os.getenv("LLAMA_MAX_TOKENS", "4096"))
    visualization_min_quality_score: float = float(
        os.getenv("VISUALIZATION_MIN_QUALITY_SCORE", "70")
    )
    visualization_max_missing_percentage: float = float(
        os.getenv("VISUALIZATION_MAX_MISSING_PERCENTAGE", "20")
    )
    timezone: str = os.getenv("TIMEZONE", "Europe/Berlin")
    write_allowed_cidrs: str = os.getenv(
        "WRITE_ALLOWED_CIDRS", "127.0.0.1/32,::1/128"
    )


settings = Settings()