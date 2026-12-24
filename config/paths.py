"""Resolve the selected installation's configuration directory."""

from pathlib import Path

from config.settings import settings


def config_path(name: str) -> Path:
    directory = Path(settings.config_dir)
    if not directory.is_absolute():
        directory = Path(__file__).resolve().parents[1] / directory
    return directory / name
