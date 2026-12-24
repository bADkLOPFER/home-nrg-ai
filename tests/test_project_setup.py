import sys
import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_python_meets_project_minimum() -> None:
    assert sys.version_info >= (3, 13)


@pytest.mark.parametrize("private_config_exists", [True, False])
def test_deploy_mounts_private_config_only_when_present(
    tmp_path, private_config_exists
) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(Path(__file__).resolve().parents[1] / "scripts" / "deploy.sh", scripts)
    if private_config_exists:
        (tmp_path / "config" / "local").mkdir(parents=True)
    env_file = tmp_path / "deployment.env"
    env_file.write_text("", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> "$CAPTURE"\n', encoding="utf-8")
    docker.chmod(0o755)
    capture = tmp_path / "docker-arguments"
    environment = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME_ENERGY_AI_ENV_FILE": str(env_file),
        "CAPTURE": str(capture),
    }

    subprocess.run(
        ["bash", str(scripts / "deploy.sh"), "2026-01-15"],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    mount = f"type=bind,source={tmp_path}/config/local,target=/app/config/local,readonly"
    assert (mount in capture.read_text(encoding="utf-8").splitlines()) is private_config_exists