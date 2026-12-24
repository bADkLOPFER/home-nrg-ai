"""Fail-closed VRAM guard for AI requests sharing a local NVIDIA GPU."""

import csv
from io import StringIO
from pathlib import Path
import subprocess
from typing import Callable


class GpuMemoryCheckError(RuntimeError):
    """GPU memory could not be verified or exceeded the configured budget."""


class GpuMemoryLimitExceeded(GpuMemoryCheckError):
    """Non-llama GPU usage is above the configured limit."""


class GpuMemoryGuard:
    def __init__(
        self,
        max_other_process_mb: int = 350,
        gpu_index: int = 0,
        *,
        run: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        if max_other_process_mb < 0:
            raise ValueError("max_other_process_mb must not be negative")
        if gpu_index < 0:
            raise ValueError("gpu_index must not be negative")
        self._max_other_process_mb = max_other_process_mb
        self._gpu_index = gpu_index
        self._run = run if run is not None else subprocess.run

    def _query(self, arguments: list[str]) -> str:
        try:
            result = self._run(
                ["nvidia-smi", *arguments],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise GpuMemoryCheckError(
                f"nvidia-smi could not verify GPU memory ({type(error).__name__})."
            ) from error
        if result.returncode != 0:
            raise GpuMemoryCheckError(
                f"nvidia-smi exited with status {result.returncode}."
            )
        return result.stdout

    @staticmethod
    def _csv_rows(output: str, expected_fields: int) -> list[list[str]]:
        try:
            rows = [
                [field.strip() for field in row]
                for row in csv.reader(StringIO(output))
                if row
            ]
        except csv.Error as error:
            raise GpuMemoryCheckError("nvidia-smi returned malformed CSV.") from error
        if any(len(row) != expected_fields for row in rows):
            raise GpuMemoryCheckError("nvidia-smi returned an unexpected CSV shape.")
        return rows

    @staticmethod
    def _is_llama_server(process_name: str) -> bool:
        name = Path(process_name.strip()).name.lower()
        if name.endswith(".exe"):
            name = name[:-4]
        return name == "llama-server"

    def check(self) -> int:
        """Return non-llama VRAM use in MB, or raise when it exceeds the budget."""
        gpu_rows = self._csv_rows(
            self._query(
                [
                    "--query-gpu=index,uuid,memory.used",
                    "--format=csv,noheader,nounits",
                ]
            ),
            3,
        )
        selected_rows = [
            row for row in gpu_rows if row[0] == str(self._gpu_index)
        ]
        if len(selected_rows) != 1:
            raise GpuMemoryCheckError(
                f"GPU index {self._gpu_index} was not uniquely reported by nvidia-smi."
            )
        gpu_index, gpu_uuid, total_used_text = selected_rows[0]
        try:
            total_used_mb = int(total_used_text)
        except ValueError as error:
            raise GpuMemoryCheckError(
                f"GPU {gpu_index} memory usage is unavailable."
            ) from error
        if total_used_mb < 0:
            raise GpuMemoryCheckError("nvidia-smi returned negative GPU memory usage.")

        process_rows = self._csv_rows(
            self._query(
                [
                    "--query-compute-apps=gpu_uuid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ]
            ),
            3,
        )
        llama_memory_mb = 0
        for process_gpu_uuid, process_name, memory_text in process_rows:
            if process_gpu_uuid != gpu_uuid or not self._is_llama_server(process_name):
                continue
            try:
                llama_memory_mb += int(memory_text)
            except ValueError as error:
                raise GpuMemoryCheckError(
                    "llama-server VRAM usage could not be determined."
                ) from error

        if llama_memory_mb > total_used_mb:
            raise GpuMemoryCheckError(
                "Reported llama-server memory exceeds total GPU memory usage."
            )
        other_process_mb = total_used_mb - llama_memory_mb
        if other_process_mb > self._max_other_process_mb:
            raise GpuMemoryLimitExceeded(
                f"GPU {gpu_index} has {other_process_mb} MB used outside "
                f"llama-server; limit is {self._max_other_process_mb} MB."
            )
        return other_process_mb
