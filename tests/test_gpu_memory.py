import subprocess

import pytest

from config.settings import Settings
from modules.interpretation import interpretation as interpretation_module
from modules.interpretation import LlamaServerClient, LlamaServerUnavailable
from modules.interpretation.gpu_memory import (
    GpuMemoryCheckError,
    GpuMemoryGuard,
)


def _nvidia_smi_runner(gpu_output: str, process_output: str):
    outputs = iter([gpu_output, process_output])

    def run(command, **_kwargs):
        return subprocess.CompletedProcess(command, 0, stdout=next(outputs), stderr="")

    return run


def test_guard_excludes_llama_server_and_allows_350_mb_of_other_usage() -> None:
    guard = GpuMemoryGuard(
        max_other_process_mb=350,
        gpu_index=0,
        run=_nvidia_smi_runner(
            "0, GPU-test, 8000\n",
            "GPU-test, /opt/llama-server, 7650\nGPU-test, python, 200\n",
        ),
    )

    assert guard.check() == 350


def test_guard_blocks_when_other_gpu_usage_exceeds_limit() -> None:
    guard = GpuMemoryGuard(
        max_other_process_mb=350,
        gpu_index=0,
        run=_nvidia_smi_runner(
            "0, GPU-test, 8001\n",
            "GPU-test, llama-server, 7650\nGPU-test, python, 200\n",
        ),
    )

    with pytest.raises(GpuMemoryCheckError, match="351 MB used outside llama-server"):
        guard.check()


def test_guard_uses_selected_gpu_and_rejects_missing_gpu() -> None:
    guard = GpuMemoryGuard(
        gpu_index=1,
        run=_nvidia_smi_runner("0, GPU-zero, 100\n", ""),
    )

    with pytest.raises(GpuMemoryCheckError, match="GPU index 1"):
        guard.check()


def test_guard_fails_closed_when_nvidia_smi_is_unavailable() -> None:
    def missing_command(_command, **_kwargs):
        raise FileNotFoundError("nvidia-smi")

    guard = GpuMemoryGuard(run=missing_command)

    with pytest.raises(GpuMemoryCheckError, match="could not verify GPU memory"):
        guard.check()


def test_llama_client_blocks_http_call_when_gpu_guard_fails() -> None:
    calls = 0

    def fake_post(_url, **_kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("The HTTP request must not be sent")

    def blocked_gpu_check() -> int:
        raise GpuMemoryCheckError("non-llama GPU memory is above budget")

    client = LlamaServerClient(
        config=Settings(
            llama_gpu_index=0,
            llama_gpu_other_process_max_mb=350,
        ),
        post=fake_post,
        gpu_memory_check=blocked_gpu_check,
    )

    with pytest.raises(LlamaServerUnavailable, match="GPU memory guard blocked"):
        client.generate("system", "question")
    assert calls == 0


@pytest.mark.parametrize(
    ("review", "other_mb", "allowed"),
    [(True, 1749, True), (True, 1750, False), (False, 350, True), (False, 351, False)],
)
def test_review_and_analyst_use_separate_vram_limits(
    monkeypatch, review: bool, other_mb: int, allowed: bool
) -> None:
    def make_guard(max_other_process_mb: int, gpu_index: int) -> GpuMemoryGuard:
        return GpuMemoryGuard(
            max_other_process_mb=max_other_process_mb,
            gpu_index=gpu_index,
            run=_nvidia_smi_runner(
                f"0, GPU-test, {7650 + other_mb}\n",
                "GPU-test, llama-server, 7650\n",
            ),
        )

    class Response:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"choices": [{"message": {"content": "OK"}}]}

    calls = []

    def post(*args, **kwargs):
        calls.append((args, kwargs))
        return Response()

    monkeypatch.setattr(interpretation_module, "GpuMemoryGuard", make_guard)
    client = LlamaServerClient(
        config=Settings(
            llama_gpu_other_process_max_mb=350,
            llama_review_gpu_other_process_max_mb=1749,
            llama_analyze_model="same-model",
            llama_review_model="same-model",
        ),
        post=post,
    )

    if allowed:
        assert client.generate("system", "question", model="same-model", review=review) == "OK"
    else:
        with pytest.raises(LlamaServerUnavailable, match="GPU memory guard blocked"):
            client.generate("system", "question", model="same-model", review=review)
    assert len(calls) == int(allowed)
