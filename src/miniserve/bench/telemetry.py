import subprocess
from pathlib import Path
from types import TracebackType
from typing import IO, Self

TELEMETRY_FIELDS = (
    "timestamp",
    "utilization.gpu",
    "memory.used",
    "power.draw",
    "temperature.gpu",
    "clocks.sm",
    "clocks.mem",
    "clocks_throttle_reasons.active",
)
STOP_TIMEOUT_S = 5


def telemetry_command(interval_s: int) -> list[str]:
    if interval_s < 1:
        raise ValueError(f"interval must be at least 1 s, got {interval_s}")
    return ["nvidia-smi", f"--query-gpu={','.join(TELEMETRY_FIELDS)}", "--format=csv", "-l", str(interval_s)]


def require_idle_gpu() -> None:
    listed = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout.split()
    if listed:
        raise RuntimeError(f"{len(listed)} other compute processes hold the GPU")


class GpuTelemetry:
    def __init__(self, out: Path, command: list[str]):
        self._out = out
        self._command = command
        self._sink: IO[bytes] | None = None
        self._process: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Self:
        self._out.parent.mkdir(parents=True, exist_ok=True)
        self._sink = self._out.open("wb")
        self._process = subprocess.Popen(
            self._command, stdout=self._sink, stderr=subprocess.DEVNULL, start_new_session=True
        )
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        assert self._process is not None and self._sink is not None
        exited = self._process.poll()
        if exited is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._sink.close()
        if exited is not None and kind is None:
            raise RuntimeError(f"telemetry command stopped early with exit code {exited}")
