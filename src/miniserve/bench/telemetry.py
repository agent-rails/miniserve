import signal
import subprocess
from pathlib import Path
from types import FrameType, TracebackType
from typing import IO, Any, Self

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
STOP_SIGNALS = (signal.SIGTERM, signal.SIGHUP)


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


def exit_on_signal(number: int, frame: FrameType | None) -> None:
    raise SystemExit(128 + number)


class GpuTelemetry:
    def __init__(self, out: Path, command: list[str]):
        self._out = out
        self._command = command
        self._sink: IO[bytes] | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._handlers: dict[signal.Signals, Any] = {}

    def __enter__(self) -> Self:
        self._out.parent.mkdir(parents=True, exist_ok=True)
        self._sink = self._out.open("wb")
        self._handlers = {number: signal.signal(number, exit_on_signal) for number in STOP_SIGNALS}
        try:
            self._process = subprocess.Popen(
                self._command, stdout=self._sink, stderr=subprocess.DEVNULL, start_new_session=True
            )
        except BaseException:
            self._restore_handlers()
            self._sink.close()
            raise
        return self

    def _restore_handlers(self) -> None:
        for number, handler in self._handlers.items():
            signal.signal(number, handler)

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
                self._process.wait(timeout=STOP_TIMEOUT_S)
        self._sink.close()
        self._restore_handlers()
        if exited is not None and kind is None:
            raise RuntimeError(f"telemetry command stopped early with exit code {exited}")
