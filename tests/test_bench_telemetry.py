import os
import signal
import subprocess
import sys
import time

import pytest
import torch

from miniserve.bench.bandwidth import probe_bandwidth
from miniserve.bench.telemetry import TELEMETRY_FIELDS, GpuTelemetry, telemetry_command

IDENTIFYING = ("uuid", "serial", "pci.bus_id", "name", "index")
TICKER = [sys.executable, "-u", "-c", "import time\nwhile True:\n    print('tick', flush=True)\n    time.sleep(0.05)"]


def test_probe_reports_a_positive_rate_on_cpu():
    result = probe_bandwidth(torch.device("cpu"), 8_000_000, reps=3)
    assert result["copied_bytes"] == 8_000_000
    assert result["read_gb_per_s"] > 0
    assert result["read_plus_write_gb_per_s"] == pytest.approx(2 * result["read_gb_per_s"])


@pytest.mark.parametrize(("size", "reps"), [(0, 3), (8, 0)])
def test_probe_rejects_empty_work(size, reps):
    with pytest.raises(ValueError):
        probe_bandwidth(torch.device("cpu"), size, reps)


def test_telemetry_query_leaves_out_fields_that_identify_the_machine():
    assert not set(TELEMETRY_FIELDS) & set(IDENTIFYING)
    command = telemetry_command(interval_s=1)
    assert command[0] == "nvidia-smi"
    assert not any(field in " ".join(command) for field in ("uuid", "serial", "pci"))


def test_telemetry_rejects_a_sub_second_interval():
    with pytest.raises(ValueError):
        telemetry_command(interval_s=0)


def test_telemetry_collects_output_and_stops_the_process(tmp_path):
    out = tmp_path / "nested" / "telemetry.csv"
    with GpuTelemetry(out, TICKER) as telemetry:
        time.sleep(0.5)
        process = telemetry._process
    assert process is not None and process.poll() is not None
    assert out.read_text().startswith("tick")


def test_telemetry_stops_the_process_when_the_run_fails(tmp_path):
    with pytest.raises(KeyError), GpuTelemetry(tmp_path / "telemetry.csv", TICKER) as telemetry:
        process = telemetry._process
        raise KeyError("run failed")
    assert process is not None and process.poll() is not None


def test_telemetry_that_dies_early_fails_the_run(tmp_path):
    with (
        pytest.raises(RuntimeError, match="stopped early"),
        GpuTelemetry(tmp_path / "telemetry.csv", [sys.executable, "-c", "raise SystemExit(3)"]),
    ):
        time.sleep(0.5)


def test_telemetry_closes_its_file_when_the_command_cannot_start(tmp_path):
    telemetry = GpuTelemetry(tmp_path / "telemetry.csv", ["miniserve-no-such-command"])
    with pytest.raises(FileNotFoundError):
        telemetry.__enter__()
    assert telemetry._sink is not None and telemetry._sink.closed


def test_telemetry_process_does_not_outlive_a_terminated_run(tmp_path):
    script = (
        "import time\n"
        "from pathlib import Path\n"
        "from miniserve.bench.telemetry import GpuTelemetry\n"
        f"with GpuTelemetry(Path({str(tmp_path / 'telemetry.csv')!r}), {TICKER!r}) as telemetry:\n"
        "    print(telemetry._process.pid, flush=True)\n"
        "    time.sleep(60)\n"
    )
    run = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    assert run.stdout is not None
    child = int(run.stdout.readline())
    try:
        run.send_signal(signal.SIGTERM)
        assert run.wait(timeout=20) == 128 + signal.SIGTERM
        deadline = time.monotonic() + 5
        alive = True
        while alive and time.monotonic() < deadline:
            try:
                os.kill(child, 0)
                time.sleep(0.05)
            except ProcessLookupError:
                alive = False
        assert not alive
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass
