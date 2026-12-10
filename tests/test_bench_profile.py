import json
import socket
from pathlib import Path

import pytest
import torch

from miniserve.bench.profile import device_busy_us, profile_steps, scrub_trace
from miniserve.bench.publishable import find_leaks
from miniserve.static_step import StaticDecodeStep

RAW = {
    "deviceProperties": [{"name": "NVIDIA L4", "uuid": "GPU-3f2a9c1e-7b4d-4e2a-9c1f-0a1b2c3d4e5f"}],
    "traceName": "/home/ubuntu/raw_trace.json",
    "traceEvents": [
        {"ph": "M", "name": "process_name", "pid": 4242, "tid": 0, "args": {"name": "python on gpu-box-7"}},
        {
            "ph": "X",
            "cat": "cpu_op",
            "name": "aten::linear",
            "pid": 4242,
            "tid": 99,
            "ts": 10,
            "dur": 5,
            "args": {"x": "/home/ubuntu"},
        },
        {"ph": "X", "cat": "kernel", "name": "gemm", "pid": 0, "tid": 7, "ts": 12, "dur": 4},
        {"ph": "X", "cat": "kernel", "name": "gemm", "pid": 0, "tid": 7, "ts": 14, "dur": 6},
        {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy", "pid": 0, "tid": 7, "ts": 30, "dur": 2},
    ],
}


def test_scrub_keeps_timing_and_drops_everything_that_names_the_machine():
    trace = scrub_trace(RAW)
    assert set(trace) == {"displayTimeUnit", "traceEvents"}
    assert [event["name"] for event in trace["traceEvents"]] == ["aten::linear", "gemm", "gemm", "Memcpy"]
    assert trace["traceEvents"][0] == {
        "ph": "X",
        "cat": "cpu_op",
        "name": "aten::linear",
        "ts": 10,
        "dur": 5,
        "pid": 0,
        "tid": 0,
    }
    assert find_leaks(json.dumps(trace), ("gpu-box-7", "4242")) == []


def test_device_busy_time_merges_overlapping_kernels():
    assert device_busy_us(scrub_trace(RAW)) == 8 + 2


def test_profile_writes_a_scrubbed_trace(cpu_model, tmp_path):
    step = StaticDecodeStep(cpu_model, 1, 16)
    step.prime(torch.randint(0, cpu_model.config.vocab_size, (1, 8), generator=torch.Generator().manual_seed(0)))
    trace_out = tmp_path / "out" / "trace.json"
    result = profile_steps(step, 2, trace_out, tmp_path)
    text = trace_out.read_text()
    assert result["steps"] == 2 and result["events"] > 0 and result["wall_ms"] > 0
    assert result["device_idle_share"] is None
    assert "aten::" in text
    assert find_leaks(text, (socket.gethostname(), str(Path.home()), str(tmp_path))) == []
    assert list(tmp_path.glob("raw_trace.json")) == []


def test_a_trace_with_an_identifying_event_name_is_not_written(cpu_model, tmp_path, monkeypatch):
    def tainted(raw):
        return {"displayTimeUnit": "ms", "traceEvents": [{"ph": "X", "name": "/home/ubuntu/kernel.py", "ts": 0}]}

    monkeypatch.setattr("miniserve.bench.profile.scrub_trace", tainted)
    step = StaticDecodeStep(cpu_model, 1, 16)
    step.prime(torch.randint(0, cpu_model.config.vocab_size, (1, 8), generator=torch.Generator().manual_seed(0)))
    with pytest.raises(RuntimeError, match="home directory"):
        profile_steps(step, 1, tmp_path / "trace.json", tmp_path)
    assert not (tmp_path / "trace.json").exists()
    assert not (tmp_path / "raw_trace.json").exists()
