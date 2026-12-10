import json
import time
from pathlib import Path
from typing import Any

from torch.profiler import ProfilerActivity, profile

from miniserve.bench.publishable import find_leaks
from miniserve.device import synchronize
from miniserve.static_step import StaticDecodeStep

EVENT_FIELDS = ("ph", "cat", "name", "ts", "dur", "id", "bp")
DEVICE_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")


def scrub_trace(raw: dict[str, Any]) -> dict[str, Any]:
    processes: dict[Any, int] = {}
    threads: dict[Any, int] = {}
    events: list[dict[str, Any]] = []
    for event in raw["traceEvents"]:
        if event.get("ph") == "M":
            continue
        kept = {field: event[field] for field in EVENT_FIELDS if field in event}
        kept["pid"] = processes.setdefault(event.get("pid"), len(processes))
        kept["tid"] = threads.setdefault(event.get("tid"), len(threads))
        events.append(kept)
    return {"displayTimeUnit": "ms", "traceEvents": events}


def device_busy_us(trace: dict[str, Any]) -> float:
    spans = sorted(
        (float(event["ts"]), float(event["ts"]) + float(event["dur"]))
        for event in trace["traceEvents"]
        if event.get("cat") in DEVICE_CATEGORIES and "dur" in event
    )
    busy = 0.0
    covered = float("-inf")
    for start, end in spans:
        if end > covered:
            busy += end - max(start, covered)
            covered = end
    return busy


def profile_steps(step: StaticDecodeStep, steps: int, trace_out: Path, scratch: Path) -> dict[str, object]:
    device = step.model.device
    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA] if device.type == "cuda" else [ProfilerActivity.CPU]
    synchronize(device)
    with profile(activities=activities) as profiler:
        started = time.perf_counter()
        for _ in range(steps):
            step.run()
        synchronize(device)
        wall_us = (time.perf_counter() - started) * 1e6
    raw_path = scratch / "raw_trace.json"
    profiler.export_chrome_trace(str(raw_path))
    trace = scrub_trace(json.loads(raw_path.read_text()))
    raw_path.unlink()
    text = json.dumps(trace)
    leaks = find_leaks(text, ())
    if leaks:
        raise RuntimeError(f"scrubbed trace still holds: {', '.join(leaks)}")
    trace_out.parent.mkdir(parents=True, exist_ok=True)
    trace_out.write_text(text)
    busy_us = device_busy_us(trace) if device.type == "cuda" else None
    return {
        "steps": steps,
        "wall_ms": wall_us / 1000,
        "device_busy_ms": None if busy_us is None else busy_us / 1000,
        "device_idle_share": None if busy_us is None else 1 - busy_us / wall_us,
        "events": len(trace["traceEvents"]),
    }
