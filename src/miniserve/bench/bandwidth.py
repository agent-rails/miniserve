import statistics
import time

import torch

from miniserve.device import synchronize


def probe_bandwidth(device: torch.device, size_bytes: int, reps: int) -> dict[str, float | int]:
    if size_bytes < 1 or reps < 1:
        raise ValueError(f"size_bytes and reps must be positive, got {size_bytes} and {reps}")
    source = torch.ones(size_bytes, dtype=torch.uint8, device=device)
    target = torch.zeros(size_bytes, dtype=torch.uint8, device=device)
    target.copy_(source)
    synchronize(device)
    samples: list[float] = []
    for _ in range(reps):
        started = time.perf_counter()
        target.copy_(source)
        synchronize(device)
        samples.append(time.perf_counter() - started)
    median_s = statistics.median(samples)
    return {
        "copied_bytes": size_bytes,
        "reps": reps,
        "median_s": median_s,
        "min_s": min(samples),
        "read_gb_per_s": size_bytes / median_s / 1e9,
        "read_plus_write_gb_per_s": 2 * size_bytes / median_s / 1e9,
    }
