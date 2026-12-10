import argparse
import platform
import subprocess
from pathlib import Path

import torch

from miniserve.bench.decode_grid import run_plan
from miniserve.bench.grid import ARM_GROUPS, default_cells, schedule
from miniserve.bench.records import RecordWriter
from miniserve.bench.telemetry import GpuTelemetry, require_idle_gpu, telemetry_command
from miniserve.config import PINNED_MODELS, load_config, resolve_snapshot
from miniserve.device import DEVICE_NAMES, open_device
from miniserve.model import Qwen3

DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
GROUP = "miniserve"


def environment(args: argparse.Namespace, device: torch.device) -> dict[str, object]:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", ".", ":!bench_results"], capture_output=True, text=True, check=True
    ).stdout.strip()
    cuda = device.type == "cuda"
    return {
        "git_sha": sha,
        "git_dirty": bool(dirty),
        "accelerator": torch.cuda.get_device_name(device) if cuda else device.type,
        "cuda": torch.version.cuda if cuda else None,
        "model": args.model,
        "model_revision": PINNED_MODELS[args.model][1],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": args.device,
        "dtype": args.dtype,
        "arms": args.arms,
        "rep": args.rep,
        "reps": args.reps,
        "seed": args.seed,
        "memory_budget_gb": args.memory_budget_gb,
        "max_seconds": args.max_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True, choices=DEVICE_NAMES)
    parser.add_argument("--model", required=True, choices=list(PINNED_MODELS))
    parser.add_argument("--dtype", required=True, choices=list(DTYPES))
    parser.add_argument("--arms", nargs="+", default=list(ARM_GROUPS[GROUP]), choices=ARM_GROUPS[GROUP])
    parser.add_argument("--rep", required=True, type=int)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--memory-budget-gb", required=True, type=float)
    parser.add_argument("--max-seconds", required=True, type=float)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--telemetry-out", type=Path)
    args = parser.parse_args()

    plans = [
        plan
        for plan in schedule((args.model,), default_cells(), args.reps, args.seed)
        if plan.group == GROUP and plan.rep == args.rep
    ]
    if len(plans) != 1:
        raise ValueError(f"rep {args.rep} is not in a schedule of {args.reps} reps")

    if (args.device == "cuda") != (args.telemetry_out is not None):
        raise ValueError("--telemetry-out is required on cuda and not accepted elsewhere")
    if args.telemetry_out is not None:
        require_idle_gpu()

    device = open_device(args.device)
    snapshot = resolve_snapshot(args.model)
    model = Qwen3.load(snapshot, load_config(snapshot), device, DTYPES[args.dtype])
    budget_bytes = int(args.memory_budget_gb * 1e9)
    with RecordWriter(args.out) as writer:
        writer.write("environment", **environment(args, device))
        if args.telemetry_out is None:
            run_plan(model, plans[0], tuple(args.arms), args.seed, budget_bytes, args.max_seconds, writer)
            return
        with GpuTelemetry(args.telemetry_out, telemetry_command(interval_s=1)):
            run_plan(model, plans[0], tuple(args.arms), args.seed, budget_bytes, args.max_seconds, writer)


if __name__ == "__main__":
    main()
