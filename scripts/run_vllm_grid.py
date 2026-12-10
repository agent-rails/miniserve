import argparse
import importlib.metadata
import platform
import subprocess
from pathlib import Path

import torch

from miniserve.bench.grid import default_cells, schedule
from miniserve.bench.records import RecordWriter
from miniserve.bench.telemetry import GpuTelemetry, require_idle_gpu, telemetry_command
from miniserve.bench.vllm_grid import ARM_EAGER, engine_arguments, open_generate, run_plan
from miniserve.config import PINNED_MODELS, load_config, resolve_snapshot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(PINNED_MODELS))
    parser.add_argument("--arm", required=True, choices=list(ARM_EAGER))
    parser.add_argument("--rep", required=True, type=int)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--memory-fraction", required=True, type=float)
    parser.add_argument("--max-seconds", required=True, type=float)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--telemetry-out", required=True, type=Path)
    args = parser.parse_args()

    plans = [
        plan
        for plan in schedule((args.model,), default_cells(), args.reps, args.seed)
        if plan.group == args.arm and plan.rep == args.rep
    ]
    if len(plans) != 1:
        raise ValueError(f"rep {args.rep} is not in a schedule of {args.reps} reps")

    require_idle_gpu()
    snapshot = resolve_snapshot(args.model)
    arguments = engine_arguments(snapshot, args.arm, plans[0].cells, args.memory_fraction, args.seed)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", ".", ":!bench_results"], capture_output=True, text=True, check=True
    ).stdout.strip()
    with RecordWriter(args.out) as writer:
        writer.write(
            "environment",
            git_sha=sha,
            git_dirty=bool(dirty),
            accelerator=torch.cuda.get_device_name(0),
            cuda=torch.version.cuda,
            model=args.model,
            model_revision=PINNED_MODELS[args.model][1],
            python=platform.python_version(),
            torch=torch.__version__,
            vllm=importlib.metadata.version("vllm"),
            arm=args.arm,
            rep=args.rep,
            reps=args.reps,
            seed=args.seed,
            max_seconds=args.max_seconds,
            engine_arguments={key: value for key, value in arguments.items() if key != "model"},
        )
        with GpuTelemetry(args.telemetry_out, telemetry_command(interval_s=1)):
            generate = open_generate(arguments)
            run_plan(generate, load_config(snapshot).vocab_size, plans[0], args.seed, args.max_seconds, writer)


if __name__ == "__main__":
    main()
