import argparse
import tempfile
from pathlib import Path

import torch

from miniserve.bench.decode_grid import EAGER_ARM, GRAPH_ARM, cell_prompt
from miniserve.bench.grid import WARMUP_STEPS, GridCell
from miniserve.bench.profile import profile_steps
from miniserve.bench.records import RecordWriter
from miniserve.config import PINNED_MODELS, load_config, resolve_snapshot
from miniserve.device import DEVICE_NAMES, open_device
from miniserve.model import Qwen3
from miniserve.static_step import StaticDecodeStep

DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True, choices=DEVICE_NAMES)
    parser.add_argument("--model", required=True, choices=list(PINNED_MODELS))
    parser.add_argument("--dtype", required=True, choices=list(DTYPES))
    parser.add_argument("--arm", required=True, choices=[EAGER_ARM, GRAPH_ARM])
    parser.add_argument("--batch", required=True, type=int)
    parser.add_argument("--context", required=True, type=int)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--trace-out", required=True, type=Path)
    args = parser.parse_args()

    device = open_device(args.device)
    snapshot = resolve_snapshot(args.model)
    model = Qwen3.load(snapshot, load_config(snapshot), device, DTYPES[args.dtype])
    cell = GridCell(args.batch, args.context, args.steps)
    step = StaticDecodeStep(model, cell.batch, cell.buffer_tokens)
    step.prime(cell_prompt(model.config.vocab_size, cell, args.seed))
    if args.arm == GRAPH_ARM:
        step.capture()
    for _ in range(WARMUP_STEPS):
        step.run()
    with tempfile.TemporaryDirectory() as scratch, RecordWriter(args.out) as writer:
        result = profile_steps(step, cell.steps, args.trace_out, Path(scratch))
        writer.write(
            "profile",
            model=args.model,
            arm=args.arm,
            device=args.device,
            dtype=args.dtype,
            batch=cell.batch,
            context=cell.context,
            torch=torch.__version__,
            **result,
        )
    print(result)


if __name__ == "__main__":
    main()
