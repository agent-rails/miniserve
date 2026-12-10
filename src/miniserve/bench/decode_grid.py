import hashlib
import time
from collections.abc import Callable
from dataclasses import asdict

import torch

from miniserve.bench.canary import measure_canary_ms
from miniserve.bench.grid import ARM_GROUPS, WARMUP_STEPS, GridCell, ProcessPlan, require_fit
from miniserve.bench.records import RecordWriter
from miniserve.device import release_cache, synchronize
from miniserve.model import Qwen3
from miniserve.static_step import StaticDecodeStep

EAGER_ARM, GRAPH_ARM = ARM_GROUPS["miniserve"]


def weight_bytes(model: Qwen3) -> int:
    distinct = {tensor.data_ptr(): tensor.numel() * tensor.element_size() for tensor in model.weights.values()}
    return sum(distinct.values())


def cell_prompt(vocab_size: int, cell: GridCell, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab_size, (cell.batch, cell.context), generator=generator)


def measure_steps(step: StaticDecodeStep, steps: int) -> tuple[list[float], str]:
    device = step.model.device
    for _ in range(WARMUP_STEPS):
        step.run()
    synchronize(device)
    samples: list[float] = []
    tokens: list[torch.Tensor] = []
    for _ in range(steps):
        started = time.perf_counter()
        step.run()
        synchronize(device)
        samples.append((time.perf_counter() - started) * 1000)
        tokens.append(step.token_ids.clone())
    digest = hashlib.sha256(torch.cat(tokens, dim=1).to("cpu").numpy().tobytes()).hexdigest()
    return samples, digest


def run_cell(model: Qwen3, cell: GridCell, arms: tuple[str, ...], seed: int) -> dict[str, dict[str, object]]:
    unknown = set(arms) - {EAGER_ARM, GRAPH_ARM}
    if unknown:
        raise ValueError(f"unsupported arms {sorted(unknown)}")
    prompt = cell_prompt(model.config.vocab_size, cell, seed)
    step = StaticDecodeStep(model, cell.batch, cell.buffer_tokens)
    results: dict[str, dict[str, object]] = {}
    eager_logits: torch.Tensor | None = None
    for arm in arms:
        step.prime(prompt)
        if arm == GRAPH_ARM:
            step.capture()
        samples, digest = measure_steps(step, cell.steps)
        results[arm] = {"step_ms": samples, "tokens_sha256": digest}
        if arm == EAGER_ARM:
            eager_logits = step.logits.clone()
        elif eager_logits is not None:
            results[arm]["logits_equal_eager"] = bool(torch.equal(step.logits, eager_logits))
    return results


def run_plan(
    model: Qwen3,
    plan: ProcessPlan,
    arms: tuple[str, ...],
    seed: int,
    budget_bytes: int,
    max_seconds: float,
    writer: RecordWriter,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    started = clock()
    weights = weight_bytes(model)
    for cell in plan.cells:
        require_fit(model.config, cell, weights, budget_bytes)
    for cell in plan.cells:
        elapsed = clock() - started
        if elapsed > max_seconds:
            raise TimeoutError(f"wall-clock budget of {max_seconds} s spent after {elapsed:.0f} s, before {cell}")
        canary_before = measure_canary_ms(model)
        results = run_cell(model, cell, arms, seed)
        canary_after = measure_canary_ms(model)
        for arm, result in results.items():
            writer.write(
                "cell",
                model=plan.model,
                arm=arm,
                rep=plan.rep,
                **asdict(cell),
                canary_before_ms=canary_before,
                canary_after_ms=canary_after,
                **result,
            )
        release_cache(model.device)
    writer.write("complete", model=plan.model, group=plan.group, rep=plan.rep, cells=len(plan.cells))
