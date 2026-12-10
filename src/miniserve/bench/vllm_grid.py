import importlib
import os
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from miniserve.bench.decode_grid import cell_prompt
from miniserve.bench.grid import GridCell, ProcessPlan
from miniserve.bench.records import RecordWriter

WARMUP_ITERATIONS = 3
TIMED_ITERATIONS = 10
ARM_EAGER: dict[str, bool] = {"vllm-default": False, "vllm-eager": True}
USAGE_REPORTING_OFF = {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}

Generate = Callable[[list[list[int]], int], list[int]]


def engine_arguments(
    snapshot: Path, arm: str, cells: tuple[GridCell, ...], memory_fraction: float, seed: int
) -> dict[str, Any]:
    if arm not in ARM_EAGER:
        raise ValueError(f"unsupported arm {arm!r}")
    if not 0 < memory_fraction < 1:
        raise ValueError(f"memory fraction must be between 0 and 1, got {memory_fraction}")
    return {
        "model": str(snapshot),
        "dtype": "bfloat16",
        "seed": seed,
        "enforce_eager": ARM_EAGER[arm],
        "enable_prefix_caching": False,
        "gpu_memory_utilization": memory_fraction,
        "max_model_len": max(cell.context + cell.steps for cell in cells),
        "max_num_seqs": max(cell.batch for cell in cells),
    }


def per_step_ms(full_s: float, single_s: float, steps: int) -> float:
    if steps < 2:
        raise ValueError(f"per-step time needs at least 2 output steps, got {steps}")
    if full_s <= single_s:
        raise ValueError(f"{steps}-token run ({full_s} s) is not slower than the 1-token run ({single_s} s)")
    return (full_s - single_s) / (steps - 1) * 1000


def time_generate(generate: Generate, prompts: list[list[int]], steps: int) -> list[float]:
    for _ in range(WARMUP_ITERATIONS):
        generate(prompts, steps)
    samples: list[float] = []
    for _ in range(TIMED_ITERATIONS):
        started = time.perf_counter()
        produced = generate(prompts, steps)
        samples.append(time.perf_counter() - started)
        if produced != [steps] * len(prompts):
            raise RuntimeError(f"asked for {steps} tokens per prompt, got {produced}")
    return samples


def measure_cell(generate: Generate, vocab_size: int, cell: GridCell, seed: int) -> dict[str, object]:
    prompts = [[int(token) for token in row] for row in cell_prompt(vocab_size, cell, seed)]
    full = time_generate(generate, prompts, cell.steps)
    single = time_generate(generate, prompts, 1)
    return {
        "full_s": full,
        "single_s": single,
        "step_ms_derived": per_step_ms(statistics.median(full), statistics.median(single), cell.steps),
    }


def open_generate(arguments: dict[str, Any]) -> Generate:
    os.environ.update(USAGE_REPORTING_OFF)
    vllm: Any = importlib.import_module("vllm")
    inputs: Any = importlib.import_module("vllm.inputs")
    llm: Any = vllm.LLM(**arguments)

    def generate(prompts: list[list[int]], steps: int) -> list[int]:
        sampling: Any = vllm.SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True, detokenize=False)
        requests: list[Any] = [inputs.TokensPrompt(prompt_token_ids=ids) for ids in prompts]
        outputs: list[Any] = llm.generate(requests, sampling_params=sampling, use_tqdm=False)
        return [len(output.outputs[0].token_ids) for output in outputs]

    return generate


def run_plan(
    generate: Generate,
    vocab_size: int,
    plan: ProcessPlan,
    seed: int,
    max_seconds: float,
    writer: RecordWriter,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    started = clock()
    for cell in plan.cells:
        elapsed = clock() - started
        if elapsed > max_seconds:
            raise TimeoutError(f"wall-clock budget of {max_seconds} s spent after {elapsed:.0f} s, before {cell}")
        result = measure_cell(generate, vocab_size, cell, seed)
        writer.write("cell", model=plan.model, arm=plan.group, rep=plan.rep, **asdict(cell), **result)
    writer.write("complete", model=plan.model, group=plan.group, rep=plan.rep, cells=len(plan.cells))
