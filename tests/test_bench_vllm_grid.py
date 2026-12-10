import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from miniserve.bench.grid import GridCell, ProcessPlan
from miniserve.bench.records import RecordWriter, read_records
from miniserve.bench.vllm_grid import (
    TIMED_ITERATIONS,
    WARMUP_ITERATIONS,
    engine_arguments,
    measure_cell,
    open_generate,
    per_step_ms,
    run_plan,
    time_generate,
)

CELLS = (GridCell(batch=2, context=16, steps=8), GridCell(batch=4, context=64, steps=8))
PLAN = ProcessPlan("qwen3-0.6b", "vllm-eager", 1, CELLS)


def fake_clock(values: list[float]):
    ticks = iter(values)
    return lambda: next(ticks)


def test_per_step_time_removes_the_one_token_run():
    assert per_step_ms(full_s=1.27, single_s=0.0, steps=128) == pytest.approx(10.0)
    assert per_step_ms(full_s=0.5 + 1.27, single_s=0.5, steps=128) == pytest.approx(10.0)


@pytest.mark.parametrize(("full", "single", "steps"), [(1.0, 0.5, 1), (0.5, 0.5, 8), (0.4, 0.5, 8)])
def test_per_step_time_rejects_runs_it_cannot_separate(full, single, steps):
    with pytest.raises(ValueError):
        per_step_ms(full, single, steps)


def test_engine_arguments_pin_the_comparison_conditions():
    default = engine_arguments(Path("/snap"), "vllm-default", CELLS, 0.9, seed=7)
    eager = engine_arguments(Path("/snap"), "vllm-eager", CELLS, 0.9, seed=7)
    assert default["enforce_eager"] is False and eager["enforce_eager"] is True
    assert {k: v for k, v in default.items() if k != "enforce_eager"} == {
        "model": "/snap",
        "dtype": "bfloat16",
        "seed": 7,
        "enable_prefix_caching": False,
        "gpu_memory_utilization": 0.9,
        "max_model_len": 72,
        "max_num_seqs": 4,
    }


@pytest.mark.parametrize(("arm", "fraction"), [("miniserve-eager", 0.9), ("vllm-eager", 1.0), ("vllm-eager", 0.0)])
def test_engine_arguments_reject_bad_input(arm, fraction):
    with pytest.raises(ValueError):
        engine_arguments(Path("/snap"), arm, CELLS, fraction, seed=7)


def test_time_generate_discards_warmup_and_times_the_rest():
    calls: list[tuple[int, int]] = []

    def generate(prompts: list[list[int]], steps: int) -> list[int]:
        calls.append((len(prompts), steps))
        return [steps] * len(prompts)

    samples = time_generate(generate, [[1, 2], [3, 4]], steps=8)
    assert len(samples) == TIMED_ITERATIONS
    assert calls == [(2, 8)] * (WARMUP_ITERATIONS + TIMED_ITERATIONS)


def test_time_generate_fails_when_the_engine_stops_early():
    with pytest.raises(RuntimeError, match="asked for 8"):
        time_generate(lambda prompts, steps: [steps - 1] * len(prompts), [[1, 2]], steps=8)


def test_measure_cell_sends_the_seeded_prompt_shape():
    seen: list[list[list[int]]] = []

    def generate(prompts: list[list[int]], steps: int) -> list[int]:
        seen.append(prompts)
        sum(range(20000 * steps))
        return [steps] * len(prompts)

    result = measure_cell(generate, 1000, CELLS[0], seed=5)
    assert len(seen[0]) == 2 and len(seen[0][0]) == 16
    assert all(prompts == seen[0] for prompts in seen)
    assert len(result["full_s"]) == TIMED_ITERATIONS and len(result["single_s"]) == TIMED_ITERATIONS
    assert result["step_ms_derived"] > 0


def slow_per_token(prompts: list[list[int]], steps: int) -> list[int]:
    sum(range(20000 * steps))
    return [steps] * len(prompts)


def test_run_plan_writes_a_record_per_cell_then_a_completion_marker(tmp_path):
    path = tmp_path / "run.jsonl"
    with RecordWriter(path) as writer:
        run_plan(slow_per_token, 1000, PLAN, 5, 600.0, writer)
    records = read_records(path)
    assert [r["kind"] for r in records] == ["cell", "cell", "complete"]
    assert records[0]["arm"] == "vllm-eager" and records[0]["rep"] == 1
    assert (records[1]["batch"], records[1]["context"], records[1]["steps"]) == (4, 64, 8)


def test_run_plan_stops_when_the_time_budget_is_spent(tmp_path):
    path = tmp_path / "run.jsonl"
    with RecordWriter(path) as writer, pytest.raises(TimeoutError, match="budget"):
        run_plan(slow_per_token, 1000, PLAN, 5, 600.0, writer, clock=fake_clock([0.0, 0.0, 1000.0]))
    assert [r["kind"] for r in read_records(path)] == ["cell"]


def test_engine_opens_with_usage_reporting_off(monkeypatch):
    seen: dict[str, object] = {}

    class FakeLLM:
        def __init__(self, **arguments):
            seen["usage_off"] = (os.environ.get("VLLM_NO_USAGE_STATS"), os.environ.get("DO_NOT_TRACK"))
            seen["arguments"] = arguments

        def generate(self, requests, sampling_params, use_tqdm):
            seen["sampling"] = sampling_params
            tokens = [0] * sampling_params.max_tokens
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=tokens)]) for _ in requests]

    vllm = ModuleType("vllm")
    vllm.LLM = FakeLLM
    vllm.SamplingParams = lambda **fields: SimpleNamespace(**fields)
    inputs = ModuleType("vllm.inputs")
    inputs.TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)
    monkeypatch.setenv("VLLM_NO_USAGE_STATS", "0")
    monkeypatch.setenv("DO_NOT_TRACK", "0")

    generate = open_generate({"model": "m", "seed": 1})

    assert seen["usage_off"] == ("1", "1")
    assert seen["arguments"] == {"model": "m", "seed": 1}
    assert generate([[1, 2], [3, 4]], 5) == [5, 5]
    assert vars(seen["sampling"]) == {"temperature": 0.0, "max_tokens": 5, "ignore_eos": True, "detokenize": False}
