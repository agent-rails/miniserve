import pytest

from miniserve.bench.decode_grid import EAGER_ARM, GRAPH_ARM, run_cell, run_plan, weight_bytes
from miniserve.bench.grid import GridCell, ProcessPlan
from miniserve.bench.records import RecordWriter, read_records
from miniserve.model import Qwen3

CELL = GridCell(batch=2, context=16, steps=4)
PLAN = ProcessPlan("qwen3-0.6b", "miniserve", 0, (CELL, GridCell(batch=1, context=8, steps=4)))
AMPLE_BYTES = 10**12


def test_weight_bytes_counts_shared_storage_once(cpu_model):
    every = sum(t.numel() * t.element_size() for t in cpu_model.weights.values())
    assert weight_bytes(cpu_model) == every
    head = cpu_model.weights["lm_head.weight"]
    tied = Qwen3(cpu_model.config, {**cpu_model.weights, "model.embed_tokens.weight": head}, cpu_model.device)
    assert weight_bytes(tied) == every - head.numel() * head.element_size()


def test_run_cell_times_every_step_and_repeats_for_a_seed(cpu_model):
    first = run_cell(cpu_model, CELL, (EAGER_ARM,), seed=5)[EAGER_ARM]
    again = run_cell(cpu_model, CELL, (EAGER_ARM,), seed=5)[EAGER_ARM]
    other = run_cell(cpu_model, CELL, (EAGER_ARM,), seed=6)[EAGER_ARM]
    assert len(first["step_ms"]) == CELL.steps
    assert all(sample > 0 for sample in first["step_ms"])
    assert first["tokens_sha256"] == again["tokens_sha256"]
    assert first["tokens_sha256"] != other["tokens_sha256"]


def test_run_cell_rejects_an_unknown_arm(cpu_model):
    with pytest.raises(ValueError, match="unsupported arms"):
        run_cell(cpu_model, CELL, ("vllm-default",), seed=5)


def test_graph_arm_fails_fast_off_cuda(cpu_model):
    with pytest.raises(RuntimeError, match="cuda"):
        run_cell(cpu_model, CELL, (EAGER_ARM, GRAPH_ARM), seed=5)


def test_run_plan_writes_one_record_per_cell_then_a_completion_marker(cpu_model, tmp_path):
    path = tmp_path / "run.jsonl"
    with RecordWriter(path) as writer:
        run_plan(cpu_model, PLAN, (EAGER_ARM,), 5, AMPLE_BYTES, 600.0, writer)
    records = read_records(path)
    assert [r["kind"] for r in records] == ["cell", "cell", "complete"]
    assert [(r["batch"], r["context"]) for r in records[:2]] == [(2, 16), (1, 8)]
    assert records[0]["arm"] == EAGER_ARM
    assert records[0]["canary_before_ms"] > 0
    assert records[2]["cells"] == 2


def test_run_plan_refuses_a_cell_over_the_memory_budget_before_running(cpu_model, tmp_path):
    path = tmp_path / "run.jsonl"
    with RecordWriter(path) as writer, pytest.raises(ValueError, match="budget"):
        run_plan(cpu_model, PLAN, (EAGER_ARM,), 5, weight_bytes(cpu_model), 600.0, writer)
    assert read_records(path) == []


def test_run_plan_stops_when_the_time_budget_is_spent(cpu_model, tmp_path):
    ticks = iter([0.0, 0.0, 1000.0])
    path = tmp_path / "run.jsonl"
    with RecordWriter(path) as writer, pytest.raises(TimeoutError, match="budget"):
        run_plan(cpu_model, PLAN, (EAGER_ARM,), 5, AMPLE_BYTES, 600.0, writer, clock=lambda: next(ticks))
    assert [r["kind"] for r in read_records(path)] == ["cell"]
