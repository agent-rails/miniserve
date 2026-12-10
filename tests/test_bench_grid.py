from dataclasses import asdict

import pytest

from miniserve.bench.grid import (
    ARM_GROUPS,
    GridCell,
    default_cells,
    kv_cache_bytes,
    manifest,
    missing_records,
    require_fit,
    schedule,
)
from miniserve.bench.records import RecordWriter, read_records

MODELS = ("qwen3-0.6b", "qwen3-4b")


def test_default_grid_has_nine_cells():
    cells = default_cells()
    assert len(cells) == 9
    assert len(set(cells)) == 9


def test_schedule_is_one_process_per_model_group_and_rep():
    plans = schedule(MODELS, default_cells(), reps=3, seed=1)
    assert len(plans) == 18
    assert {(p.model, p.group, p.rep) for p in plans} == {
        (m, g, r) for m in MODELS for g in ARM_GROUPS for r in range(3)
    }
    for plan in plans:
        assert set(plan.cells) == set(default_cells())


def test_schedule_is_deterministic_for_a_seed_and_changes_with_it():
    assert schedule(MODELS, default_cells(), 3, 1) == schedule(MODELS, default_cells(), 3, 1)
    assert schedule(MODELS, default_cells(), 3, 1) != schedule(MODELS, default_cells(), 3, 2)


def test_each_arm_group_takes_each_position_once_across_three_reps():
    plans = schedule(("qwen3-0.6b",), default_cells(), reps=3, seed=1)
    orders = [[p.group for p in plans if p.rep == rep] for rep in range(3)]
    for position in range(3):
        assert {order[position] for order in orders} == set(ARM_GROUPS)


@pytest.mark.parametrize(
    ("models", "cells", "reps"), [(MODELS, default_cells(), 0), ((), default_cells(), 1), (MODELS, (), 1)]
)
def test_schedule_rejects_empty_inputs(models, cells, reps):
    with pytest.raises(ValueError):
        schedule(models, cells, reps, seed=1)


def test_manifest_lists_every_arm_for_every_cell():
    expected = manifest(schedule(MODELS, default_cells(), reps=3, seed=1))
    assert len(expected) == 2 * 9 * 4 * 3
    assert len(set(expected)) == len(expected)


def test_missing_records_names_the_absent_cells():
    expected = manifest(schedule(("qwen3-0.6b",), (GridCell(1, 128, 8),), reps=1, seed=1))
    records = [{"kind": "cell", **asdict(item)} for item in expected[:-1]]
    records.append({"kind": "environment", **asdict(expected[-1])})
    assert missing_records(expected, records) == [expected[-1]]
    assert missing_records(expected, [{"kind": "cell", **asdict(item)} for item in expected]) == []


def test_kv_cache_bytes_matches_hand_calculation(config):
    cell = GridCell(batch=4, context=100, steps=25)
    per_token = config.num_layers * 2 * config.num_kv_heads * config.head_dim * 2
    assert kv_cache_bytes(config, cell) == per_token * 4 * 128


def test_require_fit_rejects_a_cell_over_budget(config):
    cell = GridCell(batch=16, context=2048, steps=128)
    need = kv_cache_bytes(config, cell) + 1000
    require_fit(config, cell, weight_bytes=1000, budget_bytes=need)
    with pytest.raises(ValueError, match="budget"):
        require_fit(config, cell, weight_bytes=1000, budget_bytes=need - 1)


def test_record_writer_appends_readable_lines(tmp_path):
    path = tmp_path / "nested" / "run.jsonl"
    with RecordWriter(path) as writer:
        writer.write("environment", model="qwen3-0.6b")
    with RecordWriter(path) as writer:
        writer.write("cell", batch=1)
    assert read_records(path) == [{"kind": "environment", "model": "qwen3-0.6b"}, {"kind": "cell", "batch": 1}]


def test_read_records_rejects_a_torn_line(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text('{"kind": "cell"}\n{"kind": "ce')
    with pytest.raises(ValueError, match="run.jsonl:2"):
        read_records(path)
