import pytest

from miniserve.bench.analysis import graph_mismatches, require_complete, step_ms, summarize
from miniserve.bench.grid import ARM_GROUPS, GridCell, schedule

CELLS = (GridCell(1, 8, 4), GridCell(2, 8, 4))
PLANS = schedule(("m",), CELLS, reps=2, seed=1)


def full_records() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for plan in PLANS:
        for cell in plan.cells:
            for arm in ARM_GROUPS[plan.group]:
                base = {"kind": "cell", "model": "m", "arm": arm, "rep": plan.rep}
                shape = {"batch": cell.batch, "context": cell.context, "steps": cell.steps}
                timing = {"step_ms_derived": 4.0 + plan.rep} if arm.startswith("vllm") else {"step_ms": [1.0, 2.0, 9.0]}
                records.append({**base, **shape, **timing})
        records.append({"kind": "complete", "model": "m", "group": plan.group, "rep": plan.rep})
    return records


def test_complete_run_passes():
    require_complete(PLANS, full_records())


def test_missing_cell_is_refused():
    records = full_records()
    records.remove(next(r for r in records if r["kind"] == "cell"))
    with pytest.raises(ValueError, match="1 expected cell records are missing"):
        require_complete(PLANS, records)


def test_missing_completion_marker_is_refused():
    records = full_records()
    records.remove(next(r for r in records if r["kind"] == "complete"))
    with pytest.raises(ValueError, match="no completion marker"):
        require_complete(PLANS, records)


def test_repeated_cell_is_refused():
    records = full_records()
    records.append(next(r for r in records if r["kind"] == "cell"))
    with pytest.raises(ValueError, match="recorded more than once"):
        require_complete(PLANS, records)


def test_step_time_uses_the_median_sample_or_the_derived_value():
    assert step_ms({"step_ms": [1.0, 2.0, 9.0]}) == 2.0
    assert step_ms({"step_ms_derived": 4.5}) == 4.5


def test_summary_takes_the_median_across_reps():
    rows = summarize(full_records())
    assert len(rows) == 4 * len(CELLS)
    row = next(r for r in rows if r["arm"] == "vllm-eager" and r["batch"] == 2)
    assert (row["reps"], row["median_ms"], row["min_ms"], row["max_ms"]) == (2, 4.5, 4.0, 5.0)
    assert row["tokens_per_s"] == pytest.approx(2 * 1000 / 4.5)


def test_graph_mismatches_counts_only_false():
    records = [{"logits_equal_eager": True}, {"logits_equal_eager": False}, {"kind": "cell"}]
    assert graph_mismatches(records) == 1
