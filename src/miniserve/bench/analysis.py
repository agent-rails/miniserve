import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import Any

from miniserve.bench.grid import ProcessPlan, manifest, missing_records

SUMMARY_FIELDS = ("model", "arm", "batch", "context", "steps", "reps", "median_ms", "min_ms", "max_ms", "tokens_per_s")
CELL_KEY = ("model", "arm", "rep", "batch", "context", "steps")

Record = Mapping[str, Any]


def require_complete(plans: list[ProcessPlan], records: list[Record]) -> None:
    cells = [record for record in records if record.get("kind") == "cell"]
    missing = missing_records(manifest(plans), [dict(record) for record in cells])
    if missing:
        raise ValueError(f"{len(missing)} expected cell records are missing, first is {missing[0]}")
    repeated = [key for key, count in Counter(tuple(r[f] for f in CELL_KEY) for r in cells).items() if count > 1]
    if repeated:
        raise ValueError(f"{len(repeated)} cells were recorded more than once, first is {repeated[0]}")
    finished = {(r["model"], r["group"], r["rep"]) for r in records if r.get("kind") == "complete"}
    unfinished = [plan for plan in plans if (plan.model, plan.group, plan.rep) not in finished]
    if unfinished:
        first = (unfinished[0].model, unfinished[0].group, unfinished[0].rep)
        raise ValueError(f"{len(unfinished)} processes have no completion marker, first is {first}")


def step_ms(record: Record) -> float:
    if "step_ms_derived" in record:
        return float(record["step_ms_derived"])
    return float(statistics.median(record["step_ms"]))


def summarize(records: list[Record]) -> list[dict[str, object]]:
    grouped: defaultdict[tuple[Any, ...], list[float]] = defaultdict(list)
    for record in records:
        if record.get("kind") == "cell":
            key = (record["model"], record["arm"], record["batch"], record["context"], record["steps"])
            grouped[key].append(step_ms(record))
    rows: list[dict[str, object]] = []
    for (model, arm, batch, context, steps), samples in sorted(grouped.items()):
        median = statistics.median(samples)
        rows.append(
            {
                "model": model,
                "arm": arm,
                "batch": batch,
                "context": context,
                "steps": steps,
                "reps": len(samples),
                "median_ms": median,
                "min_ms": min(samples),
                "max_ms": max(samples),
                "tokens_per_s": batch * 1000 / median,
            }
        )
    return rows


def graph_mismatches(records: list[Record]) -> int:
    return sum(1 for record in records if record.get("logits_equal_eager") is False)
