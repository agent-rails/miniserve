import random
from dataclasses import asdict, dataclass

from miniserve.config import ModelConfig

ARM_GROUPS: dict[str, tuple[str, ...]] = {
    "miniserve": ("miniserve-eager", "miniserve-graph"),
    "vllm-default": ("vllm-default",),
    "vllm-eager": ("vllm-eager",),
}
BATCHES = (1, 4, 16)
CONTEXTS = (128, 512, 2048)
OUTPUT_STEPS = 128
WARMUP_STEPS = 3
BFLOAT16_BYTES = 2


@dataclass(frozen=True)
class GridCell:
    batch: int
    context: int
    steps: int

    @property
    def buffer_tokens(self) -> int:
        return self.context + WARMUP_STEPS + self.steps


@dataclass(frozen=True)
class ProcessPlan:
    model: str
    group: str
    rep: int
    cells: tuple[GridCell, ...]


@dataclass(frozen=True)
class ExpectedRecord:
    model: str
    arm: str
    rep: int
    batch: int
    context: int
    steps: int


def default_cells() -> tuple[GridCell, ...]:
    return tuple(GridCell(batch, context, OUTPUT_STEPS) for batch in BATCHES for context in CONTEXTS)


def kv_cache_bytes(config: ModelConfig, cell: GridCell) -> int:
    per_token = config.num_layers * 2 * config.num_kv_heads * config.head_dim * BFLOAT16_BYTES
    return per_token * cell.batch * cell.buffer_tokens


def require_fit(config: ModelConfig, cell: GridCell, weight_bytes: int, budget_bytes: int) -> None:
    needed = weight_bytes + kv_cache_bytes(config, cell)
    if needed > budget_bytes:
        raise ValueError(f"{cell} needs {needed} bytes for weights and cache, budget is {budget_bytes}")


def schedule(models: tuple[str, ...], cells: tuple[GridCell, ...], reps: int, seed: int) -> list[ProcessPlan]:
    if reps < 1:
        raise ValueError(f"reps must be at least 1, got {reps}")
    if not models or not cells:
        raise ValueError("schedule needs at least one model and one cell")
    groups = list(ARM_GROUPS)
    plans: list[ProcessPlan] = []
    for rep in range(reps):
        shift = rep % len(groups)
        for model in models:
            for group in groups[shift:] + groups[:shift]:
                order = list(cells)
                random.Random(f"{seed}/{rep}/{model}/{group}").shuffle(order)
                plans.append(ProcessPlan(model, group, rep, tuple(order)))
    return plans


def manifest(plans: list[ProcessPlan]) -> list[ExpectedRecord]:
    return [
        ExpectedRecord(plan.model, arm, plan.rep, cell.batch, cell.context, cell.steps)
        for plan in plans
        for cell in plan.cells
        for arm in ARM_GROUPS[plan.group]
    ]


def missing_records(expected: list[ExpectedRecord], records: list[dict[str, object]]) -> list[ExpectedRecord]:
    fields = tuple(asdict(expected[0])) if expected else ()
    seen = {tuple(record.get(field) for field in fields) for record in records if record.get("kind") == "cell"}
    return [item for item in expected if tuple(asdict(item).values()) not in seen]
