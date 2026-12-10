# GPU runbook: decode grid on one NVIDIA L4

This is the procedure for the part 2 measurement. It has not been executed on a GPU yet. Every step that needs CUDA is marked untested until the first run, and the first run should start with the smoke step below.

## What gets measured

Four arms on the same GPU, model, prompts and output length.

| Arm | Engine | Decode step |
| --- | --- | --- |
| `miniserve-eager` | miniserve | fixed-shape step, one Python call per operation |
| `miniserve-graph` | miniserve | the same step replayed from a CUDA graph |
| `vllm-default` | vLLM 0.35.0 | vLLM defaults |
| `vllm-eager` | vLLM 0.35.0 | `enforce_eager=True` |

Common conditions: bfloat16 weights, greedy decoding, end-of-sequence ignored, 128 output steps, prefix caching off, prompts drawn from a seeded generator.

Grid: batch 1, 4, 16 by context 128, 512, 2048. Models: `qwen3-0.6b` and `qwen3-4b`. Three repetitions. That is 18 processes (2 models, 3 arm groups, 3 repetitions). The two miniserve arms share a process and run back to back on each cell.

The clocks differ and the write-up must say so. miniserve times every step with a device synchronize around it. vLLM is timed around `generate()`, and the per-step figure is (median latency for 128 tokens minus median latency for 1 token) divided by 127.

## Rules for the VM

- No Hugging Face token on the VM. Both models are public.
- No SSH agent forwarding. Copy results off with `scp` from the laptop.
- Work inside `tmux`, so a dropped SSH connection does not end a run.
- Run only a commit that has been reviewed. Check it out by its full SHA.
- Set the provider's auto-stop before starting. Budget 3 hours of wall clock and 60 GB of disk.
- Nothing from the VM is published until `scripts/check_publishable.py` passes on it.

## Setup

```bash
git clone https://github.com/agent-rails/miniserve.git && cd miniserve
git checkout --detach "$REVIEWED_SHA" && test "$(git rev-parse HEAD)" = "$REVIEWED_SHA" || exit 1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
uv sync --frozen --group vllm
uv run python -c "import torch, vllm; print(torch.__version__, torch.version.cuda, vllm.__version__)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
```

`REVIEWED_SHA` is the full commit SHA that was reviewed, set by hand before this block. Expected: torch 2.14.0 and vllm 0.35.0. Stop if either differs.

vLLM reports usage statistics to its project by default. The two variables turn that off, and `run_vllm_grid.py` sets them again before it imports vLLM.

Download both pinned revisions, record a checksum manifest, then go offline.

```bash
uv run python - <<'PY'
from huggingface_hub import snapshot_download
from miniserve.config import PINNED_MODELS

for cache_name, revision in PINNED_MODELS.values():
    repo = cache_name.removeprefix("models--").replace("--", "/")
    print(snapshot_download(repo, revision=revision))
PY
mkdir -p bench_results/gpu
(cd ~/.cache/huggingface/hub && find models--Qwen--Qwen3-*/snapshots -name "*.safetensors" | sort | xargs sha256sum) > bench_results/gpu/model_sha256.txt
export HF_HUB_OFFLINE=1
```

Each manifest line is a digest and a path relative to the hub cache, so it names the model, the revision and the file, and carries no home directory.

## Smoke step

Run the test suite, then one short process per engine. Fix anything that fails here before the full grid.

```bash
uv run pytest -q
uv run python scripts/probe_bandwidth.py --device cuda --gb 4 --reps 20 --out bench_results/gpu/bandwidth.jsonl
uv run python scripts/run_decode_grid.py --device cuda --model qwen3-0.6b --dtype bfloat16 --rep 0 \
  --memory-budget-gb 20 --max-seconds 60 --out /tmp/smoke-miniserve.jsonl --telemetry-out /tmp/smoke-miniserve.csv
uv run python scripts/run_vllm_grid.py --model qwen3-0.6b --arm vllm-eager --rep 0 \
  --memory-fraction 0.85 --max-seconds 60 --out /tmp/smoke-vllm.jsonl --telemetry-out /tmp/smoke-vllm.csv
```

Both smoke runs are expected to stop with `TimeoutError` after a few cells. Check that each wrote `cell` records and that the miniserve graph records carry `"logits_equal_eager": true`.

## Full grid

Arm-group order rotates with the repetition so no engine always runs first on a cold or warm GPU.

```bash
groups=(miniserve vllm-default vllm-eager)
for rep in 0 1 2; do
  for model in qwen3-0.6b qwen3-4b; do
    for i in 0 1 2; do
      group=${groups[$(( (rep + i) % 3 ))]}
      name=bench_results/gpu/$model-$group-rep$rep
      if [ "$group" = miniserve ]; then
        uv run python scripts/run_decode_grid.py --device cuda --model $model --dtype bfloat16 --rep $rep \
          --memory-budget-gb 20 --max-seconds 1800 --out $name.jsonl --telemetry-out $name.telemetry.csv || exit 1
      else
        uv run python scripts/run_vllm_grid.py --model $model --arm $group --rep $rep \
          --memory-fraction 0.85 --max-seconds 1800 --out $name.jsonl --telemetry-out $name.telemetry.csv || exit 1
      fi
    done
  done
done
```

Each process refuses to start while another compute process holds the GPU, checks that every cell fits the memory budget before running any, and ends with a `complete` record. A process that stops early leaves no `complete` record and the analysis refuses the run. Delete that process's `.jsonl` before rerunning it, because the writer appends.

## Profiles

Profiled runs are separate from the timed grid and are never used for headline numbers.

```bash
for arm in miniserve-eager miniserve-graph; do
  uv run python scripts/profile_decode.py --device cuda --model qwen3-0.6b --dtype bfloat16 --arm $arm \
    --batch 1 --context 512 --steps 32 --out bench_results/gpu/profile.jsonl --trace-out bench_results/gpu/trace-$arm.json
done
```

The trace is rewritten before it is saved. Only event name, category, phase and timing are kept, and process and thread ids are renumbered from zero.

## Analyse, gate, copy off

On the VM:

```bash
pgrep nvidia-smi && exit 1
uv run python scripts/analyze_grid.py --results-dir bench_results/gpu --models qwen3-0.6b qwen3-4b --out bench_results/gpu/summary.csv
uv run python scripts/check_publishable.py --dir bench_results/gpu --forbid "$INSTANCE_ID" --forbid "$PROJECT_ID" || exit 1
tar -C bench_results -czf gpu-results.tar.gz gpu
sha256sum gpu-results.tar.gz
hostname
```

`pgrep` must print nothing: a telemetry process that is still running would keep writing after the gate. `INSTANCE_ID` and `PROJECT_ID` are the provider's names for this VM and account, set by hand.

The gate forbids the VM's hostname and user name, and `--forbid` adds any other string. It fails on an IPv4 or IPv6 address, a MAC address, a home directory path, a GPU or MIG UUID, a PCI bus id, a Hugging Face token, an SSH key, a symbolic link, a file that is not UTF-8 text, and any of those strings in a file name. It does not know a provider's instance or project names unless they are passed with `--forbid`.

On the laptop, copy the archive, check its digest against the one printed on the VM, unpack it into a new directory and run the gate again with the VM's hostname:

```bash
scp "$VM":miniserve/gpu-results.tar.gz .
shasum -a 256 gpu-results.tar.gz
mkdir gpu-results && tar -C gpu-results -xzf gpu-results.tar.gz
uv run python scripts/check_publishable.py --dir gpu-results/gpu --forbid "$VM_HOSTNAME" --forbid "$INSTANCE_ID" --forbid "$PROJECT_ID"
```

Stop the VM once the second gate passes. Before the first CUDA trace is published, read its distinct event names by hand: the gate has only been run on CPU traces.

## Not yet verified

- CUDA graph capture of the fixed-shape step has never run. It is only exercised off CUDA for its failure case.
- vLLM 0.35.0 has not been imported or run from this lock file. The lock resolves, and nothing more is known.
- Usable memory on a rented L4, startup time per process and the price per hour.
- Whether the profiler attributes kernels inside a CUDA graph replay.
- What a CUDA profiler trace holds in its event names. Only CPU traces have been inspected.
- Whether vLLM sends usage statistics from the in-process `LLM` path, and whether the two variables stop it. The variable names come from the vLLM 0.35.0 source.
- The copy-off commands in this document. None has been run.
- The time budget is checked between cells, so a process can overrun `--max-seconds` by one cell plus engine startup. The provider's auto-stop is the hard limit.
- Whether `--memory-fraction 0.85` and `--memory-budget-gb 20` suit the card. Both are estimates.
