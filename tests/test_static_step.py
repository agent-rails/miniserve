import pytest
import torch

from miniserve.kv_contiguous import ContiguousKV
from miniserve.model import Qwen3, causal_mask
from miniserve.static_step import StaticDecodeStep

BATCH, PROMPT, STEPS = 3, 20, 6
CONTEXT = PROMPT + STEPS


def reference_logits(model: Qwen3, prompt: torch.Tensor) -> list[torch.Tensor]:
    device = model.device
    kv = ContiguousKV(model.config, BATCH, CONTEXT, model.dtype, device)
    positions = torch.arange(PROMPT)[None].expand(BATCH, -1)
    last = torch.full((BATCH,), PROMPT - 1)
    zero = torch.zeros(BATCH, dtype=torch.long)
    logits = model.forward(prompt, positions, kv, causal_mask(0, PROMPT, device), last)
    kv.advance(PROMPT)
    collected = [logits]
    for _ in range(STEPS):
        token = logits.argmax(-1, keepdim=True)
        step_positions = torch.full((BATCH, 1), kv.length)
        logits = model.forward(token, step_positions, kv, causal_mask(kv.length, 1, device), zero)
        kv.advance(1)
        collected.append(logits)
    return collected


@pytest.fixture(scope="module")
def prompt(config):
    generator = torch.Generator().manual_seed(7)
    return torch.randint(0, config.vocab_size, (BATCH, PROMPT), generator=generator)


def test_static_step_matches_growing_cache_in_float32(cpu_model, prompt):
    expected = reference_logits(cpu_model, prompt)
    step = StaticDecodeStep(cpu_model, BATCH, CONTEXT)
    step.prime(prompt)
    assert torch.allclose(step.logits, expected[0], atol=1e-3)
    for want in expected[1:]:
        step.run()
        assert torch.allclose(step.logits, want, atol=1e-3)
        assert torch.equal(step.logits.argmax(-1), want.argmax(-1))


def test_static_step_agrees_on_tokens_in_bfloat16(snapshot, config, prompt):
    model = Qwen3.load(snapshot, config, torch.device("cpu"), torch.bfloat16)
    expected = reference_logits(model, prompt)
    step = StaticDecodeStep(model, BATCH, CONTEXT)
    step.prime(prompt)
    for want in expected[1:]:
        step.run()
        assert torch.equal(step.logits.argmax(-1), want.argmax(-1))


def test_run_before_prime_fails_fast(cpu_model):
    with pytest.raises(RuntimeError, match="prime"):
        StaticDecodeStep(cpu_model, 1, 8).run()


def test_full_context_fails_fast(cpu_model, prompt):
    step = StaticDecodeStep(cpu_model, BATCH, PROMPT + 1)
    step.prime(prompt)
    step.run()
    with pytest.raises(RuntimeError, match="context full"):
        step.run()


def test_prompt_filling_the_context_is_rejected(cpu_model, prompt):
    with pytest.raises(ValueError, match="prompt length"):
        StaticDecodeStep(cpu_model, BATCH, PROMPT).prime(prompt)


def test_prompt_batch_mismatch_is_rejected(cpu_model, prompt):
    with pytest.raises(ValueError, match="batch"):
        StaticDecodeStep(cpu_model, BATCH + 1, CONTEXT).prime(prompt)


def test_capture_off_cuda_fails_fast(cpu_model, prompt):
    step = StaticDecodeStep(cpu_model, BATCH, CONTEXT)
    step.prime(prompt)
    with pytest.raises(RuntimeError, match="cuda"):
        step.capture()
