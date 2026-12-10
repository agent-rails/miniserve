import pytest
import torch
from safetensors.torch import save_file

from miniserve.config import ModelConfig
from miniserve.model import Qwen3

LAYER_TENSORS = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
)


def tiny_config(num_layers: int) -> ModelConfig:
    return ModelConfig(
        vocab_size=8,
        hidden_size=4,
        intermediate_size=8,
        num_layers=num_layers,
        num_heads=2,
        num_kv_heads=1,
        head_dim=2,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=16,
        eos_token_ids=(0,),
    )


def tiny_weights(num_layers: int) -> dict[str, torch.Tensor]:
    weights = {name: torch.ones(2) for name in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")}
    for layer in range(num_layers):
        for suffix in LAYER_TENSORS:
            weights[f"model.layers.{layer}.{suffix}"] = torch.full((2,), float(layer))
    return weights


def test_loads_weights_split_across_shards(tmp_path):
    weights = tiny_weights(2)
    names = sorted(weights)
    save_file({n: weights[n] for n in names[:10]}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({n: weights[n] for n in names[10:]}, str(tmp_path / "model-00002-of-00002.safetensors"))
    model = Qwen3.load(tmp_path, tiny_config(2), torch.device("cpu"), torch.float32)
    assert set(model.weights) == set(weights)
    assert model.weights["model.layers.1.mlp.up_proj.weight"].tolist() == [1.0, 1.0]


def test_missing_weights_fail_fast(tmp_path):
    with pytest.raises(FileNotFoundError):
        Qwen3.load(tmp_path, tiny_config(1), torch.device("cpu"), torch.float32)


def test_tensor_repeated_across_shards_fails_fast(tmp_path):
    weights = tiny_weights(1)
    save_file(weights, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({"lm_head.weight": torch.ones(2)}, str(tmp_path / "model-00002-of-00002.safetensors"))
    with pytest.raises(ValueError, match="more than one shard"):
        Qwen3.load(tmp_path, tiny_config(1), torch.device("cpu"), torch.float32)


def test_missing_shard_fails_the_tensor_count(tmp_path):
    weights = tiny_weights(2)
    names = sorted(weights)
    save_file({n: weights[n] for n in names[:10]}, str(tmp_path / "model-00001-of-00002.safetensors"))
    with pytest.raises(ValueError, match="unexpected tensor count"):
        Qwen3.load(tmp_path, tiny_config(2), torch.device("cpu"), torch.float32)


def test_tied_head_absent_from_file_reuses_the_embedding(tmp_path):
    weights = tiny_weights(1)
    del weights["lm_head.weight"]
    save_file(weights, str(tmp_path / "model.safetensors"))
    model = Qwen3.load(tmp_path, tiny_config(1), torch.device("cpu"), torch.float32)
    assert model.weights["lm_head.weight"] is model.weights["model.embed_tokens.weight"]
