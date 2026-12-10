import torch

from miniserve.kv_contiguous import ContiguousKV
from miniserve.model import Qwen3, causal_mask

CAPTURE_WARMUP_STEPS = 3


class StaticDecodeStep:
    def __init__(self, model: Qwen3, batch: int, context: int):
        config, device = model.config, model.device
        shape = (config.num_layers, batch, config.num_kv_heads, context, config.head_dim)
        self.model = model
        self.batch = batch
        self.context = context
        self.length = 0
        self.k = torch.zeros(shape, dtype=model.dtype, device=device)
        self.v = torch.zeros(shape, dtype=model.dtype, device=device)
        self.slot = torch.zeros(1, dtype=torch.long, device=device)
        self.token_ids = torch.zeros(batch, 1, dtype=torch.long, device=device)
        self.positions = torch.zeros(batch, 1, dtype=torch.long, device=device)
        self.logits = torch.zeros(batch, config.vocab_size, dtype=model.dtype, device=device)
        self._columns = torch.arange(context, device=device)[None, None, None, :]
        self._logit_index = torch.zeros(batch, dtype=torch.long, device=device)
        self._graph: torch.cuda.CUDAGraph | None = None

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.k[layer].index_copy_(2, self.slot, k)
        self.v[layer].index_copy_(2, self.slot, v)
        return self.k[layer], self.v[layer]

    @torch.inference_mode()
    def prime(self, prompt_ids: torch.Tensor) -> None:
        batch, prompt_len = prompt_ids.shape
        if batch != self.batch:
            raise ValueError(f"prompt batch {batch} does not match step batch {self.batch}")
        if not 0 < prompt_len < self.context:
            raise ValueError(f"prompt length {prompt_len} must be between 1 and {self.context - 1}")
        model, device = self.model, self.model.device
        prefill = ContiguousKV(model.config, batch, prompt_len, model.dtype, device)
        positions = torch.arange(prompt_len, device=device)[None].expand(batch, -1)
        last = torch.full((batch,), prompt_len - 1, dtype=torch.long, device=device)
        logits = model.forward(prompt_ids.to(device), positions, prefill, causal_mask(0, prompt_len, device), last)
        self.k[:, :, :, :prompt_len] = prefill.k
        self.v[:, :, :, :prompt_len] = prefill.v
        self.logits.copy_(logits)
        self.token_ids.copy_(logits.argmax(-1, keepdim=True))
        self.positions.fill_(prompt_len)
        self.slot.fill_(prompt_len)
        self.length = prompt_len
        self._graph = None

    @torch.inference_mode()
    def _step(self) -> None:
        mask = self._columns <= self.slot
        logits = self.model.forward(self.token_ids, self.positions, self, mask, self._logit_index)
        self.logits.copy_(logits)
        self.token_ids.copy_(logits.argmax(-1, keepdim=True))
        self.positions.add_(1)
        self.slot.add_(1)

    def run(self) -> None:
        if self.length == 0:
            raise RuntimeError("prime the step with a prompt before running it")
        if self.length >= self.context:
            raise RuntimeError(f"context full at {self.context} tokens")
        if self._graph is None:
            self._step()
        else:
            self._graph.replay()
        self.length += 1

    def capture(self) -> None:
        device = self.model.device
        if device.type != "cuda":
            raise RuntimeError(f"graph capture needs a cuda device, got {device.type}")
        if self.length == 0:
            raise RuntimeError("prime the step with a prompt before capturing it")
        if self.length + CAPTURE_WARMUP_STEPS + 1 > self.context:
            raise RuntimeError("not enough free context to warm up and capture")
        token_ids, positions, slot = self.token_ids.clone(), self.positions.clone(), self.slot.clone()
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for _ in range(CAPTURE_WARMUP_STEPS):
                self._step()
        torch.cuda.current_stream(device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._step()
        self.token_ids.copy_(token_ids)
        self.positions.copy_(positions)
        self.slot.copy_(slot)
        self._graph = graph
