"""Four-layer causal Transformer for progressive point-sequence classification."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class TransformerKVCache:
    keys: list[torch.Tensor]
    values: list[torch.Tensor]
    length: int = 0

    def reset(self) -> None:
        # Old entries are invisible until overwritten by the next sketch.
        self.length = 0

    @property
    def allocated_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.keys + self.values)


class TransformerClassifier(nn.Module):
    """[B, T, 3] -> [B, T, C], or [B, C] when last_only=True.

    Every valid position attends only to itself and earlier points. Inputs may
    have right padding: it cannot affect valid positions, and padded outputs
    must be excluded by the caller's loss. No sketch length or progress ratio
    is supplied as a model feature.
    """

    def __init__(self, n_classes: int, d_in: int = 3, d_model: int = 128,
                 n_layers: int = 4, n_heads: int = 4, dim_feedforward: int = 512,
                 dropout: float = 0.1, max_len: int = 200):
        super().__init__()
        if d_model % 2 or d_model % n_heads:
            raise ValueError("d_model must be even and divisible by n_heads")
        self.embed = nn.Linear(d_in, d_model)
        # Construct separately, rather than cloning identical initial weights.
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=dim_feedforward,
                dropout=dropout, activation="gelu", batch_first=True,
                norm_first=True,
            ) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                                * (-math.log(10000.0) / d_model))
        encoding = torch.zeros(1, max_len, d_model)
        encoding[0, :, 0::2] = torch.sin(positions * frequencies)
        encoding[0, :, 1::2] = torch.cos(positions * frequencies)
        self.register_buffer("position_encoding", encoding, persistent=False)
        self.register_buffer("causal_mask", torch.triu(
            torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1), persistent=False)

    def forward(self, x: torch.Tensor, last_only: bool = False) -> torch.Tensor:
        n = x.shape[1]
        if n < 1 or n > self.position_encoding.shape[1]:
            raise ValueError(f"prefix length {n} is outside the configured positional range")
        h = self.embed(x)
        h = h + self.position_encoding[:, :n].to(dtype=h.dtype)
        mask = self.causal_mask[:n, :n]
        for block in self.blocks:
            # Supply the actual mask as well as the causal hint. This remains
            # correct on both the fused inference and training execution paths.
            h = block(h, src_mask=mask, is_causal=True)
        if last_only:
            h = h[:, -1]
        return self.head(self.norm(h))

    def init_kv_cache(self, batch_size: int = 1) -> TransformerKVCache:
        """Static per-layer cache; allocate once and reuse across sketches."""
        parameter = self.embed.weight
        maximum = self.position_encoding.shape[1]
        keys, values = [], []
        for block in self.blocks:
            heads = block.self_attn.num_heads
            shape = (batch_size, heads, maximum, self.embed.out_features // heads)
            keys.append(torch.empty(shape, device=parameter.device, dtype=parameter.dtype))
            values.append(torch.empty(shape, device=parameter.device, dtype=parameter.dtype))
        return TransformerKVCache(keys, values)

    @torch.inference_mode()
    def forward_cached(self, x: torch.Tensor, cache: TransformerKVCache,
                       last_only: bool = True) -> torch.Tensor:
        """Process only a new point chunk using the existing trained weights.

        The chunk spans one observation interval. Explicit offset masking is
        essential: SDPA's is_causal hint aligns a non-square mask at the top
        left, which is not the past-plus-new-token mask required here.
        """
        if self.training:
            raise RuntimeError("KV cache is for eval-mode inference only")
        start, count = cache.length, x.shape[1]
        end = start + count
        if count < 1 or end > self.position_encoding.shape[1]:
            raise ValueError("cached prefix exceeds the configured positional range")
        if x.shape[0] != cache.keys[0].shape[0]:
            raise ValueError("cache batch size does not match the input")
        h = self.embed(x)
        h = h + self.position_encoding[:, start:end].to(dtype=h.dtype)
        # For one new query all cached keys are visible. For a larger chunk,
        # SDPA uses True=allowed (the opposite of TransformerEncoder's mask).
        allowed = ~self.causal_mask[start:end, :end] if count > 1 else None
        for index, block in enumerate(self.blocks):
            normalized = block.norm1(h)
            qkv = F.linear(normalized, block.self_attn.in_proj_weight,
                           block.self_attn.in_proj_bias)
            batch = h.shape[0]
            heads = block.self_attn.num_heads
            width = h.shape[-1] // heads
            q, k, v = qkv.reshape(batch, count, 3, heads, width).permute(2, 0, 3, 1, 4).unbind(0)
            cache.keys[index][:, :, start:end].copy_(k)
            cache.values[index][:, :, start:end].copy_(v)
            attended = F.scaled_dot_product_attention(
                q, cache.keys[index][:, :, :end], cache.values[index][:, :, :end],
                attn_mask=allowed, dropout_p=0.0, is_causal=False,
            )
            attended = attended.transpose(1, 2).reshape(batch, count, heads * width)
            h = h + block.self_attn.out_proj(attended)
            normalized_ff = block.norm2(h)
            if h.is_cuda and torch.backends.mha.get_fastpath_enabled():
                # Match TransformerEncoderLayer's native inference FFN.
                # CUDA cuBLASLt fuses GELU here; separate F.gelu uses a
                # different approximation and can change threshold decisions.
                # This is the same ATen op used by PyTorch 2.8 transformer.cpp.
                activated = torch.ops.aten._addmm_activation.default(
                    block.linear1.bias, normalized_ff.reshape(-1, heads * width),
                    block.linear1.weight.t(), use_gelu=True,
                ).reshape(batch, count, block.linear1.out_features)
            else:
                activated = block.activation(block.linear1(normalized_ff))
            h = h + block.linear2(activated)
        cache.length = end
        if last_only:
            h = h[:, -1]
        return self.head(self.norm(h))
