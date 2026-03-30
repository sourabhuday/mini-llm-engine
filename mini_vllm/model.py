"""Simple GPT-style transformer with PagedAttention KV-cache integration.

This model implements a decoder-only transformer that reads/writes KV data
through the paged cache manager rather than maintaining its own internal
KV buffers. This is the key architectural difference that enables vLLM's
memory efficiency.

Supports two execution modes:
  - Prefill:  processes the full prompt in one forward pass
  - Decode:   generates one token at a time using cached KVs
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_vllm.config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(self.weight.dtype)


class PagedAttention(nn.Module):
    """Multi-head attention that reads/writes through a paged KV-cache.

    During prefill: computes standard attention over all prompt tokens
    and stores the resulting KV pairs into the cache.

    During decode: reads cached KVs via block table, computes attention
    for a single new query token, and appends the new KV to the cache.
    """

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]],
        block_tables: Optional[torch.Tensor],
        seq_lens: Optional[torch.Tensor],
        is_prefill: bool = True,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)

        # Apply rotary-style positional encoding (simplified: additive)
        q = self._apply_pos(q, positions)
        k = self._apply_pos(k, positions)

        if kv_cache is not None and block_tables is not None and seq_lens is not None:
            k_cache, v_cache = kv_cache
            self._write_to_cache(k_cache, v_cache, block_tables, positions, k, v)

            if not is_prefill:
                # Decode: gather full KV history from cache
                k_full, v_full = self._read_from_cache(
                    k_cache, v_cache, block_tables, seq_lens
                )
                attn_output = self._attention(q, k_full, v_full, seq_lens)
            else:
                # Prefill: standard causal self-attention over the prompt
                attn_output = self._causal_attention(q, k, v)
        else:
            attn_output = self._causal_attention(q, k, v)

        attn_output = attn_output.reshape(batch_size, seq_len, self.hidden_size)
        return self.o_proj(attn_output)

    def _apply_pos(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Simplified positional encoding (sinusoidal additive, applied to hidden dim)."""
        batch_size, seq_len, num_heads, head_dim = x.shape
        pos = positions.unsqueeze(-1).unsqueeze(-1).float()  # [B, S, 1, 1]
        dim_idx = torch.arange(head_dim, device=x.device, dtype=torch.float32)
        freq = 1.0 / (10000.0 ** (dim_idx / head_dim))
        angles = pos * freq  # [B, S, 1, head_dim]
        # Add sin/cos positional signal
        x = x + (torch.sin(angles) * 0.1).to(x.dtype)
        return x

    def _write_to_cache(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_tables: torch.Tensor,
        positions: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Scatter KV into the paged cache (vectorized per-batch)."""
        block_size = k_cache.shape[2]
        batch_size, seq_len = positions.shape

        block_indices = positions // block_size
        block_offsets = positions % block_size

        for b in range(batch_size):
            for s in range(seq_len):
                blk_idx = block_indices[b, s].item()
                offset = block_offsets[b, s].item()
                if blk_idx < block_tables.shape[1]:
                    phys_blk = block_tables[b, blk_idx].item()
                    k_cache[phys_blk, :, offset, :] = keys[b, s].transpose(0, 1) \
                        if keys.dim() == 4 else keys[b, s]
                    v_cache[phys_blk, :, offset, :] = values[b, s].transpose(0, 1) \
                        if values.dim() == 4 else values[b, s]

    def _read_from_cache(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather full KV history from paged cache."""
        block_size = k_cache.shape[2]
        batch_size = block_tables.shape[0]
        max_seq_len = seq_lens.max().item()
        device = k_cache.device

        k_out = torch.zeros(
            batch_size, max_seq_len, self.num_heads, self.head_dim,
            dtype=k_cache.dtype, device=device,
        )
        v_out = torch.zeros_like(k_out)

        for b in range(batch_size):
            for pos in range(seq_lens[b].item()):
                blk_idx = pos // block_size
                offset = pos % block_size
                if blk_idx < block_tables.shape[1]:
                    phys_blk = block_tables[b, blk_idx].item()
                    # cache shape: [num_blocks, num_heads, block_size, head_dim]
                    k_out[b, pos] = k_cache[phys_blk, :, offset, :].transpose(0, 1) \
                        if k_cache[phys_blk, :, offset, :].shape[0] == self.num_heads \
                        else k_cache[phys_blk, :, offset, :]
                    v_out[b, pos] = v_cache[phys_blk, :, offset, :].transpose(0, 1) \
                        if v_cache[phys_blk, :, offset, :].shape[0] == self.num_heads \
                        else v_cache[phys_blk, :, offset, :]

        return k_out, v_out

    def _causal_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Standard causal (masked) self-attention for prefill."""
        # q, k, v: [B, S, H, D]
        q = q.transpose(1, 2)  # [B, H, S, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        seq_len = scores.shape[-1]
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=scores.device, dtype=torch.bool),
            diagonal=1,
        )
        scores.masked_fill_(mask, float("-inf"))
        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        output = torch.matmul(attn_weights, v)
        return output.transpose(1, 2)  # [B, S, H, D]

    def _attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Attention for decode: query is single token, KV is full history."""
        q = q.transpose(1, 2)  # [B, H, 1, D]
        k = k.transpose(1, 2)  # [B, H, S, D]
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if seq_lens is not None:
            batch_size = scores.shape[0]
            max_len = scores.shape[-1]
            for b in range(batch_size):
                if seq_lens[b] < max_len:
                    scores[b, :, :, seq_lens[b]:] = float("-inf")

        attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        output = torch.matmul(attn_weights, v)
        return output.transpose(1, 2)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.attention = PagedAttention(config, layer_idx)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size, bias=False),
            nn.SiLU(),
            nn.Linear(config.intermediate_size, config.hidden_size, bias=False),
        )
        self.norm1 = RMSNorm(config.hidden_size)
        self.norm2 = RMSNorm(config.hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]],
        block_tables: Optional[torch.Tensor],
        seq_lens: Optional[torch.Tensor],
        is_prefill: bool = True,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = self.attention(
            hidden_states, positions, kv_cache, block_tables, seq_lens, is_prefill
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.norm2(hidden_states)
        hidden_states = self.feed_forward(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class MiniGPT(nn.Module):
    """A small GPT-style model for demonstrating paged inference."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            TransformerBlock(config, i) for i in range(config.num_layers)
        ])
        self.norm = RMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        block_tables: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        is_prefill: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            input_ids:    [batch_size, seq_len]
            positions:    [batch_size, seq_len]
            kv_caches:    list of (key_cache, value_cache) per layer
            block_tables: [batch_size, max_num_blocks]
            seq_lens:     [batch_size] total seq lengths
            is_prefill:   True for prompt processing, False for decode

        Returns:
            logits: [batch_size, seq_len, vocab_size]
        """
        hidden_states = self.embed_tokens(input_ids)

        for i, layer in enumerate(self.layers):
            kv = kv_caches[i] if kv_caches is not None else None
            hidden_states = layer(
                hidden_states, positions, kv, block_tables, seq_lens, is_prefill
            )

        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)
        return logits

    def sample(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
    ) -> torch.Tensor:
        """Sample next token from logits (last position)."""
        # Take logits at the last position
        next_logits = logits[:, -1, :]  # [batch_size, vocab_size]

        if temperature <= 0:
            return next_logits.argmax(dim=-1)

        next_logits = next_logits / temperature

        if top_k > 0:
            top_k = min(top_k, next_logits.shape[-1])
            vals, _ = torch.topk(next_logits, top_k, dim=-1)
            next_logits[next_logits < vals[:, -1:]] = float("-inf")

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
            cumulative_probs = torch.cumsum(
                F.softmax(sorted_logits, dim=-1), dim=-1
            )
            mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
            sorted_logits[mask] = float("-inf")
            next_logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

        probs = F.softmax(next_logits, dim=-1, dtype=torch.float32)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)
