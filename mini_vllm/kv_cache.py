"""Paged KV-cache allocator with block-based memory management.

Implements the core memory management strategy from vLLM: physical GPU memory
is divided into fixed-size blocks, and each sequence maintains a block table
that maps logical block indices to physical block IDs. This eliminates
internal fragmentation from pre-allocating max-length KV buffers and enables
efficient memory sharing across sequences.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import torch

from mini_vllm.config import CacheConfig, ModelConfig


@dataclass
class PhysicalBlock:
    """A single physical block in GPU (or CPU) memory."""
    block_id: int
    block_size: int
    ref_count: int = 0
    is_allocated: bool = False

    def incr_ref(self) -> None:
        self.ref_count += 1

    def decr_ref(self) -> None:
        self.ref_count -= 1
        assert self.ref_count >= 0


class BlockAllocator:
    """Manages allocation and deallocation of physical blocks on a single
    device (GPU or CPU).

    Uses a free-list approach for O(1) allocation and deallocation.
    Tracks reference counts for copy-on-write sharing.
    """

    def __init__(self, num_blocks: int, block_size: int, device: str = "gpu"):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.device = device

        self.blocks: List[PhysicalBlock] = [
            PhysicalBlock(block_id=i, block_size=block_size)
            for i in range(num_blocks)
        ]
        self.free_list: deque[int] = deque(range(num_blocks))

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_list)

    @property
    def num_allocated_blocks(self) -> int:
        return self.num_blocks - self.num_free_blocks

    @property
    def utilization(self) -> float:
        if self.num_blocks == 0:
            return 0.0
        return self.num_allocated_blocks / self.num_blocks

    def allocate(self) -> int:
        """Allocate a single physical block. Returns block_id."""
        if not self.free_list:
            raise RuntimeError(
                f"Out of {self.device} blocks! "
                f"{self.num_blocks} blocks all allocated."
            )
        block_id = self.free_list.popleft()
        block = self.blocks[block_id]
        block.is_allocated = True
        block.ref_count = 1
        return block_id

    def free(self, block_id: int) -> None:
        """Decrement ref count; return to free list if zero."""
        block = self.blocks[block_id]
        block.decr_ref()
        if block.ref_count == 0:
            block.is_allocated = False
            self.free_list.append(block_id)

    def fork(self, block_id: int) -> int:
        """Create a shared reference (copy-on-write)."""
        self.blocks[block_id].incr_ref()
        return block_id

    def can_allocate(self, num_blocks: int = 1) -> bool:
        return self.num_free_blocks >= num_blocks

    def get_ref_count(self, block_id: int) -> int:
        return self.blocks[block_id].ref_count


class BlockSpaceManager:
    """Manages the mapping between logical blocks (per-sequence) and physical
    blocks (on GPU/CPU).

    Responsibilities:
    - Allocating blocks for new/growing sequences
    - Freeing blocks when sequences finish
    - Tracking which sequences can fit given available memory
    - Computing fragmentation metrics
    """

    def __init__(
        self,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        device: str = "cuda",
    ):
        self.block_size = cache_config.block_size
        self.num_gpu_blocks = cache_config.num_gpu_blocks or 256
        self.model_config = model_config

        self.gpu_allocator = BlockAllocator(
            num_blocks=self.num_gpu_blocks,
            block_size=self.block_size,
            device="gpu",
        )

        # Per-sequence block tables: seq_id -> list of physical block IDs
        self.block_tables: Dict[int, List[int]] = {}
        # Track how many tokens are used in the last block of each sequence
        self.last_block_usage: Dict[int, int] = {}

    def blocks_needed(self, num_tokens: int) -> int:
        """Number of blocks needed to store num_tokens of KV data."""
        return math.ceil(num_tokens / self.block_size)

    def can_allocate(self, num_tokens: int) -> bool:
        """Check if we can allocate blocks for a new sequence."""
        needed = self.blocks_needed(num_tokens)
        return self.gpu_allocator.can_allocate(needed)

    def allocate_seq(self, seq_id: int, num_tokens: int) -> List[int]:
        """Allocate blocks for a new sequence (typically during prefill)."""
        num_blocks = self.blocks_needed(num_tokens)
        block_table = []
        for _ in range(num_blocks):
            block_id = self.gpu_allocator.allocate()
            block_table.append(block_id)
        self.block_tables[seq_id] = block_table
        self.last_block_usage[seq_id] = num_tokens % self.block_size or self.block_size
        return block_table

    def append_token(self, seq_id: int) -> Optional[int]:
        """Called when a sequence generates one new token.

        If the last block is full, allocates a new block.
        Returns the new block_id if allocated, else None.
        """
        usage = self.last_block_usage.get(seq_id, 0)
        new_block_id = None

        if usage == self.block_size:
            # Last block is full, need a new one
            new_block_id = self.gpu_allocator.allocate()
            self.block_tables[seq_id].append(new_block_id)
            self.last_block_usage[seq_id] = 1
        else:
            self.last_block_usage[seq_id] = usage + 1

        return new_block_id

    def free_seq(self, seq_id: int) -> None:
        """Free all blocks for a finished sequence."""
        if seq_id not in self.block_tables:
            return
        for block_id in self.block_tables[seq_id]:
            self.gpu_allocator.free(block_id)
        del self.block_tables[seq_id]
        self.last_block_usage.pop(seq_id, None)

    def get_block_table(self, seq_id: int) -> List[int]:
        return self.block_tables.get(seq_id, [])

    def get_num_free_blocks(self) -> int:
        return self.gpu_allocator.num_free_blocks

    def get_utilization(self) -> float:
        return self.gpu_allocator.utilization

    def get_fragmentation_ratio(self) -> float:
        """Fraction of allocated token slots that are wasted (internal fragmentation).

        Internal fragmentation comes from partially-filled last blocks.
        """
        total_allocated_slots = self.gpu_allocator.num_allocated_blocks * self.block_size
        if total_allocated_slots == 0:
            return 0.0
        total_wasted = 0
        for seq_id, usage in self.last_block_usage.items():
            total_wasted += self.block_size - usage
        return total_wasted / total_allocated_slots


class KVCacheManager:
    """High-level KV-cache manager that owns the actual GPU tensors and
    the block space manager.

    The KV-cache is stored as two tensors per layer:
        key_cache:   [num_blocks, num_heads, block_size, head_dim]
        value_cache: [num_blocks, num_heads, block_size, head_dim]

    PagedAttention indexes into these using the block tables.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        device: str = "cuda",
        dtype: Optional[torch.dtype] = None,
    ):
        self.model_config = model_config
        self.cache_config = cache_config
        self.device = device
        self.dtype = dtype or torch.float16
        self.num_layers = model_config.num_layers
        self.num_heads = model_config.num_heads
        self.head_dim = model_config.head_dim
        self.block_size = cache_config.block_size

        if cache_config.num_gpu_blocks is None:
            cache_config.num_gpu_blocks = self._profile_num_blocks()

        self.num_blocks = cache_config.num_gpu_blocks
        self.block_manager = BlockSpaceManager(model_config, cache_config, device)

        self.key_caches: List[torch.Tensor] = []
        self.value_caches: List[torch.Tensor] = []
        self._allocate_cache_tensors()

    def _profile_num_blocks(self) -> int:
        """Estimate how many blocks fit in GPU memory."""
        if not torch.cuda.is_available():
            return 256
        total_mem = torch.cuda.get_device_properties(0).total_mem
        usable = int(total_mem * self.cache_config.gpu_memory_utilization)
        bytes_per_block = (
            2  # key + value
            * self.num_layers
            * self.num_heads
            * self.block_size
            * self.head_dim
            * 2  # float16 = 2 bytes
        )
        # Reserve ~30% for model weights and activations
        available = int(usable * 0.7)
        return max(available // bytes_per_block, 16)

    def _allocate_cache_tensors(self) -> None:
        """Pre-allocate the KV-cache tensors on device."""
        cache_shape = (
            self.num_blocks,
            self.num_heads,
            self.block_size,
            self.head_dim,
        )
        for _ in range(self.num_layers):
            if self.device == "cuda" and torch.cuda.is_available():
                k = torch.zeros(cache_shape, dtype=self.dtype, device=self.device)
                v = torch.zeros(cache_shape, dtype=self.dtype, device=self.device)
            else:
                k = torch.zeros(cache_shape, dtype=self.dtype, device="cpu")
                v = torch.zeros(cache_shape, dtype=self.dtype, device="cpu")
            self.key_caches.append(k)
            self.value_caches.append(v)

    def get_kv_cache(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.key_caches[layer_idx], self.value_caches[layer_idx]

    def store_kv(
        self,
        layer_idx: int,
        block_table: torch.Tensor,
        positions: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Scatter key/value data into the paged cache.

        Args:
            layer_idx: Which transformer layer.
            block_table: [batch_size, max_blocks] physical block IDs.
            positions: [batch_size, seq_len] token positions.
            keys: [batch_size, seq_len, num_heads, head_dim]
            values: [batch_size, seq_len, num_heads, head_dim]
        """
        k_cache = self.key_caches[layer_idx]
        v_cache = self.value_caches[layer_idx]

        batch_size, seq_len = positions.shape
        block_indices = positions // self.block_size  # logical block index
        block_offsets = positions % self.block_size   # offset within block

        for b in range(batch_size):
            for s in range(seq_len):
                logical_blk = block_indices[b, s].item()
                offset = block_offsets[b, s].item()
                if logical_blk < block_table.shape[1]:
                    physical_blk = block_table[b, logical_blk].item()
                    k_cache[physical_blk, :, offset, :] = keys[b, s]
                    v_cache[physical_blk, :, offset, :] = values[b, s]

    def fetch_kv(
        self,
        layer_idx: int,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather key/value data from the paged cache for attention.

        Args:
            layer_idx: Which transformer layer.
            block_table: [batch_size, max_blocks] physical block IDs.
            seq_lens: [batch_size] total tokens per sequence.

        Returns:
            keys:   [batch_size, max_seq_len, num_heads, head_dim]
            values: [batch_size, max_seq_len, num_heads, head_dim]
        """
        k_cache = self.key_caches[layer_idx]
        v_cache = self.value_caches[layer_idx]

        batch_size = block_table.shape[0]
        max_seq_len = seq_lens.max().item()
        device = k_cache.device

        keys = torch.zeros(
            batch_size, max_seq_len, self.num_heads, self.head_dim,
            dtype=self.dtype, device=device,
        )
        values = torch.zeros_like(keys)

        for b in range(batch_size):
            slen = seq_lens[b].item()
            for pos in range(slen):
                logical_blk = pos // self.block_size
                offset = pos % self.block_size
                if logical_blk < block_table.shape[1]:
                    physical_blk = block_table[b, logical_blk].item()
                    keys[b, pos] = k_cache[physical_blk, :, offset, :]
                    values[b, pos] = v_cache[physical_blk, :, offset, :]

        return keys, values

    def get_cache_stats(self) -> dict:
        return {
            "num_blocks": self.num_blocks,
            "num_free_blocks": self.block_manager.get_num_free_blocks(),
            "utilization": self.block_manager.get_utilization(),
            "fragmentation": self.block_manager.get_fragmentation_ratio(),
            "block_size": self.block_size,
            "bytes_per_block": (
                2 * self.num_heads * self.block_size * self.head_dim
                * self.key_caches[0].element_size()
            ),
            "total_cache_mb": sum(
                (k.nelement() + v.nelement()) * k.element_size()
                for k, v in zip(self.key_caches, self.value_caches)
            ) / (1024 * 1024),
        }
