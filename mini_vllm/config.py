"""Configuration classes for the mini-vLLM engine."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """Configuration for the transformer model."""
    vocab_size: int = 32000
    hidden_size: int = 768
    num_heads: int = 12
    num_layers: int = 12
    intermediate_size: int = 3072
    max_seq_len: int = 2048
    dtype: str = "float16"

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    def num_kv_heads(self) -> int:
        return self.num_heads


@dataclass
class CacheConfig:
    """Configuration for the paged KV-cache."""
    block_size: int = 16  # tokens per block
    num_gpu_blocks: Optional[int] = None  # auto-profiled if None
    max_num_blocks_per_seq: int = 128
    gpu_memory_utilization: float = 0.90
    swap_space_gb: float = 0.0  # CPU swap (0 = disabled)

    @property
    def max_seq_len_in_blocks(self) -> int:
        return self.max_num_blocks_per_seq

    def tokens_capacity(self, num_blocks: int) -> int:
        return num_blocks * self.block_size


@dataclass
class SchedulerConfig:
    """Configuration for the request scheduler."""
    max_num_seqs: int = 64          # max concurrent sequences in a batch
    max_num_batched_tokens: int = 2048  # max tokens per iteration
    max_paddings: int = 256
    policy: str = "fcfs"            # 'fcfs' or 'priority'
    preemption_mode: str = "recompute"  # 'recompute' or 'swap'
    delay_factor: float = 0.0


@dataclass
class EngineConfig:
    """Top-level engine configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    use_cuda_graph: bool = True
    cuda_graph_max_batch_size: int = 32
    cuda_graph_batch_sizes: list = field(
        default_factory=lambda: [1, 2, 4, 8, 16, 32]
    )
    seed: int = 42
    device: str = "cuda"

    @classmethod
    def small(cls) -> "EngineConfig":
        """A small config for testing (GPT-2 small scale)."""
        return cls(
            model=ModelConfig(
                vocab_size=32000,
                hidden_size=768,
                num_heads=12,
                num_layers=12,
                intermediate_size=3072,
                max_seq_len=2048,
            ),
            cache=CacheConfig(block_size=16, num_gpu_blocks=512),
            scheduler=SchedulerConfig(max_num_seqs=32, max_num_batched_tokens=1024),
        )

    @classmethod
    def tiny(cls) -> "EngineConfig":
        """Minimal config for unit tests."""
        return cls(
            model=ModelConfig(
                vocab_size=256,
                hidden_size=128,
                num_heads=4,
                num_layers=2,
                intermediate_size=512,
                max_seq_len=256,
            ),
            cache=CacheConfig(block_size=8, num_gpu_blocks=64),
            scheduler=SchedulerConfig(max_num_seqs=8, max_num_batched_tokens=128),
            use_cuda_graph=False,
        )
