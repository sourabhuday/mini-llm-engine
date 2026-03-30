"""
mini-vllm: A lightweight LLM inference engine with continuous batching,
paged KV-cache, and CUDA/HIP graph capture.
"""

__version__ = "0.1.0"

from mini_vllm.config import ModelConfig, CacheConfig, SchedulerConfig, EngineConfig
from mini_vllm.request import Request, SequenceStatus


def __getattr__(name: str):
    """Lazy import for torch-dependent modules."""
    if name == "LLMEngine":
        from mini_vllm.engine import LLMEngine
        return LLMEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ModelConfig",
    "CacheConfig",
    "SchedulerConfig",
    "EngineConfig",
    "Request",
    "SequenceStatus",
    "LLMEngine",
]
