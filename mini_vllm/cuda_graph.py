"""CUDA/HIP graph capture for decode-phase execution.

During decode, each iteration processes exactly 1 token per sequence,
making the computation pattern highly repetitive and predictable. By
capturing the decode step as a CUDA graph, we eliminate kernel launch
overhead, driver-side scheduling, and CPU-GPU synchronization costs.

Strategy:
  - Pre-capture graphs for a set of supported batch sizes (e.g., 1,2,4,8,16,32)
  - At runtime, pad the actual batch to the next supported size
  - Replay the captured graph instead of re-launching kernels
  - Fall back to eager execution for unsupported sizes or prefill
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class CUDAGraphRunner:
    """Manages CUDA/HIP graph capture and replay for a model's decode step."""

    def __init__(
        self,
        model: nn.Module,
        max_batch_size: int = 32,
        supported_batch_sizes: Optional[List[int]] = None,
        device: str = "cuda",
    ):
        self.model = model
        self.device = device
        self.max_batch_size = max_batch_size
        self.supported_batch_sizes = sorted(
            supported_batch_sizes or [1, 2, 4, 8, 16, 32]
        )

        self._graphs: Dict[int, torch.cuda.CUDAGraph] = {}
        # Static input/output buffers for each captured batch size
        self._input_buffers: Dict[int, Dict[str, torch.Tensor]] = {}
        self._output_buffers: Dict[int, torch.Tensor] = {}

        self._is_available = self._check_availability()
        self._is_captured = False

    def _check_availability(self) -> bool:
        """Check if CUDA/HIP graphs are available."""
        if not torch.cuda.is_available():
            logger.info("CUDA not available; graph capture disabled.")
            return False
        try:
            # HIP (ROCm) also supports CUDA graphs via the HIP API
            major, _ = torch.cuda.get_device_capability()
            if major < 7:
                logger.info(f"GPU compute capability {major}.x < 7.0; graphs may not work.")
                return False
        except Exception:
            pass
        return True

    @property
    def is_available(self) -> bool:
        return self._is_available

    @property
    def is_captured(self) -> bool:
        return self._is_captured

    def get_padded_batch_size(self, actual_batch_size: int) -> Optional[int]:
        """Find the smallest supported batch size >= actual."""
        for bs in self.supported_batch_sizes:
            if bs >= actual_batch_size:
                return bs
        return None

    def warmup_and_capture(
        self,
        kv_caches: List[Tuple[torch.Tensor, torch.Tensor]],
        max_num_blocks: int,
        vocab_size: int,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        """Capture CUDA graphs for all supported batch sizes.

        Must be called after model and KV-cache are initialized.
        Uses dummy inputs to trace the execution graph.
        """
        if not self._is_available:
            logger.warning("Skipping graph capture: CUDA not available.")
            return

        logger.info(f"Capturing CUDA graphs for batch sizes: {self.supported_batch_sizes}")
        device = self.device

        for batch_size in self.supported_batch_sizes:
            if batch_size > self.max_batch_size:
                break

            # Create static input buffers (decode: seq_len=1 per request)
            input_ids = torch.zeros(
                batch_size, 1, dtype=torch.long, device=device
            )
            positions = torch.zeros(
                batch_size, 1, dtype=torch.long, device=device
            )
            block_tables = torch.zeros(
                batch_size, max_num_blocks, dtype=torch.long, device=device
            )
            seq_lens = torch.ones(batch_size, dtype=torch.long, device=device)

            self._input_buffers[batch_size] = {
                "input_ids": input_ids,
                "positions": positions,
                "block_tables": block_tables,
                "seq_lens": seq_lens,
            }

            # Warmup: run model eagerly a few times to stabilize memory
            for _ in range(3):
                with torch.no_grad():
                    _ = self.model(
                        input_ids=input_ids,
                        positions=positions,
                        kv_caches=kv_caches,
                        block_tables=block_tables,
                        seq_lens=seq_lens,
                        is_prefill=False,
                    )

            torch.cuda.synchronize()

            # Capture
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                with torch.no_grad():
                    output = self.model(
                        input_ids=input_ids,
                        positions=positions,
                        kv_caches=kv_caches,
                        block_tables=block_tables,
                        seq_lens=seq_lens,
                        is_prefill=False,
                    )

            self._graphs[batch_size] = graph
            self._output_buffers[batch_size] = output
            logger.info(f"  Captured graph for batch_size={batch_size}")

        self._is_captured = True
        torch.cuda.synchronize()
        logger.info("CUDA graph capture complete.")

    def execute(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: List[Tuple[torch.Tensor, torch.Tensor]],
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Execute the decode step via graph replay.

        Copies real inputs into static buffers, replays the graph,
        and returns the output (sliced to actual batch size).

        Falls back to eager execution if no graph is captured for this size.
        """
        actual_batch_size = input_ids.shape[0]
        padded_bs = self.get_padded_batch_size(actual_batch_size)

        if not self._is_captured or padded_bs is None or padded_bs not in self._graphs:
            # Fallback to eager
            with torch.no_grad():
                return self.model(
                    input_ids=input_ids,
                    positions=positions,
                    kv_caches=kv_caches,
                    block_tables=block_tables,
                    seq_lens=seq_lens,
                    is_prefill=False,
                )

        buffers = self._input_buffers[padded_bs]

        # Copy real data into static buffers (zero-padded)
        buffers["input_ids"].zero_()
        buffers["input_ids"][:actual_batch_size] = input_ids

        buffers["positions"].zero_()
        buffers["positions"][:actual_batch_size] = positions

        buffers["block_tables"].zero_()
        bt_cols = min(block_tables.shape[1], buffers["block_tables"].shape[1])
        buffers["block_tables"][:actual_batch_size, :bt_cols] = block_tables[:, :bt_cols]

        buffers["seq_lens"].zero_()
        buffers["seq_lens"][:actual_batch_size] = seq_lens

        # Replay
        self._graphs[padded_bs].replay()

        # Slice output to actual batch size
        return self._output_buffers[padded_bs][:actual_batch_size]

    def get_stats(self) -> dict:
        return {
            "available": self._is_available,
            "captured": self._is_captured,
            "supported_batch_sizes": self.supported_batch_sizes,
            "captured_sizes": list(self._graphs.keys()),
            "num_graphs": len(self._graphs),
        }


class EagerRunner:
    """Fallback runner that always executes eagerly (no graph capture).
    Same interface as CUDAGraphRunner for uniform engine integration."""

    def __init__(self, model: nn.Module):
        self.model = model

    @property
    def is_available(self) -> bool:
        return True

    @property
    def is_captured(self) -> bool:
        return False

    def warmup_and_capture(self, *args, **kwargs) -> None:
        pass

    def execute(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: List[Tuple[torch.Tensor, torch.Tensor]],
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            return self.model(
                input_ids=input_ids,
                positions=positions,
                kv_caches=kv_caches,
                block_tables=block_tables,
                seq_lens=seq_lens,
                is_prefill=False,
            )

    def get_padded_batch_size(self, actual_batch_size: int) -> int:
        return actual_batch_size

    def get_stats(self) -> dict:
        return {"available": True, "captured": False, "mode": "eager"}
