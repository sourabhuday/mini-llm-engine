"""Main LLM inference engine orchestrating scheduler, model, KV-cache, and CUDA graphs.

The engine runs an iterative loop:
  1. Scheduler selects which requests to process (prefill + decode)
  2. Model runner executes the forward pass
  3. Sampler picks next tokens
  4. Scheduler updates state (append tokens, check stopping, free finished)
  5. Repeat until all requests are done

This is the user-facing entry point for the inference system.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from mini_vllm.config import EngineConfig, ModelConfig, CacheConfig, SchedulerConfig
from mini_vllm.cuda_graph import CUDAGraphRunner, EagerRunner
from mini_vllm.kv_cache import KVCacheManager
from mini_vllm.model import MiniGPT
from mini_vllm.request import Request, SamplingParams, SchedulerOutput, SequenceStatus
from mini_vllm.scheduler import Scheduler

logger = logging.getLogger(__name__)


class LLMEngine:
    """Lightweight LLM inference engine with continuous batching."""

    def __init__(self, config: EngineConfig):
        self.config = config
        self.device = config.device
        if self.device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU.")
            self.device = "cpu"

        self.dtype = getattr(torch, config.model.dtype)

        # Initialize model
        self.model = MiniGPT(config.model)
        self.model.to(device=self.device, dtype=self.dtype)
        self.model.eval()

        # Initialize KV-cache
        self.kv_cache_manager = KVCacheManager(
            config.model, config.cache, self.device, self.dtype
        )

        # Initialize scheduler (uses its own block manager)
        self.scheduler = Scheduler(
            config.model, config.cache, config.scheduler
        )

        # Initialize execution runner (CUDA graph or eager)
        if config.use_cuda_graph and self.device == "cuda":
            self.runner = CUDAGraphRunner(
                model=self.model,
                max_batch_size=config.cuda_graph_max_batch_size,
                supported_batch_sizes=config.cuda_graph_batch_sizes,
                device=self.device,
            )
            self._try_capture_graphs()
        else:
            self.runner = EagerRunner(self.model)

        self._request_counter = 0
        self._step_counter = 0

        # Metrics
        self._total_prompt_tokens = 0
        self._total_generated_tokens = 0
        self._start_time = None

        logger.info(
            f"Engine initialized: device={self.device}, "
            f"layers={config.model.num_layers}, "
            f"heads={config.model.num_heads}, "
            f"hidden={config.model.hidden_size}, "
            f"blocks={config.cache.num_gpu_blocks}, "
            f"block_size={config.cache.block_size}"
        )

    def _try_capture_graphs(self) -> None:
        """Attempt CUDA graph capture after initialization."""
        try:
            kv_caches = [
                self.kv_cache_manager.get_kv_cache(i)
                for i in range(self.config.model.num_layers)
            ]
            self.runner.warmup_and_capture(
                kv_caches=kv_caches,
                max_num_blocks=self.config.cache.max_num_blocks_per_seq,
                vocab_size=self.config.model.vocab_size,
                dtype=self.dtype,
            )
        except Exception as e:
            logger.warning(f"CUDA graph capture failed, using eager mode: {e}")
            self.runner = EagerRunner(self.model)

    def add_request(
        self,
        prompt_token_ids: List[int],
        sampling_params: Optional[SamplingParams] = None,
        request_id: Optional[str] = None,
    ) -> str:
        """Add a new inference request."""
        if request_id is None:
            request_id = f"req-{self._request_counter}"
        self._request_counter += 1

        request = Request(
            request_id=request_id,
            prompt_token_ids=prompt_token_ids,
            sampling_params=sampling_params or SamplingParams(),
        )
        self.scheduler.add_request(request)
        self._total_prompt_tokens += len(prompt_token_ids)
        return request_id

    def step(self) -> List[Request]:
        """Run one inference iteration.

        Returns list of requests that finished in this step.
        """
        if self._start_time is None:
            self._start_time = time.monotonic()

        self._step_counter += 1
        scheduler_output = self.scheduler.schedule()

        if scheduler_output.is_empty:
            return []

        # Execute prefill for new requests
        for request in scheduler_output.prefill_requests:
            self._execute_prefill(request)

        # Execute decode for ongoing requests
        if scheduler_output.decode_requests:
            self._execute_decode(scheduler_output.decode_requests)

        return self.scheduler.drain_finished()

    def _execute_prefill(self, request: Request) -> None:
        """Run prefill (prompt processing) for a single request."""
        seq = request.seq
        prompt_ids = seq.prompt_token_ids
        seq_len = len(prompt_ids)

        input_ids = torch.tensor(
            [prompt_ids], dtype=torch.long, device=self.device
        )
        positions = torch.arange(
            seq_len, dtype=torch.long, device=self.device
        ).unsqueeze(0)

        block_table = seq.block_table
        max_blocks = max(len(block_table), 1)
        block_table_tensor = torch.zeros(
            1, max_blocks, dtype=torch.long, device=self.device
        )
        for i, blk_id in enumerate(block_table):
            block_table_tensor[0, i] = blk_id

        seq_lens = torch.tensor([seq_len], dtype=torch.long, device=self.device)

        kv_caches = [
            self.kv_cache_manager.get_kv_cache(i)
            for i in range(self.config.model.num_layers)
        ]

        with torch.no_grad():
            logits = self.model(
                input_ids=input_ids,
                positions=positions,
                kv_caches=kv_caches,
                block_tables=block_table_tensor,
                seq_lens=seq_lens,
                is_prefill=True,
            )

        next_token = self.model.sample(
            logits,
            temperature=request.sampling_params.temperature,
            top_p=request.sampling_params.top_p,
            top_k=request.sampling_params.top_k,
        ).item()

        self.scheduler.update_after_step(request, next_token)
        self._total_generated_tokens += 1

    def _execute_decode(self, requests: List[Request]) -> None:
        """Run decode (one token generation) for a batch of requests."""
        batch_size = len(requests)
        if batch_size == 0:
            return

        input_ids_list = []
        positions_list = []
        block_tables_list = []
        seq_lens_list = []

        max_blocks = 0
        for request in requests:
            seq = request.seq
            max_blocks = max(max_blocks, len(seq.block_table))

        for request in requests:
            seq = request.seq
            input_ids_list.append(seq.get_last_token_id())
            positions_list.append(seq.total_tokens - 1)

            bt = seq.block_table
            padded_bt = bt + [0] * (max_blocks - len(bt))
            block_tables_list.append(padded_bt)
            seq_lens_list.append(seq.total_tokens)

        input_ids = torch.tensor(
            input_ids_list, dtype=torch.long, device=self.device
        ).unsqueeze(1)
        positions = torch.tensor(
            positions_list, dtype=torch.long, device=self.device
        ).unsqueeze(1)
        block_tables = torch.tensor(
            block_tables_list, dtype=torch.long, device=self.device
        )
        seq_lens = torch.tensor(
            seq_lens_list, dtype=torch.long, device=self.device
        )

        kv_caches = [
            self.kv_cache_manager.get_kv_cache(i)
            for i in range(self.config.model.num_layers)
        ]

        # Use graph runner (will use captured graph or fall back to eager)
        logits = self.runner.execute(
            input_ids=input_ids,
            positions=positions,
            kv_caches=kv_caches,
            block_tables=block_tables,
            seq_lens=seq_lens,
        )

        # Sample one token per request
        for i, request in enumerate(requests):
            request_logits = logits[i:i+1]
            next_token = self.model.sample(
                request_logits,
                temperature=request.sampling_params.temperature,
                top_p=request.sampling_params.top_p,
                top_k=request.sampling_params.top_k,
            ).item()

            self.scheduler.update_after_step(request, next_token)
            self._total_generated_tokens += 1

    def run_to_completion(self) -> List[Request]:
        """Run until all pending requests are finished. Returns all finished requests."""
        all_finished = []
        while self.scheduler.has_unfinished():
            finished = self.step()
            all_finished.extend(finished)
        return all_finished

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    def get_stats(self) -> dict:
        elapsed = time.monotonic() - self._start_time if self._start_time else 0
        return {
            "steps": self._step_counter,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_generated_tokens": self._total_generated_tokens,
            "elapsed_seconds": elapsed,
            "generation_throughput_tps": (
                self._total_generated_tokens / elapsed if elapsed > 0 else 0
            ),
            "scheduler": self.scheduler.get_stats(),
            "kv_cache": self.kv_cache_manager.get_cache_stats(),
            "runner": self.runner.get_stats(),
        }

    def reset(self) -> None:
        """Reset engine state (for benchmarking)."""
        self.scheduler = Scheduler(
            self.config.model, self.config.cache, self.config.scheduler
        )
        self._request_counter = 0
        self._step_counter = 0
        self._total_prompt_tokens = 0
        self._total_generated_tokens = 0
        self._start_time = None
        # Re-zero KV-cache tensors
        for k, v in zip(
            self.kv_cache_manager.key_caches,
            self.kv_cache_manager.value_caches,
        ):
            k.zero_()
            v.zero_()
