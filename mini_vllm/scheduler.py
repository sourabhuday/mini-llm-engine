"""Request-level scheduler with continuous batching.

Unlike static batching (which waits for all sequences in a batch to finish),
continuous batching lets new requests join and finished requests leave at
every iteration. This maximizes GPU utilization by keeping the batch full.

The scheduler maintains three queues:
  - waiting:  requests that have arrived but haven't started prefill
  - running:  requests actively generating tokens
  - swapped:  requests preempted to CPU (if enabled)

Each step, the scheduler:
  1. Tries to promote waiting requests (prefill) into the running batch
  2. Ensures running requests have KV-cache blocks for the next token
  3. Preempts lowest-priority running requests if out of blocks
"""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, Dict, List, Optional, Set, Tuple

from mini_vllm.config import CacheConfig, ModelConfig, SchedulerConfig
from mini_vllm.kv_cache import BlockSpaceManager
from mini_vllm.request import (
    Request,
    SchedulerOutput,
    Sequence,
    SequenceStatus,
)


class Scheduler:
    def __init__(
        self,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        scheduler_config: SchedulerConfig,
    ):
        self.model_config = model_config
        self.cache_config = cache_config
        self.scheduler_config = scheduler_config

        self.block_manager = BlockSpaceManager(model_config, cache_config)

        self.waiting: Deque[Request] = deque()
        self.running: List[Request] = []
        self.swapped: Deque[Request] = deque()

        self._finished: List[Request] = []

    def add_request(self, request: Request) -> None:
        """Add a new request to the waiting queue."""
        self.waiting.append(request)

    def has_unfinished(self) -> bool:
        return len(self.waiting) > 0 or len(self.running) > 0 or len(self.swapped) > 0

    def get_num_unfinished(self) -> int:
        return len(self.waiting) + len(self.running) + len(self.swapped)

    def drain_finished(self) -> List[Request]:
        """Pop and return all finished requests since last drain."""
        finished = self._finished
        self._finished = []
        return finished

    def schedule(self) -> SchedulerOutput:
        """Run one scheduling iteration. Returns what to execute."""
        output = SchedulerOutput()

        # Phase 1: Handle currently running sequences (decode step).
        # Ensure each has a block for the next generated token.
        running_next: List[Request] = []
        preempted: List[Request] = []

        # Sort running by arrival time (FCFS priority for preemption)
        self.running.sort(key=lambda r: r.arrival_time)

        for request in self.running:
            seq = request.seq
            if seq is None or seq.is_finished():
                continue

            # Check if we can accommodate one more token
            usage = self.block_manager.last_block_usage.get(seq.seq_id, 0)
            needs_new_block = (usage == self.block_manager.block_size)

            if needs_new_block and not self.block_manager.gpu_allocator.can_allocate(1):
                # Must preempt — pick this request (lowest priority = earliest)
                self._preempt(request)
                preempted.append(request)
            else:
                running_next.append(request)

        self.running = running_next

        # Phase 2: Try to admit waiting requests (prefill)
        num_batched = len(self.running)  # each running req contributes 1 decode token
        budget_tokens = self.scheduler_config.max_num_batched_tokens - len(self.running)
        budget_seqs = self.scheduler_config.max_num_seqs - len(self.running)

        newly_admitted: List[Request] = []
        leftover: Deque[Request] = deque()

        while self.waiting and budget_seqs > 0 and budget_tokens > 0:
            request = self.waiting.popleft()
            prompt_len = request.num_prompt_tokens

            if prompt_len > budget_tokens:
                leftover.append(request)
                continue

            if not self.block_manager.can_allocate(prompt_len):
                leftover.append(request)
                break  # if largest can't fit, smaller ones likely can't either

            # Allocate blocks for the prompt
            block_table = self.block_manager.allocate_seq(
                request.seq.seq_id, prompt_len
            )
            request.seq.block_table = block_table
            request.seq.status = SequenceStatus.RUNNING
            request.seq.logical_token_blocks = self.block_manager.blocks_needed(prompt_len)

            newly_admitted.append(request)
            budget_tokens -= prompt_len
            budget_seqs -= 1

        # Put back requests that couldn't be scheduled
        leftover.extend(self.waiting)
        self.waiting = leftover

        # Build output
        output.prefill_requests = newly_admitted
        output.decode_requests = list(self.running)
        self.running.extend(newly_admitted)
        output.scheduled_requests = list(self.running)
        output.num_batched_tokens = (
            sum(r.num_prompt_tokens for r in newly_admitted) + len(output.decode_requests)
        )

        return output

    def update_after_step(self, request: Request, new_token_id: int) -> None:
        """Called after the model produces a token for this request."""
        seq = request.seq
        if seq is None:
            return

        is_first_token = seq.num_generated_tokens == 0
        seq.append_token(new_token_id)

        if is_first_token:
            request.metrics.first_token_time = time.monotonic()

        # Allocate a new block slot for the appended token
        self.block_manager.append_token(seq.seq_id)

        # Check stopping conditions
        request.metrics.num_generated_tokens = seq.num_generated_tokens

        if new_token_id in request.sampling_params.stop_token_ids:
            seq.status = SequenceStatus.FINISHED_EOS
        elif seq.num_generated_tokens >= request.sampling_params.max_tokens:
            seq.status = SequenceStatus.FINISHED_LENGTH
        elif seq.total_tokens >= self.model_config.max_seq_len:
            seq.status = SequenceStatus.FINISHED_STOPPED

        if seq.is_finished():
            request.metrics.finish_time = time.monotonic()
            self._free_request(request)
            self.running = [r for r in self.running if r.request_id != request.request_id]
            self._finished.append(request)

    def _preempt(self, request: Request) -> None:
        """Preempt a running request by freeing its blocks."""
        if request.seq is None:
            return
        request.metrics.preemptions += 1
        if self.scheduler_config.preemption_mode == "recompute":
            # Discard generated tokens; will re-prefill on next admission
            self.block_manager.free_seq(request.seq.seq_id)
            request.seq.output_token_ids.clear()
            request.seq.status = SequenceStatus.WAITING
            request.seq.block_table.clear()
            self.waiting.appendleft(request)
        else:
            # Swap mode: move to CPU (simplified — just mark as swapped)
            request.seq.status = SequenceStatus.SWAPPED
            self.swapped.append(request)

    def _free_request(self, request: Request) -> None:
        """Free all cache resources for a finished request."""
        if request.seq is not None:
            self.block_manager.free_seq(request.seq.seq_id)

    def get_stats(self) -> dict:
        return {
            "num_waiting": len(self.waiting),
            "num_running": len(self.running),
            "num_swapped": len(self.swapped),
            "gpu_cache_utilization": self.block_manager.get_utilization(),
            "gpu_cache_fragmentation": self.block_manager.get_fragmentation_ratio(),
            "gpu_free_blocks": self.block_manager.get_num_free_blocks(),
        }
