"""Request and sequence data structures for inference scheduling."""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from typing import List, Optional


class SequenceStatus(enum.Enum):
    WAITING = "waiting"
    RUNNING = "running"
    SWAPPED = "swapped"
    FINISHED_STOPPED = "finished_stopped"
    FINISHED_LENGTH = "finished_length"
    FINISHED_EOS = "finished_eos"

    @staticmethod
    def is_finished(status: "SequenceStatus") -> bool:
        return status in (
            SequenceStatus.FINISHED_STOPPED,
            SequenceStatus.FINISHED_LENGTH,
            SequenceStatus.FINISHED_EOS,
        )


@dataclass
class Sequence:
    """A single sequence being generated (one beam in beam search, or the
    sole sequence for greedy/sampling)."""

    seq_id: int
    prompt_token_ids: List[int]
    output_token_ids: List[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    logical_token_blocks: int = 0

    # Block table: maps logical block index -> physical block id
    block_table: List[int] = field(default_factory=list)

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_generated_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def total_tokens(self) -> int:
        return self.num_prompt_tokens + self.num_generated_tokens

    def all_token_ids(self) -> List[int]:
        return self.prompt_token_ids + self.output_token_ids

    def append_token(self, token_id: int) -> None:
        self.output_token_ids.append(token_id)

    def is_finished(self) -> bool:
        return SequenceStatus.is_finished(self.status)

    def get_last_token_id(self) -> int:
        if self.output_token_ids:
            return self.output_token_ids[-1]
        return self.prompt_token_ids[-1]


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 256
    stop_token_ids: List[int] = field(default_factory=lambda: [2])  # EOS
    repetition_penalty: float = 1.0


@dataclass
class RequestMetrics:
    arrival_time: float = 0.0
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None
    num_prompt_tokens: int = 0
    num_generated_tokens: int = 0
    preemptions: int = 0

    @property
    def time_to_first_token(self) -> Optional[float]:
        if self.first_token_time is not None:
            return self.first_token_time - self.arrival_time
        return None

    @property
    def total_latency(self) -> Optional[float]:
        if self.finish_time is not None:
            return self.finish_time - self.arrival_time
        return None

    @property
    def per_token_latency(self) -> Optional[float]:
        total = self.total_latency
        if total is not None and self.num_generated_tokens > 0:
            return total / self.num_generated_tokens
        return None


@dataclass
class Request:
    """A user request containing one or more sequences."""

    request_id: str
    prompt_token_ids: List[int]
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    arrival_time: float = field(default_factory=time.monotonic)
    metrics: RequestMetrics = field(default_factory=RequestMetrics)

    # The primary sequence for this request
    seq: Optional[Sequence] = field(default=None, init=False)
    _seq_counter: int = field(default=0, init=False)

    def __post_init__(self):
        self.metrics.arrival_time = self.arrival_time
        self.metrics.num_prompt_tokens = len(self.prompt_token_ids)
        self.seq = Sequence(
            seq_id=self._next_seq_id(),
            prompt_token_ids=list(self.prompt_token_ids),
        )

    def _next_seq_id(self) -> int:
        sid = self._seq_counter
        self._seq_counter += 1
        return sid

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def is_finished(self) -> bool:
        return self.seq is not None and self.seq.is_finished()

    def get_output_len(self) -> int:
        if self.seq is None:
            return 0
        return self.seq.num_generated_tokens


@dataclass
class SchedulerOutput:
    """What the scheduler decided for one iteration."""
    scheduled_requests: List[Request] = field(default_factory=list)
    blocks_to_swap_in: List = field(default_factory=list)
    blocks_to_swap_out: List = field(default_factory=list)
    num_batched_tokens: int = 0

    # Partitioned into prefill vs decode for the model runner
    prefill_requests: List[Request] = field(default_factory=list)
    decode_requests: List[Request] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return len(self.scheduled_requests) == 0

    @property
    def num_prefill_tokens(self) -> int:
        return sum(r.num_prompt_tokens for r in self.prefill_requests)

    @property
    def num_decode_tokens(self) -> int:
        return len(self.decode_requests)
