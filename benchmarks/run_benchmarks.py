"""Benchmark harness for the mini-vLLM inference engine.

Measures and compares:
  1. Throughput (tokens/sec) under varying concurrent load
  2. Latency (time-to-first-token, per-token, end-to-end)
  3. Memory efficiency (cache utilization, fragmentation)
  4. Static batching vs continuous batching
  5. Impact of CUDA graph capture on decode latency

Results are printed in tabular form and optionally plotted.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mini_vllm.config import (
    CacheConfig,
    EngineConfig,
    ModelConfig,
    SchedulerConfig,
)
from mini_vllm.engine import LLMEngine
from mini_vllm.request import Request, SamplingParams


@dataclass
class BenchmarkResult:
    name: str
    num_requests: int = 0
    total_prompt_tokens: int = 0
    total_generated_tokens: int = 0
    elapsed_seconds: float = 0.0
    throughput_tps: float = 0.0
    avg_ttft_ms: float = 0.0      # time to first token
    avg_per_token_ms: float = 0.0
    avg_e2e_latency_ms: float = 0.0
    p50_e2e_ms: float = 0.0
    p99_e2e_ms: float = 0.0
    cache_utilization: float = 0.0
    cache_fragmentation: float = 0.0
    peak_memory_mb: float = 0.0

    def summary(self) -> str:
        lines = [
            f"=== {self.name} ===",
            f"  Requests:          {self.num_requests}",
            f"  Prompt tokens:     {self.total_prompt_tokens}",
            f"  Generated tokens:  {self.total_generated_tokens}",
            f"  Elapsed:           {self.elapsed_seconds:.2f}s",
            f"  Throughput:        {self.throughput_tps:.1f} tokens/sec",
            f"  Avg TTFT:          {self.avg_ttft_ms:.2f} ms",
            f"  Avg per-token:     {self.avg_per_token_ms:.2f} ms",
            f"  Avg E2E latency:   {self.avg_e2e_latency_ms:.2f} ms",
            f"  P50 E2E:           {self.p50_e2e_ms:.2f} ms",
            f"  P99 E2E:           {self.p99_e2e_ms:.2f} ms",
            f"  Cache utilization: {self.cache_utilization:.1%}",
            f"  Cache fragment.:   {self.cache_fragmentation:.1%}",
            f"  Peak memory:       {self.peak_memory_mb:.1f} MB",
        ]
        return "\n".join(lines)


def generate_synthetic_requests(
    num_requests: int,
    vocab_size: int,
    prompt_len_range: Tuple[int, int] = (32, 128),
    max_gen_tokens: int = 64,
    seed: int = 42,
) -> List[Tuple[List[int], SamplingParams]]:
    """Generate synthetic requests with variable-length prompts."""
    rng = random.Random(seed)
    requests = []
    for _ in range(num_requests):
        prompt_len = rng.randint(*prompt_len_range)
        prompt = [rng.randint(3, vocab_size - 1) for _ in range(prompt_len)]
        params = SamplingParams(
            temperature=1.0,
            max_tokens=rng.randint(16, max_gen_tokens),
            stop_token_ids=[2],
        )
        requests.append((prompt, params))
    return requests


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = int(len(sorted_vals) * p / 100.0)
    idx = min(idx, len(sorted_vals) - 1)
    return sorted_vals[idx]


def run_continuous_batching_benchmark(
    config: EngineConfig,
    requests: List[Tuple[List[int], SamplingParams]],
    name: str = "Continuous Batching",
) -> BenchmarkResult:
    """Benchmark with continuous batching (the engine's default mode)."""
    engine = LLMEngine(config)

    # Submit all requests at once (simulates burst arrival)
    for prompt, params in requests:
        engine.add_request(prompt, params)

    start = time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    finished = engine.run_to_completion()
    elapsed = time.monotonic() - start

    # Collect per-request metrics
    ttfts = []
    per_tokens = []
    e2e_latencies = []
    total_gen = 0

    for req in finished:
        m = req.metrics
        total_gen += m.num_generated_tokens
        if m.time_to_first_token is not None:
            ttfts.append(m.time_to_first_token * 1000)
        if m.per_token_latency is not None:
            per_tokens.append(m.per_token_latency * 1000)
        if m.total_latency is not None:
            e2e_latencies.append(m.total_latency * 1000)

    peak_mem = 0.0
    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / (1024 * 1024)

    stats = engine.get_stats()

    return BenchmarkResult(
        name=name,
        num_requests=len(requests),
        total_prompt_tokens=stats["total_prompt_tokens"],
        total_generated_tokens=total_gen,
        elapsed_seconds=elapsed,
        throughput_tps=total_gen / elapsed if elapsed > 0 else 0,
        avg_ttft_ms=sum(ttfts) / len(ttfts) if ttfts else 0,
        avg_per_token_ms=sum(per_tokens) / len(per_tokens) if per_tokens else 0,
        avg_e2e_latency_ms=sum(e2e_latencies) / len(e2e_latencies) if e2e_latencies else 0,
        p50_e2e_ms=percentile(e2e_latencies, 50),
        p99_e2e_ms=percentile(e2e_latencies, 99),
        cache_utilization=stats["kv_cache"]["utilization"],
        cache_fragmentation=stats["kv_cache"]["fragmentation"],
        peak_memory_mb=peak_mem,
    )


def run_static_batching_benchmark(
    config: EngineConfig,
    requests: List[Tuple[List[int], SamplingParams]],
    batch_size: int = 8,
    name: str = "Static Batching",
) -> BenchmarkResult:
    """Simulates static batching: process requests in fixed-size batches,
    waiting for all in a batch to finish before starting the next.

    This demonstrates the throughput penalty of padding and idle GPU cycles.
    """
    total_gen = 0
    total_prompt = 0
    all_ttfts = []
    all_per_tokens = []
    all_e2e = []

    start = time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for batch_start in range(0, len(requests), batch_size):
        batch = requests[batch_start:batch_start + batch_size]

        # Fresh engine per batch (simulates static batching)
        engine = LLMEngine(config)
        for prompt, params in batch:
            engine.add_request(prompt, params)

        finished = engine.run_to_completion()

        for req in finished:
            m = req.metrics
            total_gen += m.num_generated_tokens
            total_prompt += m.num_prompt_tokens
            if m.time_to_first_token is not None:
                all_ttfts.append(m.time_to_first_token * 1000)
            if m.per_token_latency is not None:
                all_per_tokens.append(m.per_token_latency * 1000)
            if m.total_latency is not None:
                all_e2e.append(m.total_latency * 1000)

    elapsed = time.monotonic() - start

    peak_mem = 0.0
    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / (1024 * 1024)

    return BenchmarkResult(
        name=name,
        num_requests=len(requests),
        total_prompt_tokens=total_prompt,
        total_generated_tokens=total_gen,
        elapsed_seconds=elapsed,
        throughput_tps=total_gen / elapsed if elapsed > 0 else 0,
        avg_ttft_ms=sum(all_ttfts) / len(all_ttfts) if all_ttfts else 0,
        avg_per_token_ms=sum(all_per_tokens) / len(all_per_tokens) if all_per_tokens else 0,
        avg_e2e_latency_ms=sum(all_e2e) / len(all_e2e) if all_e2e else 0,
        p50_e2e_ms=percentile(all_e2e, 50),
        p99_e2e_ms=percentile(all_e2e, 99),
        cache_utilization=0.0,
        cache_fragmentation=0.0,
        peak_memory_mb=peak_mem,
    )


def run_block_size_sweep(
    base_config: EngineConfig,
    requests: List[Tuple[List[int], SamplingParams]],
    block_sizes: List[int] = None,
) -> List[BenchmarkResult]:
    """Sweep over different KV-cache block sizes to measure fragmentation trade-offs."""
    if block_sizes is None:
        block_sizes = [4, 8, 16, 32, 64]

    results = []
    for bs in block_sizes:
        cfg = EngineConfig(
            model=base_config.model,
            cache=CacheConfig(
                block_size=bs,
                num_gpu_blocks=base_config.cache.num_gpu_blocks,
            ),
            scheduler=base_config.scheduler,
            use_cuda_graph=False,
            device=base_config.device,
        )
        result = run_continuous_batching_benchmark(
            cfg, requests, name=f"Block size = {bs}"
        )
        results.append(result)
        print(result.summary())
        print()

    return results


def run_concurrency_sweep(
    config: EngineConfig,
    base_requests: List[Tuple[List[int], SamplingParams]],
    concurrency_levels: List[int] = None,
) -> List[BenchmarkResult]:
    """Measure throughput scaling with different numbers of concurrent requests."""
    if concurrency_levels is None:
        concurrency_levels = [1, 2, 4, 8, 16, 32]

    results = []
    for n in concurrency_levels:
        reqs = base_requests[:n]
        result = run_continuous_batching_benchmark(
            config, reqs, name=f"Concurrency = {n}"
        )
        results.append(result)
        print(result.summary())
        print()

    return results


def main():
    parser = argparse.ArgumentParser(description="Mini-vLLM Benchmark Suite")
    parser.add_argument("--num-requests", type=int, default=32)
    parser.add_argument("--prompt-len-min", type=int, default=32)
    parser.add_argument("--prompt-len-max", type=int, default=128)
    parser.add_argument("--max-gen-tokens", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-gpu-blocks", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["all"],
        choices=["all", "continuous", "static", "block_sweep", "concurrency"],
    )
    parser.add_argument("--output", type=str, default=None, help="JSON output file")
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU.")
        device = "cpu"

    config = EngineConfig(
        model=ModelConfig(
            vocab_size=32000,
            hidden_size=768,
            num_heads=12,
            num_layers=6,
            intermediate_size=3072,
            max_seq_len=2048,
        ),
        cache=CacheConfig(
            block_size=args.block_size,
            num_gpu_blocks=args.num_gpu_blocks,
        ),
        scheduler=SchedulerConfig(
            max_num_seqs=64,
            max_num_batched_tokens=2048,
        ),
        use_cuda_graph=False,  # start without for fair comparison
        device=device,
        seed=args.seed,
    )

    print(f"Device: {device}")
    print(f"Model: {config.model.num_layers}L / {config.model.num_heads}H / {config.model.hidden_size}D")
    print(f"Cache: {config.cache.num_gpu_blocks} blocks x {config.cache.block_size} tokens")
    print(f"Generating {args.num_requests} synthetic requests...")
    print()

    requests = generate_synthetic_requests(
        num_requests=args.num_requests,
        vocab_size=config.model.vocab_size,
        prompt_len_range=(args.prompt_len_min, args.prompt_len_max),
        max_gen_tokens=args.max_gen_tokens,
        seed=args.seed,
    )

    all_results = {}
    benchmarks = args.benchmarks
    run_all = "all" in benchmarks

    # --- Continuous vs Static batching ---
    if run_all or "continuous" in benchmarks:
        print("=" * 60)
        print("CONTINUOUS BATCHING")
        print("=" * 60)
        result = run_continuous_batching_benchmark(config, requests)
        print(result.summary())
        print()
        all_results["continuous"] = result

    if run_all or "static" in benchmarks:
        print("=" * 60)
        print("STATIC BATCHING (batch_size=8)")
        print("=" * 60)
        result = run_static_batching_benchmark(config, requests, batch_size=8)
        print(result.summary())
        print()
        all_results["static"] = result

    # --- Block size sweep ---
    if run_all or "block_sweep" in benchmarks:
        print("=" * 60)
        print("BLOCK SIZE SWEEP")
        print("=" * 60)
        block_results = run_block_size_sweep(config, requests[:16])
        all_results["block_sweep"] = block_results

    # --- Concurrency sweep ---
    if run_all or "concurrency" in benchmarks:
        print("=" * 60)
        print("CONCURRENCY SWEEP")
        print("=" * 60)
        conc_results = run_concurrency_sweep(config, requests)
        all_results["concurrency"] = conc_results

    # --- Summary comparison ---
    if "continuous" in all_results and "static" in all_results:
        c = all_results["continuous"]
        s = all_results["static"]
        print("=" * 60)
        print("COMPARISON: Continuous vs Static Batching")
        print("=" * 60)
        print(f"  {'Metric':<25} {'Continuous':>15} {'Static':>15} {'Speedup':>10}")
        print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*10}")
        speedup = c.throughput_tps / s.throughput_tps if s.throughput_tps > 0 else 0
        print(f"  {'Throughput (tok/s)':<25} {c.throughput_tps:>15.1f} {s.throughput_tps:>15.1f} {speedup:>9.2f}x")
        print(f"  {'Avg TTFT (ms)':<25} {c.avg_ttft_ms:>15.2f} {s.avg_ttft_ms:>15.2f}")
        print(f"  {'Avg per-token (ms)':<25} {c.avg_per_token_ms:>15.2f} {s.avg_per_token_ms:>15.2f}")
        print(f"  {'P99 E2E (ms)':<25} {c.p99_e2e_ms:>15.2f} {s.p99_e2e_ms:>15.2f}")
        print()

    if args.output:
        output_data = {}
        for key, val in all_results.items():
            if isinstance(val, list):
                output_data[key] = [vars(r) for r in val]
            else:
                output_data[key] = vars(val)
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
