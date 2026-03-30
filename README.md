# Mini LLM Inference Engine (vLLM-inspired)

A lightweight LLM inference engine built with PyTorch, implementing the core systems-level optimizations from [vLLM](https://github.com/vllm-project/vllm): **continuous batching**, **paged KV-cache**, **dynamic scheduling**, and **CUDA/HIP graph capture**.

## Architecture

```
┌─────────────────────────────────────────────────┐
│                   LLMEngine                      │
│                                                  │
│  ┌────────────┐  ┌──────────────┐  ┌──────────┐ │
│  │  Scheduler  │  │  KV-Cache    │  │  Model   │ │
│  │             │  │  Manager     │  │ (MiniGPT)│ │
│  │ - waiting   │  │              │  │          │ │
│  │ - running   │  │ ┌──────────┐ │  │ Paged    │ │
│  │ - swapped   │  │ │  Block   │ │  │ Attention│ │
│  │             │  │ │ Allocator│ │  │          │ │
│  │ continuous  │  │ │          │ │  └──────────┘ │
│  │ batching    │  │ │ free list│ │               │
│  └──────┬─────┘  │ │ ref count│ │  ┌──────────┐ │
│         │        │ └──────────┘ │  │  CUDA    │ │
│         │        │              │  │  Graph   │ │
│         ▼        │ block tables │  │  Runner  │ │
│  ┌─────────────┐ │ per sequence │  │          │ │
│  │SchedulerOut │ └──────────────┘  └──────────┘ │
│  │ prefill[]   │                                 │
│  │ decode[]    │                                 │
│  └─────────────┘                                 │
└─────────────────────────────────────────────────┘
```

## Key Components

### Paged KV-Cache (`kv_cache.py`)
- **Block-based memory management**: GPU memory divided into fixed-size blocks (default 16 tokens each)
- **Block table indirection**: Each sequence maps logical blocks to physical blocks, eliminating pre-allocation waste
- **Reference-counted free list**: O(1) allocation/deallocation with copy-on-write support
- **Fragmentation tracking**: Monitors internal fragmentation from partially-filled tail blocks

### Continuous Batching Scheduler (`scheduler.py`)
- **Three-queue architecture**: waiting → running → finished (with optional swap)
- **Per-iteration scheduling**: New requests can join and finished requests can leave at every step
- **Token budget enforcement**: Limits total tokens per iteration for predictable latency
- **Preemption support**: Evicts lowest-priority sequences when memory is exhausted (recompute or swap mode)

### CUDA/HIP Graph Capture (`cuda_graph.py`)
- **Pre-captured decode graphs**: Records the decode kernel sequence for fixed batch sizes (1, 2, 4, 8, 16, 32)
- **Batch padding**: Pads to next supported size at runtime for graph replay
- **Eager fallback**: Transparently falls back for unsupported sizes or prefill
- **Works on ROCm**: HIP's CUDA graph API is fully supported

### Transformer Model (`model.py`)
- **PagedAttention integration**: Reads/writes KV data through the paged cache (no internal KV buffers)
- **Dual-mode execution**: Prefill (full causal attention) and decode (single-query against cached KV)
- **Configurable architecture**: GPT-2 style with RMSNorm, SiLU MLP, sinusoidal positional encoding

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the demo
python examples/demo.py

# Run benchmarks
python benchmarks/run_benchmarks.py --num-requests 32 --device cuda

# Run benchmarks with JSON output for plotting
python benchmarks/run_benchmarks.py --output results.json
python benchmarks/plots.py results.json ./plots/
```

## Benchmark Suite

The benchmark harness (`benchmarks/run_benchmarks.py`) measures:

| Benchmark | What it measures |
|-----------|-----------------|
| **Continuous vs Static Batching** | Throughput and latency advantage of continuous batching |
| **Block Size Sweep** | Fragmentation vs memory efficiency trade-offs across block sizes |
| **Concurrency Scaling** | Throughput and tail latency under increasing concurrent load |

### Metrics Collected
- **Throughput**: Generated tokens per second
- **TTFT**: Time to first token (prefill latency)
- **Per-token latency**: Average decode step time
- **E2E latency**: Total request completion time (P50, P99)
- **Cache utilization**: Fraction of allocated blocks in use
- **Fragmentation**: Wasted slots from partially-filled blocks

## Design Decisions

**Why paged KV-cache?** Traditional inference pre-allocates max-length KV buffers per sequence. With 2048-token contexts and 32 concurrent sequences, this wastes massive GPU memory on padding. Paged allocation grows incrementally, achieving near-optimal utilization.

**Why continuous batching?** Static batching waits for the longest sequence in a batch to finish before admitting new work. With variable-length outputs, this leaves the GPU idle. Continuous batching fills gaps immediately, sustaining higher throughput.

**Why CUDA graphs for decode?** Decode steps are compute-light (single token per sequence) but launch many small kernels. CUDA graph capture records the kernel sequence once and replays it, eliminating per-step CPU overhead that dominates at small batch sizes.

## Project Structure

```
mini-llm-engine/
├── mini_vllm/
│   ├── __init__.py          # Package exports
│   ├── config.py            # Configuration dataclasses
│   ├── request.py           # Request, Sequence, SamplingParams
│   ├── kv_cache.py          # Paged KV-cache allocator + manager
│   ├── scheduler.py         # Continuous batching scheduler
│   ├── model.py             # GPT-style model with PagedAttention
│   ├── cuda_graph.py        # CUDA/HIP graph capture for decode
│   └── engine.py            # Main inference engine
├── benchmarks/
│   ├── run_benchmarks.py    # Benchmark harness
│   └── plots.py             # Visualization utilities
├── examples/
│   └── demo.py              # Quick-start demo
├── requirements.txt
└── README.md
```
