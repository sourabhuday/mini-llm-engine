"""Plotting utilities for benchmark results.

Generates comparison charts for:
  - Throughput across batching strategies
  - Latency distributions
  - Memory utilization vs block size
  - Concurrency scaling curves
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def plot_batching_comparison(
    continuous: dict,
    static: dict,
    output_path: str = "batching_comparison.png",
) -> None:
    """Bar chart comparing continuous vs static batching."""
    if not HAS_MPL:
        print("matplotlib not available, skipping plot.")
        return

    metrics = ["throughput_tps", "avg_ttft_ms", "avg_per_token_ms", "avg_e2e_latency_ms"]
    labels = ["Throughput\n(tok/s)", "Avg TTFT\n(ms)", "Avg Per-Token\n(ms)", "Avg E2E\n(ms)"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle("Continuous vs Static Batching", fontsize=14, fontweight="bold")

    colors = ["#2196F3", "#FF5722"]

    for ax, metric, label in zip(axes, metrics, labels):
        vals = [continuous.get(metric, 0), static.get(metric, 0)]
        bars = ax.bar(["Continuous", "Static"], vals, color=colors, width=0.5)
        ax.set_ylabel(label)
        ax.set_title(label.split("\n")[0])
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:.1f}", ha="center", va="bottom", fontsize=9,
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {output_path}")


def plot_block_size_sweep(
    results: List[dict],
    output_path: str = "block_size_sweep.png",
) -> None:
    """Fragmentation and throughput vs block size."""
    if not HAS_MPL:
        return

    block_sizes = []
    frags = []
    throughputs = []

    for r in results:
        name = r.get("name", "")
        bs = int(name.split("=")[-1].strip()) if "=" in name else 0
        block_sizes.append(bs)
        frags.append(r.get("cache_fragmentation", 0) * 100)
        throughputs.append(r.get("throughput_tps", 0))

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    color1 = "#2196F3"
    color2 = "#FF5722"

    ax1.bar(
        [x - 0.15 for x in range(len(block_sizes))],
        throughputs, width=0.3, color=color1, alpha=0.8, label="Throughput",
    )
    ax2.bar(
        [x + 0.15 for x in range(len(block_sizes))],
        frags, width=0.3, color=color2, alpha=0.8, label="Fragmentation",
    )

    ax1.set_xlabel("Block Size (tokens)")
    ax1.set_ylabel("Throughput (tokens/sec)", color=color1)
    ax2.set_ylabel("Fragmentation (%)", color=color2)
    ax1.set_xticks(range(len(block_sizes)))
    ax1.set_xticklabels(block_sizes)
    ax1.set_title("KV-Cache Block Size Trade-offs")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {output_path}")


def plot_concurrency_scaling(
    results: List[dict],
    output_path: str = "concurrency_scaling.png",
) -> None:
    """Throughput and latency vs concurrency level."""
    if not HAS_MPL:
        return

    concurrencies = []
    throughputs = []
    latencies = []

    for r in results:
        name = r.get("name", "")
        n = int(name.split("=")[-1].strip()) if "=" in name else 0
        concurrencies.append(n)
        throughputs.append(r.get("throughput_tps", 0))
        latencies.append(r.get("avg_e2e_latency_ms", 0))

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    color1 = "#4CAF50"
    color2 = "#FF9800"

    ax1.plot(concurrencies, throughputs, "o-", color=color1, linewidth=2, label="Throughput")
    ax2.plot(concurrencies, latencies, "s--", color=color2, linewidth=2, label="Avg E2E Latency")

    ax1.set_xlabel("Number of Concurrent Requests")
    ax1.set_ylabel("Throughput (tokens/sec)", color=color1)
    ax2.set_ylabel("Avg E2E Latency (ms)", color=color2)
    ax1.set_title("Concurrency Scaling")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {output_path}")


def plot_from_json(json_path: str, output_dir: str = ".") -> None:
    """Generate all plots from a benchmark results JSON file."""
    with open(json_path) as f:
        data = json.load(f)

    out = Path(output_dir)
    out.mkdir(exist_ok=True)

    if "continuous" in data and "static" in data:
        plot_batching_comparison(
            data["continuous"], data["static"],
            str(out / "batching_comparison.png"),
        )

    if "block_sweep" in data:
        plot_block_size_sweep(
            data["block_sweep"],
            str(out / "block_size_sweep.png"),
        )

    if "concurrency" in data:
        plot_concurrency_scaling(
            data["concurrency"],
            str(out / "concurrency_scaling.png"),
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plots.py <results.json> [output_dir]")
        sys.exit(1)
    json_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "."
    plot_from_json(json_path, output_dir)
