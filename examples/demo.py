"""Quick demo of the mini-vLLM inference engine.

Shows:
  1. Engine initialization with a tiny model
  2. Submitting multiple variable-length requests
  3. Continuous batching execution
  4. Per-request metrics and engine stats
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from mini_vllm.config import EngineConfig, ModelConfig, CacheConfig, SchedulerConfig
from mini_vllm.engine import LLMEngine
from mini_vllm.request import SamplingParams


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    config = EngineConfig(
        model=ModelConfig(
            vocab_size=1000,
            hidden_size=256,
            num_heads=4,
            num_layers=4,
            intermediate_size=1024,
            max_seq_len=512,
        ),
        cache=CacheConfig(block_size=16, num_gpu_blocks=128),
        scheduler=SchedulerConfig(max_num_seqs=16, max_num_batched_tokens=512),
        use_cuda_graph=False,
        device=device,
    )

    print("Initializing engine...")
    engine = LLMEngine(config)
    print("Engine ready.\n")

    # Submit requests with different prompt lengths
    prompts = [
        [10, 20, 30, 40, 50, 60, 70, 80],                    # 8 tokens
        [100, 200, 300, 400, 500, 600, 700, 800, 900, 100,    # 16 tokens
         110, 120, 130, 140, 150, 160],
        [5, 15, 25, 35],                                       # 4 tokens
        [42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53],    # 12 tokens
    ]

    for i, prompt in enumerate(prompts):
        params = SamplingParams(temperature=0.8, max_tokens=32, stop_token_ids=[2])
        req_id = engine.add_request(prompt, params, request_id=f"demo-{i}")
        print(f"Submitted {req_id}: {len(prompt)} prompt tokens, max_gen=32")

    print(f"\nRunning inference with continuous batching...\n")

    step = 0
    all_finished = []
    while engine.has_unfinished():
        finished = engine.step()
        step += 1
        if finished:
            for req in finished:
                all_finished.append(req)
                m = req.metrics
                print(
                    f"  [{req.request_id}] finished: "
                    f"{m.num_generated_tokens} tokens, "
                    f"TTFT={m.time_to_first_token:.4f}s, "
                    f"E2E={m.total_latency:.4f}s"
                )

    print(f"\nCompleted {len(all_finished)} requests in {step} steps.\n")

    stats = engine.get_stats()
    print("Engine Stats:")
    print(f"  Total prompt tokens:     {stats['total_prompt_tokens']}")
    print(f"  Total generated tokens:  {stats['total_generated_tokens']}")
    print(f"  Throughput:              {stats['generation_throughput_tps']:.1f} tokens/sec")
    print(f"  KV-cache utilization:    {stats['kv_cache']['utilization']:.1%}")
    print(f"  KV-cache fragmentation:  {stats['kv_cache']['fragmentation']:.1%}")
    print(f"  Total cache memory:      {stats['kv_cache']['total_cache_mb']:.1f} MB")


if __name__ == "__main__":
    main()
