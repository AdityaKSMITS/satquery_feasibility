"""
Measure batch-1 inference latency and GPU memory on DGX Spark.
Usage:
  python scripts/benchmark_inference.py
  python scripts/benchmark_inference.py --checkpoint checkpoints/rsvqa_vqa/best_model --warmup 50 --iterations 200
"""
import argparse
import json
import time
import torch
import numpy as np
from pathlib import Path
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image


def benchmark(args):
    # Load model
    processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.checkpoint,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # Create a dummy input (256x256 RGB image)
    dummy_image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
    dummy_prompt = "Question: What is in this image?\nAnswer:"

    inputs = processor(images=dummy_image, text=dummy_prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Reset GPU memory stats
    torch.cuda.reset_peak_memory_stats()

    # Warmup
    print(f"Warming up ({args.warmup} iterations)...")
    for _ in range(args.warmup):
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=50)
        torch.cuda.synchronize()

    # Benchmark
    print(f"Benchmarking ({args.iterations} iterations)...")
    latencies = []
    for i in range(args.iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=50)

        torch.cuda.synchronize()
        end = time.perf_counter()
        latencies.append((end - start) * 1000)  # Convert to ms

        if (i + 1) % 50 == 0:
            print(f"  ... {i+1}/{args.iterations} done")

    # GPU memory
    peak_memory_mb = torch.cuda.max_memory_allocated() / 1e6

    # Stats
    latencies = np.array(latencies)
    results = {
        "model": args.checkpoint,
        "batch_size": 1,
        "warmup_iterations": args.warmup,
        "benchmark_iterations": args.iterations,
        "mean_latency_ms": float(np.mean(latencies)),
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "p99_latency_ms": float(np.percentile(latencies, 99)),
        "min_latency_ms": float(np.min(latencies)),
        "max_latency_ms": float(np.max(latencies)),
        "std_latency_ms": float(np.std(latencies)),
        "peak_gpu_memory_mb": peak_memory_mb,
        "throughput_qps": 1000.0 / float(np.mean(latencies)),
    }

    print(f"\n{'='*50}")
    print(f"INFERENCE BENCHMARK RESULTS")
    print(f"{'='*50}")
    print(f"  Model:              {args.checkpoint}")
    print(f"  Mean Latency:       {results['mean_latency_ms']:.2f} ms")
    print(f"  Median Latency:     {results['median_latency_ms']:.2f} ms")
    print(f"  P95 Latency:        {results['p95_latency_ms']:.2f} ms")
    print(f"  P99 Latency:        {results['p99_latency_ms']:.2f} ms")
    print(f"  Peak GPU Memory:    {peak_memory_mb:.0f} MB")
    print(f"  Throughput:         {results['throughput_qps']:.2f} queries/sec")

    output_path = Path("results/benchmark_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    benchmark(parser.parse_args())
