#!/usr/bin/env python
"""Load-test the running server and report latency percentiles.

Sends concurrent requests drawn from a skewed distribution (some texts
repeat, like real traffic) so you can watch the cache and the batcher work.

Usage:
    python scripts/serve.py &                  # start the server first
    python scripts/load_test.py --requests 500 --concurrency 32

Experiments to try:
    - Compare --concurrency 1 vs 32: batching only helps under concurrency.
    - Compare backends (restart serve.py with --backend baseline vs onnx).
    - Raise --batch-timeout-ms on the server: throughput up, p50 up too.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import statistics
import time

import httpx

from inference_opt.data import generate_reviews


async def run_load(url: str, n_requests: int, concurrency: int) -> None:
    # 20 unique texts sampled with skew: some repeat often (cache hits),
    # some are rare (cache misses).
    texts = generate_reviews(20, seed=99)
    weights = [1 / (i + 1) for i in range(len(texts))]  # Zipf-ish skew
    rng = random.Random(0)

    latencies_ms: list[float] = []
    semaphore = asyncio.Semaphore(concurrency)

    async def one_request(client: httpx.AsyncClient) -> None:
        text = rng.choices(texts, weights=weights, k=1)[0]
        async with semaphore:
            start = time.perf_counter()
            response = await client.post(f"{url}/classify", json={"text": text})
            response.raise_for_status()
            latencies_ms.append((time.perf_counter() - start) * 1000)

    async with httpx.AsyncClient(timeout=30) as client:
        start = time.perf_counter()
        await asyncio.gather(*(one_request(client) for _ in range(n_requests)))
        wall_s = time.perf_counter() - start
        stats = (await client.get(f"{url}/stats")).json()

    latencies_ms.sort()
    quantiles = statistics.quantiles(latencies_ms, n=100)
    print(f"\n{n_requests} requests @ concurrency {concurrency}")
    print(f"  throughput : {n_requests / wall_s:.0f} req/s")
    print(f"  p50 / p95 / p99 : {quantiles[49]:.1f} / {quantiles[94]:.1f} / {quantiles[98]:.1f} ms")
    print(f"  cache hit rate  : {stats['cache']['hit_rate']:.0%}")
    print(f"  mean batch size : {stats['batching']['mean_batch_size']}")
    print(f"  batch histogram : {stats['batching']['batch_size_histogram']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()
    asyncio.run(run_load(args.url, args.requests, args.concurrency))


if __name__ == "__main__":
    main()
