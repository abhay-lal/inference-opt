"""Benchmark harness: measure before you optimize, and measure honestly.

The three rules encoded here are the ones people most often get wrong:

1. **Warm up.** First iterations include one-time costs (weight loading into
   caches, torch.compile compilation, ONNX session setup, MPS shader
   compilation). Timing them poisons the numbers.
2. **Report percentiles, not means.** Serving SLOs are set on p95/p99;
   a mean hides the tail that pages you at 3am.
3. **Sync the device.** GPU/MPS ops are asynchronous — without a sync you
   are timing kernel *launch*, not kernel *execution*.
"""

from __future__ import annotations

import gc
import statistics
import time
from dataclasses import dataclass, field

import torch

from inference_opt.backends.base import InferenceBackend
from inference_opt.config import BenchmarkConfig
from inference_opt.data import benchmark_batch


@dataclass
class LatencyStats:
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    throughput_per_s: float


@dataclass
class BenchmarkResult:
    backend: str
    description: str
    device: str
    model_size_mb: float | None
    # batch size -> latency stats
    by_batch_size: dict[int, LatencyStats] = field(default_factory=dict)
    #: Fraction of predictions matching the reference backend's labels.
    agreement: float | None = None
    error: str | None = None


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _time_batches(
    backend: InferenceBackend, texts: list[str], config: BenchmarkConfig
) -> LatencyStats:
    for _ in range(config.warmup_iterations):
        backend.predict(texts)
    _sync(backend.device)

    latencies_ms = []
    for _ in range(config.measure_iterations):
        start = time.perf_counter()
        backend.predict(texts)
        _sync(backend.device)
        latencies_ms.append((time.perf_counter() - start) * 1000)

    latencies_ms.sort()
    quantiles = statistics.quantiles(latencies_ms, n=100)
    mean = statistics.fmean(latencies_ms)
    return LatencyStats(
        p50_ms=quantiles[49],
        p95_ms=quantiles[94],
        p99_ms=quantiles[98],
        mean_ms=mean,
        throughput_per_s=len(texts) / (mean / 1000),
    )


def _measure_agreement(
    backend: InferenceBackend, reference_labels: list[str], texts: list[str]
) -> float:
    predictions = backend.predict(texts)
    matches = sum(p.label == ref for p, ref in zip(predictions, reference_labels))
    return matches / len(texts)


def run_benchmark(
    backend: InferenceBackend,
    config: BenchmarkConfig,
    reference_labels: list[str] | None = None,
    agreement_texts: list[str] | None = None,
) -> BenchmarkResult:
    """Benchmark one backend across the configured batch sizes."""
    result = BenchmarkResult(
        backend=backend.name,
        description=backend.description,
        device="?",
        model_size_mb=None,
    )
    try:
        backend.load()
    except Exception as exc:  # e.g. FP16-on-CPU refusal, missing student
        result.error = str(exc)
        return result

    result.device = str(backend.device)
    result.model_size_mb = backend.model_size_mb()

    for batch_size in config.batch_sizes:
        texts = benchmark_batch(batch_size)
        result.by_batch_size[batch_size] = _time_batches(backend, texts, config)

    if reference_labels is not None and agreement_texts is not None:
        result.agreement = _measure_agreement(backend, reference_labels, agreement_texts)

    gc.collect()
    return result
