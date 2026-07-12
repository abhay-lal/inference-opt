#!/usr/bin/env python
"""Benchmark all (or selected) optimization backends against the baseline.

Usage:
    python scripts/run_benchmark.py                       # every backend
    python scripts/run_benchmark.py --backends baseline onnx quant-dynamic
    python scripts/run_benchmark.py --quick               # fewer iterations
"""

from __future__ import annotations

import argparse

from rich.console import Console

from inference_opt.backends import available_backends, get_backend
from inference_opt.benchmark.harness import run_benchmark
from inference_opt.benchmark.report import print_report, save_report
from inference_opt.config import BenchmarkConfig
from inference_opt.data import generate_reviews

# Order matters for learning: from anti-pattern to most advanced.
DEFAULT_ORDER = [
    "naive", "baseline", "half", "quant-dynamic",
    "compiled", "onnx", "pruned", "student",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", nargs="+", choices=sorted(available_backends()),
                        default=None, help="Subset of backends to run")
    parser.add_argument("--quick", action="store_true",
                        help="Fewer iterations / batch sizes for a fast pass")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    config = (
        BenchmarkConfig(batch_sizes=(1, 8), warmup_iterations=3, measure_iterations=10)
        if args.quick
        else BenchmarkConfig()
    )
    names = args.backends or DEFAULT_ORDER
    console = Console()

    # Reference predictions for the accuracy-vs-speed tradeoff column.
    agreement_texts = generate_reviews(64, seed=7)
    console.print("[bold]Computing reference predictions with baseline...[/bold]")
    reference = get_backend("baseline", device=args.device)
    reference.load()
    reference_labels = [p.label for p in reference.predict(agreement_texts)]

    results = []
    for name in names:
        console.print(f"[bold]Benchmarking {name!r}...[/bold]")
        backend = get_backend(name, device=args.device)
        results.append(
            run_benchmark(backend, config,
                          reference_labels=reference_labels,
                          agreement_texts=agreement_texts)
        )

    print_report(results, config.batch_sizes)
    path = save_report(results)
    console.print(f"Saved JSON report to [bold]{path}[/bold]")


if __name__ == "__main__":
    main()
