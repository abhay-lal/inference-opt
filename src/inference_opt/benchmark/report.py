"""Render benchmark results as a console table and a JSON artifact."""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.table import Table

from inference_opt.benchmark.harness import BenchmarkResult
from inference_opt.config import ARTIFACTS_DIR


def print_report(results: list[BenchmarkResult], batch_sizes: tuple[int, ...]) -> None:
    console = Console()
    table = Table(title="Inference optimization benchmark", show_lines=False)
    table.add_column("Backend", style="bold")
    table.add_column("Device")
    table.add_column("Size (MB)", justify="right")
    for bs in batch_sizes:
        table.add_column(f"p50 bs={bs}", justify="right")
    table.add_column(f"p95 bs={batch_sizes[0]}", justify="right")
    table.add_column(f"Throughput/s bs={batch_sizes[-1]}", justify="right")
    table.add_column("Agreement", justify="right")

    ok = [r for r in results if not r.error]
    baseline = next((r for r in ok if r.backend == "baseline"), None)

    for r in results:
        if r.error:
            table.add_row(r.backend, "-", "-", *["-"] * (len(batch_sizes) + 2),
                          f"[red]failed: {r.error[:60]}[/red]")
            continue
        row = [
            r.backend,
            r.device,
            f"{r.model_size_mb:.0f}" if r.model_size_mb else "-",
        ]
        for bs in batch_sizes:
            stats = r.by_batch_size[bs]
            cell = f"{stats.p50_ms:.1f} ms"
            if baseline and r is not baseline:
                speedup = baseline.by_batch_size[bs].p50_ms / stats.p50_ms
                color = "green" if speedup >= 1 else "red"
                cell += f" [{color}]({speedup:.1f}x)[/{color}]"
            row.append(cell)
        row.append(f"{r.by_batch_size[batch_sizes[0]].p95_ms:.1f} ms")
        row.append(f"{r.by_batch_size[batch_sizes[-1]].throughput_per_s:.0f}")
        row.append(f"{r.agreement:.0%}" if r.agreement is not None else "-")
        table.add_row(*row)

    console.print(table)
    console.print(
        "[dim]Speedups in parentheses are vs. the 'baseline' backend at the "
        "same batch size. Agreement = label match rate vs. baseline on a "
        "held-out set.[/dim]"
    )


def save_report(results: list[BenchmarkResult]) -> Path:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ARTIFACTS_DIR / f"benchmark_{stamp}.json"
    payload = [dataclasses.asdict(r) for r in results]
    path.write_text(json.dumps(payload, indent=2))
    return path
