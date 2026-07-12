#!/usr/bin/env python
"""Distill the teacher into a small student model.

Usage:
    python scripts/distill.py
    python scripts/distill.py --epochs 3 --temperature 4.0

Afterwards the 'student' backend becomes available in the benchmark:
    python scripts/run_benchmark.py --backends baseline student
"""

from __future__ import annotations

import argparse

from inference_opt.config import DistillationConfig
from inference_opt.distillation import train_student


def main() -> None:
    defaults = DistillationConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument("--alpha", type=float, default=defaults.alpha)
    parser.add_argument("--samples", type=int, default=defaults.max_train_samples)
    args = parser.parse_args()

    train_student(
        DistillationConfig(
            epochs=args.epochs,
            temperature=args.temperature,
            alpha=args.alpha,
            max_train_samples=args.samples,
        )
    )


if __name__ == "__main__":
    main()
