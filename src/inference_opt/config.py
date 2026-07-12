"""Central configuration for models, devices, and benchmark parameters.

Keeping config in one typed place (instead of scattered constants) is standard
production practice: it makes experiments reproducible and diffable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# The "production" model for our use case: sentiment classification of
# product reviews. DistilBERT fine-tuned on SST-2 (~67M params).
TEACHER_MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"

# A much smaller architecture we distill the teacher into (~14M params).
STUDENT_MODEL_ID = "google/bert_uncased_L-2_H-128_A-2"  # aka BERT-Tiny

LABELS = ["NEGATIVE", "POSITIVE"]


def resolve_device(requested: str = "auto") -> torch.device:
    """Pick the best available device. On Apple Silicon that is MPS."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass(frozen=True)
class BenchmarkConfig:
    """Parameters for a benchmark run."""

    batch_sizes: tuple[int, ...] = (1, 8, 32)
    sequence_length: int = 128
    warmup_iterations: int = 10
    measure_iterations: int = 50
    device: str = "auto"


@dataclass(frozen=True)
class ServingConfig:
    """Parameters for the model server."""

    host: str = "127.0.0.1"
    port: int = 8000
    # Micro-batching: wait up to this long to fill a batch before running it.
    max_batch_size: int = 32
    batch_timeout_ms: float = 5.0
    cache_size: int = 4096
    backend: str = "onnx"  # which optimization backend serves traffic
    model_id: str = TEACHER_MODEL_ID


@dataclass(frozen=True)
class DistillationConfig:
    """Parameters for knowledge distillation training."""

    epochs: int = 2
    batch_size: int = 32
    learning_rate: float = 5e-5
    # Softmax temperature: higher = softer teacher distribution, more
    # "dark knowledge" about relative class similarities transfers.
    temperature: float = 2.0
    # Weight of the distillation (KL) loss vs. hard-label cross-entropy.
    alpha: float = 0.7
    max_train_samples: int = 2000
    sequence_length: int = 128
    output_dir: Path = field(default_factory=lambda: ARTIFACTS_DIR / "student")
