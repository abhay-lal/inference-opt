"""Model and tokenizer loading utilities shared across backends."""

from __future__ import annotations

from functools import lru_cache

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from inference_opt.config import TEACHER_MODEL_ID


@lru_cache(maxsize=4)
def load_tokenizer(model_id: str = TEACHER_MODEL_ID) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_id)


def load_model(
    model_id: str = TEACHER_MODEL_ID,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> PreTrainedModel:
    """Load a classification model in eval mode on the target device.

    ``model.eval()`` matters even without dropout at inference: it switches
    modules like BatchNorm/Dropout to inference behavior. Forgetting it is one
    of the most common production bugs.
    """
    model = AutoModelForSequenceClassification.from_pretrained(model_id, dtype=dtype)
    model.eval()
    return model.to(device)


def count_parameters(model: PreTrainedModel) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: PreTrainedModel) -> float:
    """Approximate in-memory size of model weights and buffers in MB."""
    size_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    size_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
    return size_bytes / 1e6
