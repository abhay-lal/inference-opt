"""Baseline backends: the reference points every optimization is measured against.

Technique 0 — ``torch.inference_mode()``:
    The cheapest optimization in all of PyTorch. Outside of it, every forward
    pass builds an autograd graph (extra memory, extra bookkeeping) that
    inference never uses. ``inference_mode`` is a stricter, faster variant of
    ``no_grad``. The ``naive`` backend deliberately omits it so the benchmark
    shows what forgetting it costs.
"""

from __future__ import annotations

import torch

from inference_opt.backends.base import InferenceBackend, Prediction, register
from inference_opt.config import LABELS
from inference_opt.modeling import load_model, load_tokenizer, model_size_mb


class _TorchBackend(InferenceBackend):
    """Shared plumbing for eager PyTorch backends."""

    dtype: torch.dtype = torch.float32

    def _load(self) -> None:
        self.tokenizer = load_tokenizer(self.model_id)
        self.model = load_model(self.model_id, device=self.device, dtype=self.dtype)

    def _forward(self, texts: list[str]) -> torch.Tensor:
        inputs = self.tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(self.device)
        return self.model(**inputs).logits

    def predict(self, texts: list[str]) -> list[Prediction]:
        with torch.inference_mode():
            logits = self._forward(texts)
        return self.logits_to_predictions(logits, LABELS)

    def model_size_mb(self) -> float:
        return model_size_mb(self.model)


@register
class NaiveBackend(_TorchBackend):
    """FP32 eager, *with* autograd tracking — the anti-pattern."""

    name = "naive"
    description = "FP32 eager, autograd graph built on every call (anti-pattern)"

    def predict(self, texts: list[str]) -> list[Prediction]:
        # No inference_mode on purpose: autograd tracks the whole forward.
        logits = self._forward(texts)
        return self.logits_to_predictions(logits.detach(), LABELS)


@register
class BaselineBackend(_TorchBackend):
    """FP32 eager with inference_mode — the honest baseline."""

    name = "baseline"
    description = "FP32 eager + torch.inference_mode()"
