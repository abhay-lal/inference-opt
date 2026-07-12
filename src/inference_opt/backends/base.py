"""Backend interface and registry.

Every optimization technique is packaged as an ``InferenceBackend`` with the
same ``predict(texts) -> predictions`` contract. This mirrors how production
systems abstract over serving engines (TorchServe, ONNX Runtime, TensorRT,
vLLM, ...): the caller should never care *how* the model runs.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass

import torch

from inference_opt.config import TEACHER_MODEL_ID, resolve_device


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float


class InferenceBackend(abc.ABC):
    """A model wrapped with one particular optimization strategy."""

    #: Unique registry key, e.g. ``"quant-dynamic"``.
    name: str
    #: One-line human description shown in benchmark reports.
    description: str

    def __init__(self, model_id: str = TEACHER_MODEL_ID, device: str = "auto"):
        self.model_id = model_id
        self.device = resolve_device(device)
        self._loaded = False

    def load(self) -> None:
        """Load and prepare the model. Idempotent."""
        if self._loaded:
            return
        self._load()
        self._loaded = True

    @abc.abstractmethod
    def _load(self) -> None: ...

    @abc.abstractmethod
    def predict(self, texts: list[str]) -> list[Prediction]:
        """Classify a batch of texts. Must be called after :meth:`load`."""

    def model_size_mb(self) -> float | None:
        """In-memory weight size, if the backend can report it."""
        return None

    @staticmethod
    def logits_to_predictions(logits: torch.Tensor, labels: list[str]) -> list[Prediction]:
        probs = torch.softmax(logits.float(), dim=-1)
        scores, indices = probs.max(dim=-1)
        return [
            Prediction(label=labels[i], score=float(s))
            for i, s in zip(indices.tolist(), scores.tolist())
        ]


_REGISTRY: dict[str, type[InferenceBackend]] = {}


def register(cls: type[InferenceBackend]) -> type[InferenceBackend]:
    """Class decorator registering a backend under ``cls.name``."""
    if cls.name in _REGISTRY:
        raise ValueError(f"Backend {cls.name!r} already registered")
    _REGISTRY[cls.name] = cls
    return cls


def get_backend(name: str, **kwargs) -> InferenceBackend:
    try:
        cls = _REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"Unknown backend {name!r}. Available: {sorted(_REGISTRY)}"
        ) from None
    return cls(**kwargs)


def available_backends() -> dict[str, type[InferenceBackend]]:
    return dict(_REGISTRY)
