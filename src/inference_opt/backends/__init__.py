"""Inference backends, each implementing one optimization technique.

Importing this package registers all backends. Use :func:`get_backend` /
:func:`available_backends` from ``base`` to access them.
"""

from inference_opt.backends.base import (
    InferenceBackend,
    Prediction,
    available_backends,
    get_backend,
)

# Import modules for their registration side effects.
from inference_opt.backends import (  # noqa: F401
    baseline,
    compiled,
    distilled,
    onnx_backend,
    precision,
    pruned,
    quantized,
)

__all__ = [
    "InferenceBackend",
    "Prediction",
    "available_backends",
    "get_backend",
]
