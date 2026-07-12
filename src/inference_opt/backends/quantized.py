"""Technique 2 — Post-training dynamic quantization (INT8).

Weights are stored as INT8 (4x smaller than FP32) and matmuls run in INT8
integer kernels; activations are quantized on the fly per batch ("dynamic").
For transformers, where >90% of time is spent in Linear layers, this is the
classic CPU deployment optimization.

Trade-offs:
- Small accuracy drop (usually <1% for classification).
- CPU-only in eager PyTorch: quantized kernels (fbgemm/qnnpack) do not run
  on CUDA/MPS. GPU quantization needs TensorRT / torchao / bitsandbytes.
- "Dynamic" quantizes activations per call; "static" quantization calibrates
  activation ranges offline and is faster still, but needs calibration data
  and model surgery (observers). Dynamic is the best effort/benefit ratio.
"""

from __future__ import annotations

import torch

from inference_opt.backends.base import InferenceBackend, Prediction, register
from inference_opt.config import LABELS
from inference_opt.modeling import load_model, load_tokenizer


@register
class DynamicQuantizedBackend(InferenceBackend):
    name = "quant-dynamic"
    description = "INT8 dynamic quantization of Linear layers (CPU)"

    def _load(self) -> None:
        # Quantized kernels come from per-architecture libraries: fbgemm on
        # x86, qnnpack on ARM (incl. Apple Silicon). Pick whatever this
        # build supports; without this, ops fail with "didn't find engine".
        supported = torch.backends.quantized.supported_engines
        for engine in ("fbgemm", "qnnpack"):
            if engine in supported:
                torch.backends.quantized.engine = engine
                break

        self.tokenizer = load_tokenizer(self.model_id)
        model = load_model(self.model_id, device="cpu")
        # Replace every nn.Linear with a dynamically-quantized INT8 version.
        self.model = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
        # Force CPU regardless of what the machine offers: see module docstring.
        self.device = torch.device("cpu")

    def predict(self, texts: list[str]) -> list[Prediction]:
        inputs = self.tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        return self.logits_to_predictions(logits, LABELS)

    def model_size_mb(self) -> float:
        # Quantized modules store packed INT8 params that don't show up in
        # .parameters(); serialize state_dict for an honest size number.
        import io

        buf = io.BytesIO()
        torch.save(self.model.state_dict(), buf)
        return buf.getbuffer().nbytes / 1e6
