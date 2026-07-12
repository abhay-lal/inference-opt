"""Technique 4 — Export to ONNX and run with ONNX Runtime.

ONNX decouples the model from Python/PyTorch entirely: the graph is exported
once, then executed by a C++ runtime with graph-level optimizations (constant
folding, operator fusion like Attention/LayerNorm fusion) and hardware
"execution providers" (CPU, CUDA, CoreML, TensorRT...).

Why teams do this in production:
- No Python interpreter overhead per op, no GIL in the hot path.
- One artifact deployable from Go/Rust/C#/Java services.
- Often the fastest CPU option, even against quantized eager PyTorch.
"""

from __future__ import annotations

import inspect

import numpy as np
import torch

from inference_opt.backends.base import InferenceBackend, Prediction, register
from inference_opt.config import ARTIFACTS_DIR, LABELS
from inference_opt.modeling import load_model, load_tokenizer


@register
class OnnxRuntimeBackend(InferenceBackend):
    name = "onnx"
    description = "ONNX Runtime (graph fusion + C++ execution)"

    def _export(self) -> "str":
        """Export the PyTorch model to ONNX with dynamic batch/sequence axes."""
        export_dir = ARTIFACTS_DIR / "onnx"
        export_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = export_dir / f"{self.model_id.replace('/', '__')}.onnx"
        if onnx_path.exists():
            return str(onnx_path)

        model = load_model(self.model_id, device="cpu")
        tokenizer = load_tokenizer(self.model_id)
        sample = dict(tokenizer("sample input", return_tensors="pt"))
        # Tokenizers can emit inputs the model doesn't take (e.g.
        # token_type_ids for DistilBERT); keep only real forward() args.
        forward_params = inspect.signature(model.forward).parameters
        sample = {k: v for k, v in sample.items() if k in forward_params}
        input_names = list(sample.keys())  # e.g. input_ids, attention_mask

        # Dynamic shapes let one exported graph serve any batch size and
        # sequence length instead of being frozen to the sample's shape.
        dynamic = torch.export.Dim.DYNAMIC
        dynamic_shapes = {name: {0: dynamic, 1: dynamic} for name in input_names}

        torch.onnx.export(
            model,
            args=(),
            kwargs=sample,
            f=str(onnx_path),
            input_names=input_names,
            output_names=["logits"],
            dynamic_shapes=dynamic_shapes,
            opset_version=18,
        )
        return str(onnx_path)

    def _load(self) -> None:
        import onnxruntime as ort

        onnx_path = self._export()
        self.tokenizer = load_tokenizer(self.model_id)

        # We use the CPU execution provider; report the device honestly.
        self.device = torch.device("cpu")

        options = ort.SessionOptions()
        # Enable all graph rewrites incl. extended fusions (attention, GELU).
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            onnx_path, sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_names = [inp.name for inp in self.session.get_inputs()]

    def predict(self, texts: list[str]) -> list[Prediction]:
        encoded = self.tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="np"
        )
        feed = {name: encoded[name].astype(np.int64) for name in self.input_names}
        (logits,) = self.session.run(["logits"], feed)
        return self.logits_to_predictions(torch.from_numpy(logits), LABELS)
