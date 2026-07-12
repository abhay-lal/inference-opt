"""Technique 3 — Graph compilation with ``torch.compile``.

``torch.compile`` traces the model into an FX graph and hands it to an
optimizing compiler (Inductor by default) that fuses operations, removes
Python overhead, and generates specialized kernels.

Trade-offs:
- First call(s) pay a large compilation cost — this is why the benchmark
  harness does warmup iterations before timing anything.
- New input *shapes* can trigger recompilation. We use ``dynamic=True`` so
  varying batch sizes / sequence lengths compile to shape-polymorphic
  kernels instead of one graph per shape.
- Biggest wins on CUDA; on CPU/MPS gains are more modest but real.
"""

from __future__ import annotations

import torch

from inference_opt.backends.base import register
from inference_opt.backends.baseline import _TorchBackend


@register
class CompiledBackend(_TorchBackend):
    name = "compiled"
    description = "torch.compile (Inductor) with dynamic shapes"

    def _load(self) -> None:
        super()._load()
        self.model = torch.compile(self.model, dynamic=True)
