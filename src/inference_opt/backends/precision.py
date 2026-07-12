"""Technique 1 — Reduced precision (FP16 / BF16).

Half-precision weights halve memory traffic, and most modern accelerators
(GPU tensor cores, Apple ANE/GPU) have dedicated fast paths for FP16/BF16.
For memory-bandwidth-bound transformer inference this often gives ~1.5-2x.

Trade-offs to know:
- FP16 has a narrow exponent range -> risk of overflow in activations.
  BF16 keeps FP32's exponent range but has fewer mantissa bits.
- On CPU, FP16 can be *slower* than FP32 (emulated); this backend therefore
  refuses to run without an accelerator, which is itself a lesson: always
  match precision strategy to hardware.
"""

from __future__ import annotations

import torch

from inference_opt.backends.base import register
from inference_opt.backends.baseline import _TorchBackend


@register
class HalfPrecisionBackend(_TorchBackend):
    name = "half"
    description = "FP16 weights + activations on GPU/MPS"
    dtype = torch.float16

    def _load(self) -> None:
        if self.device.type == "cpu":
            raise RuntimeError(
                "FP16 on CPU is usually slower than FP32 (no hardware support). "
                "Use 'quant-dynamic' for CPU speedups instead."
            )
        super()._load()
