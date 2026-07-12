"""Technique 5 — Structured pruning (removing attention heads).

Pruning deletes "unimportant" weights. The critical distinction:

- *Unstructured* pruning (zeroing individual weights) shrinks nothing and
  speeds up nothing on standard hardware — dense kernels multiply zeros at
  full speed. It only pays off with sparse-aware runtimes (2:4 sparsity on
  NVIDIA Ampere+, DeepSparse, ...).
- *Structured* pruning removes whole units — attention heads, neurons,
  layers — so the resulting tensors are genuinely smaller and every runtime
  benefits.

Here we do the simplest useful structured pruning: drop a fraction of
attention heads per layer (transformers supports this natively via
``prune_heads``). Head importance is approximated by weight magnitude —
production systems use gradient- or activation-based importance scores and
fine-tune afterwards to recover accuracy.
"""

from __future__ import annotations

import torch

from inference_opt.backends.base import register
from inference_opt.backends.baseline import _TorchBackend


@register
class HeadPrunedBackend(_TorchBackend):
    name = "pruned"
    description = "Structured pruning: 50% of attention heads removed"

    prune_fraction = 0.5

    def _load(self) -> None:
        super()._load()
        self.model.prune_heads(self._select_heads())

    def _select_heads(self) -> dict[int, list[int]]:
        """Rank heads per layer by L2 norm of their query/key/value slices."""
        config = self.model.config
        n_heads = config.num_attention_heads
        head_dim = config.dim // n_heads
        n_prune = int(n_heads * self.prune_fraction)

        to_prune: dict[int, list[int]] = {}
        for layer_idx, layer in enumerate(self.model.distilbert.transformer.layer):
            scores = []
            for head in range(n_heads):
                rows = slice(head * head_dim, (head + 1) * head_dim)
                norm = sum(
                    torch.linalg.norm(proj.weight[rows]).item()
                    for proj in (
                        layer.attention.q_lin,
                        layer.attention.k_lin,
                        layer.attention.v_lin,
                    )
                )
                scores.append((norm, head))
            scores.sort()  # lowest-magnitude heads are "least important"
            to_prune[layer_idx] = [head for _, head in scores[:n_prune]]
        return to_prune
