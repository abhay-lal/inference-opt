"""Technique 5 — Structured pruning (removing attention heads).

Pruning deletes "unimportant" weights. The critical distinction:

- *Unstructured* pruning (zeroing individual weights) shrinks nothing and
  speeds up nothing on standard hardware — dense kernels multiply zeros at
  full speed. It only pays off with sparse-aware runtimes (2:4 sparsity on
  NVIDIA Ampere+, DeepSparse, ...).
- *Structured* pruning removes whole units — attention heads, neurons,
  layers — so the resulting tensors are genuinely smaller and every runtime
  benefits.

Here we physically remove a fraction of attention heads per layer by slicing
the query/key/value projection rows (outputs) and the output projection
columns (inputs) for the surviving heads. Head importance is approximated by
weight magnitude — production systems use gradient- or activation-based
importance scores and fine-tune afterwards to recover accuracy.
"""

from __future__ import annotations

import torch
from torch import nn

from inference_opt.backends.base import register
from inference_opt.backends.baseline import _TorchBackend


def _slice_rows(linear: nn.Linear, keep: torch.Tensor) -> nn.Linear:
    """New Linear keeping only the output rows in ``keep`` (pruned outputs)."""
    new = nn.Linear(linear.in_features, len(keep))
    new.weight = nn.Parameter(linear.weight[keep].clone())
    new.bias = nn.Parameter(linear.bias[keep].clone())
    return new


def _slice_cols(linear: nn.Linear, keep: torch.Tensor) -> nn.Linear:
    """New Linear keeping only the input columns in ``keep`` (pruned inputs)."""
    new = nn.Linear(len(keep), linear.out_features)
    new.weight = nn.Parameter(linear.weight[:, keep].clone())
    new.bias = nn.Parameter(linear.bias.clone())
    return new


@register
class HeadPrunedBackend(_TorchBackend):
    name = "pruned"
    description = "Structured pruning: 50% of attention heads removed"

    prune_fraction = 0.5

    def _load(self) -> None:
        super()._load()
        with torch.no_grad():
            for layer in self.model.distilbert.transformer.layer:
                self._prune_attention(layer.attention)
        self.model.to(self.device)

    def _prune_attention(self, attention: nn.Module) -> None:
        n_heads = attention.n_heads
        head_dim = attention.attention_head_size
        n_keep = n_heads - int(n_heads * self.prune_fraction)

        # Rank heads by the L2 norm of their Q/K/V weight slices; lowest
        # magnitude ~ least important (a crude but standard-first heuristic).
        scores = []
        for head in range(n_heads):
            rows = slice(head * head_dim, (head + 1) * head_dim)
            norm = sum(
                torch.linalg.norm(proj.weight[rows]).item()
                for proj in (attention.q_lin, attention.k_lin, attention.v_lin)
            )
            scores.append((norm, head))
        kept_heads = sorted(head for _, head in sorted(scores)[-n_keep:])

        # Feature indices belonging to the surviving heads.
        keep = torch.cat(
            [torch.arange(h * head_dim, (h + 1) * head_dim) for h in kept_heads]
        )

        # Q/K/V produce per-head features -> prune output rows.
        attention.q_lin = _slice_rows(attention.q_lin, keep)
        attention.k_lin = _slice_rows(attention.k_lin, keep)
        attention.v_lin = _slice_rows(attention.v_lin, keep)
        # The output projection consumes per-head features -> prune input cols.
        attention.out_lin = _slice_cols(attention.out_lin, keep)
        attention.n_heads = n_keep
