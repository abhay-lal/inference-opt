"""Sample data for benchmarking and distillation.

To keep the project dependency-light we generate a synthetic product-review
corpus instead of downloading a dataset. For distillation this is fine: the
student learns from the *teacher's* soft predictions, so unlabeled transfer
data is all we need (this is how distillation is often done in practice).
"""

from __future__ import annotations

import random

_OPENERS = [
    "Honestly,", "To be fair,", "After two weeks of use,", "I have to say,",
    "For the price,", "Compared to my old one,", "Right out of the box,",
]
_POSITIVE = [
    "this product exceeded my expectations and I use it every day.",
    "the build quality is fantastic and shipping was fast.",
    "it works flawlessly and the battery lasts forever.",
    "customer support was helpful and the setup took two minutes.",
    "it is the best purchase I have made this year, highly recommended.",
    "the screen is gorgeous and it feels premium in the hand.",
]
_NEGATIVE = [
    "it stopped working after three days and support ignored my emails.",
    "the materials feel cheap and the buttons are already loose.",
    "it arrived scratched and the battery drains within an hour.",
    "the app constantly crashes and the manual is useless.",
    "I regret buying this, save your money and look elsewhere.",
    "it is slower than advertised and gets uncomfortably hot.",
]
_FILLERS = [
    "The packaging was standard.", "I bought it during the spring sale.",
    "My whole family tried it.", "I compared several models before choosing.",
    "This is my second unit.", "I read many reviews before ordering.",
]


def generate_reviews(n: int, seed: int = 0) -> list[str]:
    """Generate ``n`` synthetic product reviews with varied lengths."""
    rng = random.Random(seed)
    reviews = []
    for _ in range(n):
        parts = [rng.choice(_OPENERS), rng.choice(_POSITIVE + _NEGATIVE)]
        # Vary length so dynamic-shape effects (padding, batching) are visible.
        for _ in range(rng.randint(0, 3)):
            parts.append(rng.choice(_FILLERS))
        reviews.append(" ".join(parts))
    return reviews


def benchmark_batch(batch_size: int, seed: int = 42) -> list[str]:
    """A deterministic batch of texts used by the benchmark harness."""
    return generate_reviews(batch_size, seed=seed)
