"""Technique 7 — Response caching.

The fastest inference is the one you never run. Real request streams are
heavily skewed (the same viral review gets classified thousands of times),
so an LRU cache in front of the model converts repeat traffic into
microsecond lookups.

Notes for production:
- Key on a *normalized* input (here: stripped text) so trivial variants hit.
- This in-process cache resets on deploy and isn't shared across replicas;
  services with many replicas put Redis/memcached in front instead.
- Never cache non-deterministic outputs (e.g. sampled LLM generations)
  unless the product semantics allow it.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Generic, TypeVar

V = TypeVar("V")


class LruCache(Generic[V]):
    """A minimal thread-safe LRU cache with hit/miss counters."""

    def __init__(self, max_size: int):
        self._data: OrderedDict[str, V] = OrderedDict()
        self._max_size = max_size
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def normalize(text: str) -> str:
        return " ".join(text.lower().split())

    def get(self, key: str) -> V | None:
        key = self.normalize(key)
        with self._lock:
            if key in self._data:
                self.hits += 1
                self._data.move_to_end(key)  # mark as most recently used
                return self._data[key]
            self.misses += 1
            return None

    def put(self, key: str, value: V) -> None:
        key = self.normalize(key)
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            if len(self._data) > self._max_size:
                self._data.popitem(last=False)  # evict least recently used

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
