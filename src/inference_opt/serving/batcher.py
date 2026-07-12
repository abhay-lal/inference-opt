"""Technique 8 — Dynamic micro-batching.

Models are far more efficient on batches than on single items (the fixed
per-call overhead — kernel launches, Python dispatch, memory traffic — is
amortized). But live traffic arrives one request at a time. Dynamic batching
bridges the gap:

    requests -> queue -> [wait up to `timeout` OR until `max_batch_size`]
             -> one batched forward pass -> fan results back out

This trades a small, bounded latency penalty (the wait) for a large
throughput gain. Every serious serving system (Triton, TorchServe, vLLM's
continuous batching) is built on this idea.

Implementation notes:
- Requests park on ``asyncio.Future``s; the collector loop owns the model.
- The model runs in a worker thread (``asyncio.to_thread``) so the event
  loop keeps accepting requests during a forward pass — otherwise batching
  would never actually accumulate anything.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from inference_opt.backends.base import InferenceBackend, Prediction


@dataclass
class BatcherStats:
    requests: int = 0
    batches: int = 0
    batch_size_histogram: dict[int, int] = field(default_factory=dict)

    @property
    def mean_batch_size(self) -> float:
        return self.requests / self.batches if self.batches else 0.0


class DynamicBatcher:
    def __init__(
        self,
        backend: InferenceBackend,
        max_batch_size: int = 32,
        batch_timeout_ms: float = 5.0,
    ):
        self._backend = backend
        self._max_batch_size = max_batch_size
        self._timeout_s = batch_timeout_ms / 1000
        self._queue: asyncio.Queue[tuple[str, asyncio.Future[Prediction]]] = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self.stats = BatcherStats()

    async def start(self) -> None:
        self._task = asyncio.create_task(self._collector_loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()

    async def predict(self, text: str) -> Prediction:
        """Enqueue one request and await its result."""
        future: asyncio.Future[Prediction] = asyncio.get_running_loop().create_future()
        await self._queue.put((text, future))
        return await future

    async def _collector_loop(self) -> None:
        while True:
            # Block until at least one request exists...
            text, future = await self._queue.get()
            batch = [(text, future)]

            # ...then keep collecting until the batch is full or the
            # timeout budget is spent. This is the core batching tradeoff:
            # a longer timeout raises throughput and p50 latency together.
            deadline = asyncio.get_running_loop().time() + self._timeout_s
            while len(batch) < self._max_batch_size:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(item)
                except asyncio.TimeoutError:
                    break

            texts = [t for t, _ in batch]
            try:
                predictions = await asyncio.to_thread(self._backend.predict, texts)
            except Exception as exc:
                for _, fut in batch:
                    if not fut.done():
                        fut.set_exception(exc)
                continue

            for (_, fut), prediction in zip(batch, predictions):
                if not fut.done():
                    fut.set_result(prediction)

            self.stats.requests += len(batch)
            self.stats.batches += 1
            self.stats.batch_size_histogram[len(batch)] = (
                self.stats.batch_size_histogram.get(len(batch), 0) + 1
            )
