import asyncio

import pytest

from inference_opt.backends.base import InferenceBackend, Prediction
from inference_opt.serving.batcher import DynamicBatcher


class FakeBackend(InferenceBackend):
    """Deterministic backend recording the batch sizes it was called with."""

    name = "fake"
    description = "test double"

    def __init__(self):
        super().__init__(model_id="fake", device="cpu")
        self.batch_sizes: list[int] = []

    def _load(self) -> None:
        pass

    def predict(self, texts: list[str]) -> list[Prediction]:
        self.batch_sizes.append(len(texts))
        return [Prediction(label=t.upper(), score=1.0) for t in texts]


@pytest.mark.asyncio
async def test_results_map_back_to_the_right_request():
    batcher = DynamicBatcher(FakeBackend(), max_batch_size=8, batch_timeout_ms=10)
    await batcher.start()
    results = await asyncio.gather(*(batcher.predict(t) for t in ["a", "b", "c"]))
    assert [r.label for r in results] == ["A", "B", "C"]
    await batcher.stop()


@pytest.mark.asyncio
async def test_concurrent_requests_are_batched_together():
    backend = FakeBackend()
    batcher = DynamicBatcher(backend, max_batch_size=16, batch_timeout_ms=50)
    await batcher.start()
    await asyncio.gather(*(batcher.predict(f"t{i}") for i in range(10)))
    assert batcher.stats.requests == 10
    # 10 concurrent requests should need far fewer than 10 forward passes.
    assert batcher.stats.batches < 10
    await batcher.stop()


@pytest.mark.asyncio
async def test_max_batch_size_is_respected():
    backend = FakeBackend()
    batcher = DynamicBatcher(backend, max_batch_size=4, batch_timeout_ms=50)
    await batcher.start()
    await asyncio.gather(*(batcher.predict(f"t{i}") for i in range(12)))
    assert all(size <= 4 for size in backend.batch_sizes)
    await batcher.stop()
