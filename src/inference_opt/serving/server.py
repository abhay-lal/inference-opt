"""Production-style model server tying the optimizations together.

Request path:  HTTP -> LRU cache -> dynamic batcher -> optimized backend

Endpoints:
- POST /classify   classify one review
- GET  /healthz    liveness probe (standard for k8s deployments)
- GET  /stats      cache hit rate + batching efficiency, the two numbers
                   you would put on a dashboard

Run with:  python scripts/serve.py --backend onnx
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from inference_opt.backends import get_backend
from inference_opt.backends.base import Prediction
from inference_opt.config import ServingConfig
from inference_opt.serving.batcher import DynamicBatcher
from inference_opt.serving.cache import LruCache


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class ClassifyResponse(BaseModel):
    label: str
    score: float
    cached: bool
    latency_ms: float


def create_app(config: ServingConfig | None = None) -> FastAPI:
    config = config or ServingConfig()
    cache: LruCache[Prediction] = LruCache(max_size=config.cache_size)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the model once at startup, never per-request.
        backend = get_backend(config.backend, model_id=config.model_id)
        backend.load()
        # Warm up so the first user request doesn't pay compile/cache costs.
        backend.predict(["warmup request"])

        batcher = DynamicBatcher(
            backend,
            max_batch_size=config.max_batch_size,
            batch_timeout_ms=config.batch_timeout_ms,
        )
        await batcher.start()
        app.state.batcher = batcher
        yield
        await batcher.stop()

    app = FastAPI(title="Review sentiment service", lifespan=lifespan)

    @app.post("/classify", response_model=ClassifyResponse)
    async def classify(request: ClassifyRequest) -> ClassifyResponse:
        start = time.perf_counter()

        if (hit := cache.get(request.text)) is not None:
            return ClassifyResponse(
                label=hit.label, score=hit.score, cached=True,
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        try:
            prediction = await app.state.batcher.predict(request.text)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        cache.put(request.text, prediction)
        return ClassifyResponse(
            label=prediction.label, score=prediction.score, cached=False,
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/stats")
    async def stats() -> dict:
        batcher: DynamicBatcher = app.state.batcher
        return {
            "cache": {
                "hits": cache.hits,
                "misses": cache.misses,
                "hit_rate": round(cache.hit_rate, 3),
            },
            "batching": {
                "requests": batcher.stats.requests,
                "batches": batcher.stats.batches,
                "mean_batch_size": round(batcher.stats.mean_batch_size, 2),
                "batch_size_histogram": batcher.stats.batch_size_histogram,
            },
        }

    return app
