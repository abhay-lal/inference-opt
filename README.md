# inference-opt

A hands-on project for learning **ML inference optimization**, built around a
realistic use case: a production sentiment-classification service for product
reviews (DistilBERT on SST-2).

Every technique is implemented as a swappable *backend* behind one interface,
so you can benchmark them against each other and serve traffic with any of
them — the same way production systems abstract over serving engines.

## Techniques covered

| # | Technique | Where | Category |
|---|-----------|-------|----------|
| 0 | `torch.inference_mode()` (vs. the naive anti-pattern) | `backends/baseline.py` | standard |
| 1 | Reduced precision (FP16 on GPU/MPS) | `backends/precision.py` | standard |
| 2 | INT8 dynamic quantization | `backends/quantized.py` | standard |
| 3 | Graph compilation (`torch.compile`) | `backends/compiled.py` | standard |
| 4 | ONNX export + ONNX Runtime (op fusion, C++ execution) | `backends/onnx_backend.py` | mid-advanced |
| 5 | Structured pruning (attention-head removal) | `backends/pruned.py` | mid-advanced |
| 6 | Knowledge distillation (teacher → tiny student) | `distillation.py` | mid-advanced |
| 7 | Response caching (LRU) | `serving/cache.py` | systems |
| 8 | Dynamic micro-batching | `serving/batcher.py` | systems |
| — | Honest benchmarking (warmup, percentiles, device sync) | `benchmark/harness.py` | foundational |

Each module's docstring explains the *why*, the mechanism, and the trade-offs
— read them in the order above; they are the course material.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

First run downloads the model (~270 MB) from Hugging Face.

## Learning path

### 1. Benchmark the model-level techniques

```bash
python scripts/run_benchmark.py            # all backends, ~10 min
python scripts/run_benchmark.py --quick    # fast pass
python scripts/run_benchmark.py --backends baseline onnx quant-dynamic
```

You get a table of p50/p95/p99 latency, throughput, model size, and
*agreement* (accuracy proxy vs. the FP32 baseline) per batch size. Things to
notice:

- `naive` vs `baseline`: on GPU/MPS the *latency* difference is often within
  noise — autograd's real cost at inference is the activation graph held in
  memory (and it grows with batch size). On CPU the latency gap is visible.
- `quant-dynamic` runs on CPU yet often beats FP32 on an accelerator for
  batch size 1 — small-batch inference is overhead-bound, not compute-bound.
- `onnx` usually wins on CPU: operator fusion + no Python in the hot path.
- `pruned` shows the speed/accuracy dial: 50% of heads gone, agreement drops.
- Speedups differ across batch sizes — there is no single "fastest" backend.

### 2. Distill a student model

```bash
python scripts/distill.py
python scripts/run_benchmark.py --backends baseline student
```

Trains a ~14M-param BERT-Tiny to imitate the ~67M-param teacher using soft
labels (KL divergence with temperature). Distillation changes the
architecture itself, so its speedup *compounds* with every other technique.

### 3. Serve it, then optimize the system

```bash
python scripts/serve.py --backend onnx           # terminal 1
python scripts/load_test.py --requests 500 --concurrency 32   # terminal 2
```

The server chains **HTTP → LRU cache → dynamic batcher → backend**. The load
tester sends skewed traffic and reports percentiles plus cache hit rate and
mean batch size. Experiments:

- `--concurrency 1` vs `32`: batching only helps under concurrent load.
- Server `--batch-timeout-ms 1` vs `25`: watch throughput and p50 move
  *together* — the fundamental batching trade-off.
- Swap `--backend baseline` vs `onnx` vs `quant-dynamic` and re-run.

### 4. Read the tests

```bash
pytest
```

The batcher and cache tests show how to test async serving infrastructure
with fake backends — no model download needed.

## Project layout

```
src/inference_opt/
├── config.py             # typed, centralized configuration
├── data.py               # synthetic review corpus
├── modeling.py           # model/tokenizer loading
├── distillation.py       # teacher → student training logic
├── backends/             # one file per optimization technique
│   ├── base.py           # InferenceBackend interface + registry
│   └── ...
├── benchmark/
│   ├── harness.py        # warmup, percentiles, device sync
│   └── report.py         # rich table + JSON artifact
└── serving/
    ├── cache.py          # thread-safe LRU with hit-rate stats
    ├── batcher.py        # asyncio dynamic micro-batching
    └── server.py         # FastAPI app: cache → batcher → backend
scripts/                  # CLI entry points (benchmark, distill, serve, load test)
tests/                    # unit tests for the pure-logic pieces
```

## Where to go next (advanced topics not covered here)

- **Static quantization / QAT** — calibrate activation ranges offline.
- **TensorRT / CoreML execution providers** — hardware-specific compilers.
- **KV-cache management, paged attention, continuous batching** (vLLM) — the
  generative-LLM analogues of the batching ideas here.
- **Speculative decoding** — a small model drafts, the big model verifies;
  conceptually distillation's sibling.
- **torchao / bitsandbytes** — 4-bit and mixed INT8 GPU quantization.
