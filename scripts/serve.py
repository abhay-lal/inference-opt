#!/usr/bin/env python
"""Start the sentiment classification server.

Usage:
    python scripts/serve.py                    # ONNX backend (default)
    python scripts/serve.py --backend quant-dynamic
    python scripts/serve.py --batch-timeout-ms 20 --max-batch-size 64
"""

from __future__ import annotations

import argparse

import uvicorn

from inference_opt.backends import available_backends
from inference_opt.config import ServingConfig
from inference_opt.serving.server import create_app


def main() -> None:
    defaults = ServingConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default=defaults.backend,
                        choices=sorted(available_backends()))
    parser.add_argument("--host", default=defaults.host)
    parser.add_argument("--port", type=int, default=defaults.port)
    parser.add_argument("--max-batch-size", type=int, default=defaults.max_batch_size)
    parser.add_argument("--batch-timeout-ms", type=float, default=defaults.batch_timeout_ms)
    args = parser.parse_args()

    config = ServingConfig(
        backend=args.backend,
        host=args.host,
        port=args.port,
        max_batch_size=args.max_batch_size,
        batch_timeout_ms=args.batch_timeout_ms,
    )
    uvicorn.run(create_app(config), host=config.host, port=config.port)


if __name__ == "__main__":
    main()
