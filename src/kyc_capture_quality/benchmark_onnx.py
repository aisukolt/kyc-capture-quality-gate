from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .data import SmartDocQualityDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark FP32 and INT8 ONNX models")
    parser.add_argument("--fp32", type=Path, required=True)
    parser.add_argument("--int8", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def percentile(values: list[float], quantile: float) -> float:
    return float(np.percentile(np.asarray(values), quantile))


def main() -> int:
    args = parse_args()
    dataset = SmartDocQualityDataset(args.manifest, "test")
    sample_count = min(args.samples, len(dataset))
    if sample_count < 1:
        raise ValueError("Benchmark needs at least one sample")

    providers = ["CPUExecutionProvider"]
    fp32_session = ort.InferenceSession(str(args.fp32), providers=providers)
    int8_session = ort.InferenceSession(str(args.int8), providers=providers)
    inputs = [
        np.expand_dims(dataset[index][0].numpy(), axis=0) for index in range(sample_count)
    ]

    for image in inputs[: min(10, sample_count)]:
        fp32_session.run(["scores"], {"images": image})
        int8_session.run(["scores"], {"images": image})

    latencies: dict[str, list[float]] = {"fp32": [], "int8": []}
    deviations: list[float] = []
    for image in inputs:
        start = time.perf_counter()
        fp32_scores = fp32_session.run(["scores"], {"images": image})[0]
        latencies["fp32"].append((time.perf_counter() - start) * 1_000)

        start = time.perf_counter()
        int8_scores = int8_session.run(["scores"], {"images": image})[0]
        latencies["int8"].append((time.perf_counter() - start) * 1_000)
        deviations.append(float(np.mean(np.abs(fp32_scores - int8_scores))))

    report = {
        "samples": sample_count,
        "fp32": {
            "size_mb": args.fp32.stat().st_size / 1_000_000,
            "latency_ms": {
                "p50": percentile(latencies["fp32"], 50),
                "p95": percentile(latencies["fp32"], 95),
            },
        },
        "int8": {
            "size_mb": args.int8.stat().st_size / 1_000_000,
            "latency_ms": {
                "p50": percentile(latencies["int8"], 50),
                "p95": percentile(latencies["int8"], 95),
            },
        },
        "mean_absolute_output_delta": float(np.mean(deviations)),
    }
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
