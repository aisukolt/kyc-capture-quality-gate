from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

from .data import SyntheticQualityDataset


class SmartDocCalibrationReader(CalibrationDataReader):
    def __init__(self, manifest: Path, max_samples: int) -> None:
        dataset = SyntheticQualityDataset(manifest, "validation")
        count = min(max_samples, len(dataset))
        self.samples = iter(
            {"images": np.expand_dims(dataset[index][0].numpy(), axis=0)}
            for index in range(count)
        )

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self.samples, None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Static INT8 quantization for ONNX model")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-samples", type=int, default=128)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reader = SmartDocCalibrationReader(args.manifest, args.calibration_samples)
    quantize_static(
        model_input=str(args.model),
        model_output=str(args.output),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    print(f"Quantized {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
