from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from .model import QualityModel


class ExportModel(nn.Module):
    def __init__(self, model: QualityModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        defects, quality = self.model(images)
        return torch.cat((torch.sigmoid(defects), torch.sigmoid(quality)), dim=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export quality model to ONNX")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    package = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = QualityModel(pretrained=False)
    model.load_state_dict(package["model"])
    model.eval()
    export_model = ExportModel(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        export_model,
        torch.zeros(1, 3, 224, 224),
        args.output,
        input_names=["images"],
        output_names=["scores"],
        dynamic_axes={"images": {0: "batch"}, "scores": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    print(f"Exported {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

