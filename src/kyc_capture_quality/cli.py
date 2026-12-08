from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from .gate import HeuristicQualityGate, TorchQualityGate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze one document capture")
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    gate = TorchQualityGate(args.checkpoint) if args.checkpoint else HeuristicQualityGate()
    with Image.open(args.image) as image:
        result = gate.analyze(image)
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

