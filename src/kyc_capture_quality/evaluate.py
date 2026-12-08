from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from .contracts import ISSUE_NAMES
from .data import SmartDocQualityDataset
from .metrics import classification_metrics, quality_regression_metrics
from .model import QualityModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and benchmark quality model")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    dataset = SmartDocQualityDataset(args.manifest, "test")
    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.workers, shuffle=False
    )
    package = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = QualityModel(pretrained=False).to(device)
    model.load_state_dict(package["model"])
    model.eval()

    probabilities: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    scores: list[torch.Tensor] = []
    score_targets: list[torch.Tensor] = []
    latency_ms: list[float] = []
    for images, batch_targets, batch_score_targets in loader:
        images = images.to(device)
        started = perf_counter()
        defect_logits, quality_logits = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = (perf_counter() - started) * 1000 / images.shape[0]
        latency_ms.extend([elapsed] * images.shape[0])
        probabilities.append(torch.sigmoid(defect_logits).cpu())
        targets.append(batch_targets)
        scores.append(torch.sigmoid(quality_logits).cpu())
        score_targets.append(batch_score_targets)

    metrics = classification_metrics(torch.cat(probabilities), torch.cat(targets), torch.cat(scores))
    quality_metrics = quality_regression_metrics(torch.cat(scores), torch.cat(score_targets))
    per_issue = {}
    for index, name in enumerate(ISSUE_NAMES):
        per_issue[name] = {
            "precision": metrics["precision"][index],
            "recall": metrics["recall"][index],
            "f1": metrics["f1"][index],
        }
    report = {
        "samples": len(dataset),
        "macro_f1": metrics["macro_f1"],
        "recapture_recall": metrics["recapture_recall"],
        "false_reject_rate": metrics["false_reject_rate"],
        "recapture_samples": metrics["recapture_samples"],
        "clean_samples": metrics["clean_samples"],
        "ocr_quality_mae": quality_metrics["mae"],
        "ocr_quality_pearson": quality_metrics["pearson"],
        "per_issue": per_issue,
        "latency_ms_per_image": {
            "p50": float(np.percentile(latency_ms, 50)),
            "p95": float(np.percentile(latency_ms, 95)),
        },
        "checkpoint_size_mb": args.checkpoint.stat().st_size / 1_000_000,
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

