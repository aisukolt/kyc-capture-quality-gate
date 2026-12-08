from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import SyntheticQualityDataset
from .metrics import classification_metrics
from .model import QualityModel, quality_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train KYC capture quality model")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.inference_mode()
def validate(model: QualityModel, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    all_probabilities: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_scores: list[torch.Tensor] = []
    for images, targets, scores in loader:
        images, targets, scores = images.to(device), targets.to(device), scores.to(device)
        defect_logits, quality_logits = model(images)
        losses.append(float(quality_loss(defect_logits, quality_logits, targets, scores)))
        all_probabilities.append(torch.sigmoid(defect_logits).cpu())
        all_targets.append(targets.cpu())
        all_scores.append(torch.sigmoid(quality_logits).cpu())
    metrics = classification_metrics(
        torch.cat(all_probabilities), torch.cat(all_targets), torch.cat(all_scores)
    )
    return float(np.mean(losses)), float(metrics["macro_f1"])


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    train_data = SyntheticQualityDataset(args.manifest, "train")
    validation_data = SyntheticQualityDataset(args.manifest, "validation")
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = QualityModel(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_f1 = -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, targets, scores in train_loader:
            images, targets, scores = images.to(device), targets.to(device), scores.to(device)
            optimizer.zero_grad(set_to_none=True)
            defect_logits, quality_logits = model(images)
            loss = quality_loss(defect_logits, quality_logits, targets, scores)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach())

        validation_loss, validation_f1 = validate(model, validation_loader, device)
        train_loss = running_loss / max(len(train_loader), 1)
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"validation_loss={validation_loss:.4f} macro_f1={validation_f1:.4f}"
        )
        if validation_f1 > best_f1:
            best_f1 = validation_f1
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_version": "mobilenetv3-small-v1",
                    "validation_macro_f1": validation_f1,
                },
                args.output,
            )
    print(f"Saved best checkpoint to {args.output} with macro_f1={best_f1:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

