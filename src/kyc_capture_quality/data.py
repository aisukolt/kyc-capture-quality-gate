from __future__ import annotations

import csv
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .contracts import ISSUE_NAMES
from .corruptions import apply_corruption

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = (224, 224)


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    group_id: str
    split: str
    labels: tuple[float, ...]
    quality_score: float


def load_manifest(path: Path, split: str) -> list[ImageRecord]:
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    records = [
        ImageRecord(
            Path(row["path"]),
            row["group_id"],
            row["split"],
            tuple(float(row[name]) for name in ISSUE_NAMES),
            float(row["quality_score"]),
        )
        for row in rows
        if row["split"] == split
    ]
    if not records:
        raise RuntimeError(f"No records for split '{split}' in {path}")
    return records


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class SmartDocQualityDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, manifest: Path, split: str) -> None:
        self.records = load_manifest(manifest, split)
        self.transform = build_transform()
        self.synthetic_issues = ("glare", "cutoff_or_too_small")
        self.variant_count = len(self.synthetic_issues) + 1

    def __len__(self) -> int:
        return len(self.records) * self.variant_count

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        record = self.records[index // self.variant_count]
        variant = index % self.variant_count
        issue = None if variant == 0 else self.synthetic_issues[variant - 1]
        seed_material = f"{record.path}:{variant}".encode()
        seed = int(hashlib.sha256(seed_material).hexdigest()[:8], 16)
        rng = random.Random(seed)
        severity = 0.0 if issue is None else rng.uniform(0.45, 0.95)

        with Image.open(record.path) as source:
            resized = source.convert("RGB").resize(INPUT_SIZE, Image.Resampling.BICUBIC)
            image = apply_corruption(resized, issue, severity, rng)
        labels = torch.tensor(record.labels, dtype=torch.float32)
        if issue is not None:
            labels[ISSUE_NAMES.index(issue)] = 1.0
        quality_score = record.quality_score if issue is None else min(
            record.quality_score, 1.0 - severity
        )
        quality = torch.tensor([quality_score], dtype=torch.float32)
        return self.transform(image), labels, quality

