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


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    group_id: str
    split: str


def load_manifest(path: Path, split: str) -> list[ImageRecord]:
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    records = [
        ImageRecord(Path(row["path"]), row["group_id"], row["split"])
        for row in rows
        if row["split"] == split
    ]
    if not records:
        raise RuntimeError(f"No records for split '{split}' in {path}")
    return records


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class SyntheticQualityDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, manifest: Path, split: str) -> None:
        self.records = load_manifest(manifest, split)
        self.transform = build_transform()
        self.variant_count = len(ISSUE_NAMES) + 1

    def __len__(self) -> int:
        return len(self.records) * self.variant_count

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        record = self.records[index // self.variant_count]
        variant = index % self.variant_count
        issue = None if variant == 0 else ISSUE_NAMES[variant - 1]
        seed_material = f"{record.path}:{variant}".encode()
        seed = int(hashlib.sha256(seed_material).hexdigest()[:8], 16)
        rng = random.Random(seed)
        severity = 0.0 if issue is None else rng.uniform(0.45, 0.95)

        with Image.open(record.path) as source:
            image = apply_corruption(source, issue, severity, rng)
        labels = torch.zeros(len(ISSUE_NAMES), dtype=torch.float32)
        if issue is not None:
            labels[ISSUE_NAMES.index(issue)] = 1.0
        quality = torch.tensor([1.0 - severity], dtype=torch.float32)
        return self.transform(image), labels, quality

