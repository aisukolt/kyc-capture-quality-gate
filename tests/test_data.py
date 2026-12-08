import csv
from pathlib import Path

import pytest
from PIL import Image

from kyc_capture_quality.contracts import ISSUE_NAMES
from kyc_capture_quality.data import SmartDocQualityDataset


def test_dataset_preserves_real_labels_and_adds_missing_synthetic_issues(tmp_path: Path) -> None:
    image_path = tmp_path / "document.png"
    Image.new("RGB", (96, 64), "white").save(image_path)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["path", "group_id", "split", *ISSUE_NAMES, "quality_score"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "path": image_path,
                "group_id": "D1",
                "split": "train",
                "blur": 1,
                "low_light": 0,
                "glare": 0,
                "perspective": 1,
                "cutoff_or_too_small": 0,
                "quality_score": 0.83,
            }
        )

    dataset = SmartDocQualityDataset(manifest, "train")
    assert len(dataset) == 3
    base_image, base_labels, base_quality = dataset[0]
    assert base_image.shape == (3, 224, 224)
    assert base_labels.tolist() == [1.0, 0.0, 0.0, 1.0, 0.0]
    assert base_quality.item() == pytest.approx(0.83)

    _, glare_labels, glare_quality = dataset[1]
    assert glare_labels.tolist() == [1.0, 0.0, 1.0, 1.0, 0.0]
    assert 0.0 <= glare_quality.item() < base_quality.item()

