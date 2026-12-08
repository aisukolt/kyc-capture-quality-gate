import csv
from pathlib import Path

from PIL import Image

from kyc_capture_quality.contracts import ISSUE_NAMES
from kyc_capture_quality.data import SyntheticQualityDataset


def test_dataset_returns_clean_and_one_variant_per_issue(tmp_path: Path) -> None:
    image_path = tmp_path / "document.png"
    Image.new("RGB", (96, 64), "white").save(image_path)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["path", "group_id", "split"])
        writer.writeheader()
        writer.writerow({"path": image_path, "group_id": "doc-1", "split": "train"})

    dataset = SyntheticQualityDataset(manifest, "train")
    assert len(dataset) == len(ISSUE_NAMES) + 1
    clean_image, clean_labels, clean_quality = dataset[0]
    assert clean_image.shape == (3, 224, 224)
    assert clean_labels.sum().item() == 0
    assert clean_quality.item() == 1.0

    _, blur_labels, blur_quality = dataset[1]
    assert blur_labels[0].item() == 1.0
    assert 0.0 <= blur_quality.item() < 1.0

