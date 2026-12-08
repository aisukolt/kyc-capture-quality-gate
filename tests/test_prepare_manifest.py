from pathlib import Path

import pytest

from scripts.prepare_manifest import capture_labels, infer_group_id, quality_score


def test_smartdoc_filename_produces_document_group_and_capture_labels() -> None:
    path = Path("M_Img_WP_D10_L4_r35_a-10_b0_Ob820.jpg")

    assert infer_group_id(path, Path(".")) == "D10"
    assert capture_labels(path) == {
        "blur": 1,
        "low_light": 1,
        "glare": 0,
        "perspective": 1,
        "cutoff_or_too_small": 0,
    }


def test_quality_score_reads_first_finereader_character_accuracy(tmp_path: Path) -> None:
    image_dir = tmp_path / "Captured_Images" / "Nokia_phone" / "Images"
    accuracy_dir = image_dir.parent / "OCR_Accuracy_Finereader"
    image_dir.mkdir(parents=True)
    accuracy_dir.mkdir()
    image = image_dir / "S_Img_WP_D1_L2_r35_a0_b0.jpg"
    report = accuracy_dir / "S_Img_WP_D1_L2_r35_a0_b0.cacc.txt"
    report.write_text(
        "UNLV-ISRI OCR Accuracy Report\n   87.25%  Accuracy\n   99.00%  Accuracy After Correction\n",
        encoding="utf-8",
    )

    assert quality_score(image) == pytest.approx(0.8725)


def test_quality_score_clamps_negative_isri_accuracy(tmp_path: Path) -> None:
    image_dir = tmp_path / "Captured_Images" / "Nokia_phone" / "Images"
    accuracy_dir = image_dir.parent / "OCR_Accuracy_Finereader"
    image_dir.mkdir(parents=True)
    accuracy_dir.mkdir()
    image = image_dir / "S_Img_WP_D1_L2_r35_a0_b0.jpg"
    report = accuracy_dir / "S_Img_WP_D1_L2_r35_a0_b0.cacc.txt"
    report.write_text("   -6.62%  Accuracy\n", encoding="utf-8")

    assert quality_score(image) == 0.0
