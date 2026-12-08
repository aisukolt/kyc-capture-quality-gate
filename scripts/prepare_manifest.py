from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

from kyc_capture_quality.contracts import ISSUE_NAMES

DOCUMENT_PATTERN = re.compile(r"_D(?P<document>\d+)_")
LIGHT_PATTERN = re.compile(r"_L(?P<light>\d+)_")
ANGLE_PATTERN = re.compile(r"_a(?P<a>-?\d+)_b(?P<b>-?\d+)(?:_|$)")
ACCURACY_PATTERN = re.compile(
    r"^\s*(?P<accuracy>-?\d+(?:\.\d+)?)%\s+Accuracy\s*$", re.MULTILINE
)
BLUR_PATTERN = re.compile(r"_(?:Mb|Ob)[^_]*$")


def infer_group_id(path: Path, root: Path) -> str:
    del root
    match = DOCUMENT_PATTERN.search(path.stem)
    if not match:
        raise ValueError(f"Cannot infer SmartDoc document ID from: {path.name}")
    return f"D{int(match.group('document'))}"


def capture_labels(path: Path) -> dict[str, int]:
    light_match = LIGHT_PATTERN.search(path.stem)
    angle_match = ANGLE_PATTERN.search(path.stem)
    if not light_match or not angle_match:
        raise ValueError(f"Cannot parse SmartDoc capture parameters from: {path.name}")
    light = int(light_match.group("light"))
    angle_a = int(angle_match.group("a"))
    angle_b = int(angle_match.group("b"))
    return {
        "blur": int(bool(BLUR_PATTERN.search(path.stem))),
        "low_light": int(light in {3, 4, 5}),
        "glare": 0,
        "perspective": int(angle_a != 0 or angle_b != 0),
        "cutoff_or_too_small": 0,
    }


def quality_score(path: Path) -> float:
    accuracy_path = path.parent.parent / "OCR_Accuracy_Finereader" / f"{path.stem}.cacc.txt"
    if not accuracy_path.is_file():
        raise FileNotFoundError(f"Finereader accuracy report not found: {accuracy_path}")
    match = ACCURACY_PATTERN.search(accuracy_path.read_text(encoding="utf-8", errors="replace"))
    if not match:
        raise ValueError(f"Cannot parse OCR accuracy from: {accuracy_path}")
    accuracy = float(match.group("accuracy")) / 100.0
    return min(max(accuracy, 0.0), 1.0)


def split_for(group_id: str) -> str:
    bucket = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "validation"
    return "test"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create group-aware SmartDoc image manifest")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    images = sorted(
        path.resolve()
        for path in data_dir.rglob("*.jpg")
        if path.parent.name == "Images" and "Captured_Images" in path.parts
    )
    if not images:
        raise RuntimeError(f"No supported images found under {data_dir}")

    rows = []
    groups_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    for image in images:
        group_id = infer_group_id(image, data_dir)
        split = split_for(group_id)
        groups_by_split[split].add(group_id)
        labels = capture_labels(image)
        rows.append(
            {
                "path": str(image),
                "group_id": group_id,
                "split": split,
                **labels,
                "quality_score": quality_score(image),
            }
        )

    if groups_by_split["train"] & groups_by_split["validation"]:
        raise AssertionError("Group leakage between train and validation")
    if groups_by_split["train"] & groups_by_split["test"]:
        raise AssertionError("Group leakage between train and test")
    if groups_by_split["validation"] & groups_by_split["test"]:
        raise AssertionError("Group leakage between validation and test")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["path", "group_id", "split", *ISSUE_NAMES, "quality_score"],
        )
        writer.writeheader()
        writer.writerows(rows)

    counts = {split: sum(row["split"] == split for row in rows) for split in groups_by_split}
    print(f"Wrote {len(rows)} images to {args.output}")
    print(f"Split counts: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
