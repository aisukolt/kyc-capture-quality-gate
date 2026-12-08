from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def infer_group_id(path: Path, root: Path) -> str:
    relative = path.relative_to(root)
    if relative.parent != Path("."):
        return relative.parent.as_posix()
    prefix = re.split(r"[_-]", relative.stem, maxsplit=1)[0]
    return prefix or relative.stem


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
        for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise RuntimeError(f"No supported images found under {data_dir}")

    rows = []
    groups_by_split: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    for image in images:
        group_id = infer_group_id(image, data_dir)
        split = split_for(group_id)
        groups_by_split[split].add(group_id)
        rows.append({"path": str(image), "group_id": group_id, "split": split})

    if groups_by_split["train"] & groups_by_split["validation"]:
        raise AssertionError("Group leakage between train and validation")
    if groups_by_split["train"] & groups_by_split["test"]:
        raise AssertionError("Group leakage between train and test")
    if groups_by_split["validation"] & groups_by_split["test"]:
        raise AssertionError("Group leakage between validation and test")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["path", "group_id", "split"])
        writer.writeheader()
        writer.writerows(rows)

    counts = {split: sum(row["split"] == split for row in rows) for split in groups_by_split}
    print(f"Wrote {len(rows)} images to {args.output}")
    print(f"Split counts: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
