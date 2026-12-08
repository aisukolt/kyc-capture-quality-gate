from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = (
    "https://zenodo.org/records/5293201/files/"
    "Dataset%20SmartDoc-QA.zip?download=1"
)
FILENAME = "Dataset SmartDoc-QA.zip"
EXPECTED_MD5 = "643c5e54606626694b17ac5b8984baab"


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing = destination.stat().st_size if destination.exists() else 0
    request = urllib.request.Request(url)
    if existing:
        request.add_header("Range", f"bytes={existing}-")

    try:
        response = urllib.request.urlopen(request)
    except urllib.error.HTTPError as error:
        if error.code == 416 and destination.exists():
            print("Archive already downloaded; verifying checksum.")
            return
        raise

    with response:
        resumed = existing > 0 and response.status == 206
        mode = "ab" if resumed else "wb"
        if existing and not resumed:
            print("Server ignored resume range; restarting download.")
        total = response.headers.get("Content-Length")
        remaining = int(total) if total else None
        downloaded = existing if resumed else 0
        final_size = downloaded + remaining if remaining is not None else None

        with destination.open(mode) as output:
            while chunk := response.read(8 * 1024 * 1024):
                output.write(chunk)
                downloaded += len(chunk)
                if final_size:
                    print(
                        f"\rDownloaded {downloaded / 2**30:.2f} / "
                        f"{final_size / 2**30:.2f} GiB",
                        end="",
                        flush=True,
                    )
    print()


def md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as package:
        for member in package.infolist():
            target = (destination / member.filename).resolve()
            if root != target and root not in target.parents:
                raise ValueError(f"Unsafe archive path: {member.filename}")
        package.extractall(destination)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download official SmartDoc-QA archive")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--extract", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    archive = args.output_dir / FILENAME
    download(URL, archive)

    actual_md5 = md5(archive)
    if actual_md5 != EXPECTED_MD5:
        print(
            f"Checksum mismatch: expected {EXPECTED_MD5}, got {actual_md5}",
            file=sys.stderr,
        )
        return 1

    print(f"Checksum OK: {actual_md5}")
    if args.extract:
        extract_dir = args.output_dir / "extracted"
        safe_extract(archive, extract_dir)
        print(f"Extracted to {extract_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

