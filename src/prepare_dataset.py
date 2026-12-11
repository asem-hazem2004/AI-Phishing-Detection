"""Build the local, text-only derivative of the official SpaPhish v5 CSV."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import pandas as pd

from src.config import DATASET_PATH
from src.text import normalize_text

SOURCE_FILE_URL = (
    "https://data.mendeley.com/public-files/datasets/hz2d6gz7pc/"
    "files/f796c8e2-3768-4c2d-8b73-48f0d7771de5/file_downloaded?download=1"
)
SOURCE_SHA256 = "656b2245d58da72d640680e5c2a168673a130b38607f2a427c773bbb167e995e"
SOURCE_SIZE = 5_098_917


def read_release(source_path: Path | None) -> bytes:
    """Read the pinned CSV, checking the repository's published file digest."""
    if source_path is None:
        request = Request(SOURCE_FILE_URL, headers={"User-Agent": "SpaPhish Academic Dataset Reader/1.0"})
        with urlopen(request, timeout=45) as response:
            source = response.read(SOURCE_SIZE + 1)
    else:
        with source_path.open("rb") as file:
            source = file.read(SOURCE_SIZE + 1)
    if len(source) != SOURCE_SIZE or sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("The CSV does not match the official SpaPhish v5 file.")
    return source


def write_sanitized_dataset(source: bytes, output_path: Path) -> int:
    """Read just the text and label columns and publish a sanitized CSV."""
    columns = {"subject", "body", "label"}
    frame = pd.read_csv(
        BytesIO(source),
        sep=",",
        encoding="utf-8-sig",
        usecols=lambda name: name.strip().casefold() in columns,
        dtype="string",
        keep_default_na=False,
    )
    frame.columns = frame.columns.str.strip().str.lower()
    if set(frame.columns) != columns:
        raise ValueError("The release must contain subject, body, and label columns.")
    texts = (frame["subject"] + " " + frame["body"]).map(normalize_text)
    sanitized = pd.DataFrame({"text": texts, "label": frame["label"].str.strip()})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        sanitized.to_csv(temp_path, index=False, encoding="utf-8", lineterminator="\n")
        temp_path.replace(output_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return len(sanitized)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Existing copy of the official SpaPhish v5 CSV")
    parser.add_argument("--output", type=Path, default=DATASET_PATH)
    args = parser.parse_args()

    try:
        row_count = write_sanitized_dataset(read_release(args.source), args.output)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Dataset preparation failed. {error}\n")
    print(f"Wrote {row_count:,} text and label rows to {args.output}")


if __name__ == "__main__":
    main()
