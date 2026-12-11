"""Build a text-only English simulation dataset from the pinned Zenodo release."""

import argparse
import json
from hashlib import md5, sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import pandas as pd

from src.config import (
    DATASET_LICENSE,
    ENGLISH_DATASET_DOI,
    ENGLISH_DATASET_NAME,
    ENGLISH_DATASET_PATH,
    ENGLISH_DATASET_URL,
    ENGLISH_METADATA_PATH,
)
from src.data import class_counts
from src.grouping import merge_source_families
from src.text import normalize_text

TEXT_FILE = "Phishing_validation_emails_v3.csv"
TEMPLATE_FILE = "phishing_v3_metadata.csv"
RELEASE_FILES = {
    TEXT_FILE: (378_741, "7047687b5a0040907f40b8728cfd3d68"),
    TEMPLATE_FILE: (119_412, "3b79f7817d7f9f631032689c506b3414"),
}
_LABELS = {"Safe Email": 0, "Phishing Email": 1}


def read_release_file(filename: str, source_dir: Path | None = None) -> bytes:
    """Verify the published length and checksum before reading a CSV."""
    size, checksum = RELEASE_FILES[filename]
    if source_dir is None:
        request = Request(f"{ENGLISH_DATASET_URL}/files/{filename}?download=1")
        with urlopen(request, timeout=35) as stream:
            contents = stream.read(size + 1)
    else:
        with (source_dir / filename).open("rb") as stream:
            contents = stream.read(size + 1)
    if len(contents) != size or md5(contents, usedforsecurity=False).hexdigest() != checksum:
        raise ValueError(f"{filename} does not match the pinned Zenodo release.")
    return contents


def make_derivative(text_csv: bytes, template_csv: bytes) -> tuple[pd.DataFrame, dict]:
    """Keep publisher-generated messages and retain obscured template groups for splitting."""
    email = pd.read_csv(BytesIO(text_csv), dtype="string", keep_default_na=False)
    scope = ["record_id", "email_type", "source_category", "template_id"]
    metadata = pd.read_csv(BytesIO(template_csv), usecols=scope, dtype="string", keep_default_na=False)
    if metadata["record_id"].tolist() != [str(row) for row in range(1, len(email) + 1)]:
        raise ValueError("Template metadata must match the order of the text records.")
    if not metadata["email_type"].eq(email["Email Type"]).all():
        raise ValueError("The source files disagree on the message labels.")
    labels = email["Email Type"].map(_LABELS)
    if labels.isna().any():
        raise ValueError("The release contains an unsupported label.")

    keep = metadata["source_category"].eq("generated_v3")
    templates = metadata.loc[keep, "template_id"]
    if templates.empty or templates.isin(["", "ORIGINAL"]).any():
        raise ValueError("Every generated message must have a documented template ID.")
    texts = email.loc[keep, "Email Text"].map(normalize_text)
    families = merge_source_families(texts.tolist(), templates.tolist())
    derivative = pd.DataFrame({"text": texts, "label": labels[keep], "source_family": families})
    stats = {
        "release_rows": len(email),
        "release_class_counts": class_counts(labels),
        "excluded_original_rows": int((~keep).sum()),
        "excluded_original_class_counts": class_counts(labels[~keep]),
        "sample_rows": len(derivative),
        "sample_class_counts": class_counts(derivative["label"]),
        "source_template_count": templates.nunique(),
        "source_family_count": derivative["source_family"].nunique(),
    }
    return derivative, stats


def _replace_file(path: Path, contents: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        temporary.write(contents)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Folder containing both official Zenodo CSVs")
    args = parser.parse_args()
    try:
        published = {name: read_release_file(name, args.source_dir) for name in RELEASE_FILES}
        dataset, stats = make_derivative(published[TEXT_FILE], published[TEMPLATE_FILE])
        csv = dataset.to_csv(index=False, lineterminator="\n").encode("utf-8")
        provenance = {
            "name": ENGLISH_DATASET_NAME,
            "doi": ENGLISH_DATASET_DOI,
            "url": ENGLISH_DATASET_URL,
            "license": DATASET_LICENSE,
            "data_type": "synthetic",
            "release_files": {
                name: {"bytes": size, "md5": checksum, "sha256": sha256(published[name]).hexdigest()}
                for name, (size, checksum) in RELEASE_FILES.items()
            },
            "csv_bytes": len(csv),
            "csv_sha256": sha256(csv).hexdigest(),
            **stats,
        }
        ENGLISH_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        _replace_file(ENGLISH_DATASET_PATH, csv)
        _replace_file(ENGLISH_METADATA_PATH, (json.dumps(provenance, indent=2) + "\n").encode("utf-8"))
    except (OSError, ValueError) as error:
        parser.exit(1, f"English dataset preparation failed. {error}\n")
    print(f"Saved {len(dataset):,} sanitized English simulation records and provenance to dataset/.")


if __name__ == "__main__":
    main()
