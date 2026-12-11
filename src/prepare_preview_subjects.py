"""Prepare redacted display subjects from the pinned SpaPhish v5 release."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from src.config import DATASET_PATH
from src.email_previews import SPANISH_SUBJECTS, redacted_subject
from src.prepare_dataset import SOURCE_SHA256, read_release
from src.text import normalize_text


def build_subjects(release: bytes, archive: bytes) -> dict:
    """Verify row order against the archived derivative before assigning subjects."""
    columns = {"subject", "body", "label"}
    source = pd.read_csv(
        BytesIO(release), encoding="utf-8-sig", dtype="string", keep_default_na=False,
        usecols=lambda column: column.strip().casefold() in columns,
    )
    source.columns = source.columns.str.strip().str.lower()
    archived = pd.read_csv(BytesIO(archive), encoding="utf-8-sig", dtype="string", keep_default_na=False)
    combined = (source["subject"] + " " + source["body"]).map(normalize_text)
    labels = source["label"].str.strip()
    if (
        len(source) != len(archived)
        or not combined.eq(archived["text"]).all()
        or not labels.eq(archived["label"]).all()
        or not labels.isin(["0", "1"]).all()
    ):
        raise ValueError("The verified source rows do not match the archived study dataset.")

    subjects = {}
    for row_id, (title, label) in enumerate(zip(source["subject"], labels, strict=True), start=1):
        if subject := redacted_subject(title, "es", int(label)):
            subjects[str(row_id)] = subject
    return {
        "dataset_sha256": sha256(archive).hexdigest(),
        "source_sha256": sha256(release).hexdigest(),
        "subjects": subjects,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local copy of the original SpaPhish CSV")
    parser.add_argument("--output", type=Path, default=SPANISH_SUBJECTS)
    args = parser.parse_args()
    try:
        subjects = build_subjects(read_release(args.source), DATASET_PATH.read_bytes())
        if subjects["source_sha256"] != SOURCE_SHA256:
            raise ValueError("The subject source did not match the pinned release.")
        encoded = (json.dumps(subjects, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        with NamedTemporaryFile(dir=args.output.parent, suffix=".tmp", delete=False) as temp:
            pending = Path(temp.name)
            temp.write(encoded)
        try:
            pending.replace(args.output)
        finally:
            pending.unlink(missing_ok=True)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Subject preparation failed. {error}\n")
    print(f"Verified and saved {len(subjects['subjects']):,} redacted subjects.")


if __name__ == "__main__":
    main()
