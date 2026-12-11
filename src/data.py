"""Validate a text-and-label CSV and remove records that could bias the split."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd

from src.config import LEGITIMATE, PHISHING
from src.text import normalize_text

_LABEL_ALIASES = {
    "0": LEGITIMATE,
    "0.0": LEGITIMATE,
    "legitimate": LEGITIMATE,
    "legitimate email": LEGITIMATE,
    "ham": LEGITIMATE,
    "benign": LEGITIMATE,
    "safe email": LEGITIMATE,
    "1": PHISHING,
    "1.0": PHISHING,
    "phishing": PHISHING,
    "phishing email": PHISHING,
    "potential phishing": PHISHING,
}


def class_counts(labels: pd.Series) -> dict[str, int]:
    """Return JSON-compatible counts for both classes, including zero counts."""
    counts = labels.value_counts()
    return {str(label): int(counts.get(label, 0)) for label in (LEGITIMATE, PHISHING)}


def load_dataset(path: Path) -> tuple[pd.DataFrame, dict]:
    """Clean labels and text, removing exact repeats and all label conflicts."""
    contents = path.read_bytes()
    frame = pd.read_csv(BytesIO(contents), dtype="string", encoding="utf-8-sig", keep_default_na=False)
    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError("The CSV must contain text and label columns.")
    labels = frame["label"].str.strip().str.casefold().map(_LABEL_ALIASES)
    text = frame["text"].map(normalize_text)
    valid_label = labels.notna()
    has_text = text.ne("")
    cleaned = pd.DataFrame({"text": text, "label": labels}).loc[valid_label & has_text].copy()
    cleaned["label"] = cleaned["label"].astype("int64")

    conflicting = cleaned.groupby("text", sort=False)["label"].transform("nunique").gt(1)
    cleaned = cleaned.loc[~conflicting]
    duplicate = cleaned["text"].duplicated()
    cleaned = cleaned.loc[~duplicate]
    if "source_family" in frame:
        cleaned = cleaned.assign(source_family=frame.loc[cleaned.index, "source_family"])

    stats = {
        "sha256": sha256(contents).hexdigest(),
        "input_rows": len(frame),
        "input_class_counts": class_counts(labels),
        "dropped_invalid_label": int((~valid_label).sum()),
        "dropped_empty_text": int((valid_label & ~has_text).sum()),
        "dropped_conflicting_rows": int(conflicting.sum()),
        "dropped_duplicate_rows": int(duplicate.sum()),
        "cleaned_rows": len(cleaned),
        "cleaned_class_counts": class_counts(cleaned["label"]),
    }
    return cleaned, stats
