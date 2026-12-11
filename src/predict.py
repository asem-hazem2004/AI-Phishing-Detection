"""Apply the local TF-IDF model to one inert text string."""

from collections.abc import Iterable
from pathlib import Path

import joblib

from src.config import MAX_EMAIL_CHARS
from src.text import normalize_text


class InvalidEmail(ValueError):
    """The submitted text is empty, too long, or has no known words."""


def load_bundle(path: Path) -> dict:
    """Load only the model file written by this project's training command."""
    return joblib.load(path)


def predict_email(bundle: dict, model_id: str, text: str) -> int:
    """Return a binary label, keeping the submitted text in memory."""
    return predict_models(bundle, (model_id,), text)[model_id]


def predict_models(bundle: dict, model_ids: Iterable[str], text: str) -> dict[str, int]:
    """Normalize and vectorize one submission for the requested models."""
    if not isinstance(text, str) or not text.strip():
        raise InvalidEmail("Enter the text of an email before analyzing it.")
    if len(text) > MAX_EMAIL_CHARS:
        raise InvalidEmail(f"Use at most {MAX_EMAIL_CHARS:,} characters.")

    cleaned = normalize_text(text)
    if not cleaned:
        raise InvalidEmail("The message needs words to analyze. Paste its subject or body text.")
    features = bundle["vectorizer"].transform([cleaned])
    if features.nnz == 0:
        raise InvalidEmail("The models found no familiar words. Try a longer message in the selected language.")
    return {model_id: int(bundle["models"][model_id].predict(features)[0]) for model_id in model_ids}
