"""Inspect the grouped experiments without fitting or running a classifier."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CV_FOLDS, LANGUAGES, LEGITIMATE, MODEL_NAMES, PHISHING, RANDOM_STATE
from src.data import class_counts, load_dataset
from src.email_previews import EmailPreview, describe_email, read_spanish_subjects
from src.evaluation import binary_metrics

MAJORITY_VOTE = "majority_vote"
MAJORITY_NAME = "Majority vote"
SAMPLE_SIZE = 10
SAMPLE_SEED = RANDOM_STATE
_PREDICTION_COLUMNS = ["row_number", "group_id", "fold", "actual_label", *MODEL_NAMES]
_LABELS = (LEGITIMATE, PHISHING)


@dataclass(frozen=True)
class DisagreementAnalysis:
    records: pd.DataFrame
    correctness: pd.Series
    agreement_by_label: pd.DataFrame
    pairwise_counts: pd.DataFrame
    scores: pd.DataFrame

    @property
    def total(self) -> int:
        return len(self.records)

    @property
    def unanimous(self) -> int:
        return int(self.correctness.loc[0] + self.correctness.loc[3])

    @property
    def disagreements(self) -> int:
        return self.total - self.unanimous


@dataclass(frozen=True)
class DisagreementStudy:
    run_id: str
    analysis: DisagreementAnalysis
    previews: dict[int, EmailPreview] | None
    subjects: dict[int, str]


@dataclass(frozen=True)
class RecordFilters:
    actual: int | None = None
    correct_count: int | None = None
    classifier: str | None = None
    classifier_correct: bool = True
    record_id: str = ""


def analyze_predictions(predictions: pd.DataFrame) -> DisagreementAnalysis:
    """Calculate metrics on the same pooled out-of-fold rows for each classifier."""
    if predictions.empty or not set(_PREDICTION_COLUMNS).issubset(predictions.columns):
        raise ValueError("The saved prediction table is empty or incomplete.")
    records = predictions[_PREDICTION_COLUMNS].sort_values("row_number").reset_index(drop=True)
    actual = records["actual_label"]
    outputs = records[list(MODEL_NAMES)]
    if not actual.isin(_LABELS).all() or not outputs.isin(_LABELS).all(axis=None):
        raise ValueError("Every saved label and prediction must be binary.")
    ids = records["row_number"]
    if not ids.gt(0).all() or ids.duplicated().any():
        raise ValueError("Every saved evaluation row must have a unique positive ID.")

    matches = outputs.eq(actual, axis=0)
    records["correct_count"] = matches.sum(axis=1)
    records["correctness_pattern"] = matches.to_numpy(dtype=int) @ np.array([4, 2, 1])
    records["unanimous"] = records["correct_count"].isin((0, len(MODEL_NAMES)))
    records[MAJORITY_VOTE] = outputs.sum(axis=1).ge(2).astype(int)
    counts = records["correct_count"].value_counts().reindex(range(4), fill_value=0)
    by_label = pd.crosstab(actual, records["unanimous"]).reindex(
        index=_LABELS, columns=[True, False], fill_value=0,
    )
    pairwise = pd.DataFrame(
        {model: outputs.eq(outputs[model], axis=0).sum() for model in MODEL_NAMES},
        index=list(MODEL_NAMES),
    )
    scores = pd.DataFrame.from_dict(
        {model: binary_metrics(actual, records[model].to_numpy()) for model in (*MODEL_NAMES, MAJORITY_VOTE)},
        orient="index",
    ).rename_axis("model_id")
    return DisagreementAnalysis(records, counts, by_label, pairwise, scores)


def _verified_previews(
    records: pd.DataFrame, dataset_path: Path, digest: str, language: str, subjects: dict[int, str],
) -> dict[int, EmailPreview] | None:
    try:
        dataset, stats = load_dataset(dataset_path)
    except (OSError, ValueError):
        return None
    dataset.index = dataset.index + 1
    matched = dataset[["text", "label"]].reindex(records["row_number"])
    if (
        stats["sha256"] != digest
        or len(dataset) != len(records)
        or not np.array_equal(matched["label"].to_numpy(), records["actual_label"].to_numpy())
    ):
        return None
    return {
        int(row_id): describe_email(text, language, actual, subjects.get(row_id))
        for row_id, text, actual in matched.itertuples()
    }


def read_disagreement_study(language: str, run_path: Path, dataset_path: Path) -> DisagreementStudy:
    """Read the archived experiment and join only its exact local data export."""
    experiment = json.loads((run_path / "experiment.json").read_text(encoding="utf-8"))
    dataset = experiment["dataset"]
    split = experiment["split"]
    if (
        dataset["language"] != LANGUAGES[language]
        or split["strategy"] != "StratifiedGroupKFold"
        or split["folds"] != CV_FOLDS
    ):
        raise ValueError("The saved experiment is not the requested grouped study.")
    predictions = pd.read_csv(run_path / "cv_predictions.csv", dtype=dict.fromkeys(_PREDICTION_COLUMNS, "int64"))
    analysis = analyze_predictions(predictions)
    records = analysis.records
    if (
        analysis.total != dataset["cleaned_rows"]
        or class_counts(records["actual_label"]) != dataset["cleaned_class_counts"]
        or set(records["fold"]) != set(range(1, CV_FOLDS + 1))
        or not records.groupby("group_id")["fold"].nunique().eq(1).all()
    ):
        raise ValueError("The saved predictions do not cover the grouped study partitions.")
    digest = dataset["sha256"]
    subjects = read_spanish_subjects(digest) if language == "es" else {}
    previews = _verified_previews(records, dataset_path, digest, language, subjects)
    return DisagreementStudy(run_path.name, analysis, previews, subjects)


def filter_records(records: pd.DataFrame, unanimous: bool, filters: RecordFilters) -> pd.DataFrame:
    """Apply the same explorer filters before drawing examples from either category."""
    selected = records["unanimous"].eq(unanimous)
    if filters.actual is not None:
        selected &= records["actual_label"].eq(filters.actual)
    if filters.correct_count is not None:
        selected &= records["correct_count"].eq(filters.correct_count)
    if filters.classifier is not None:
        correct = records[filters.classifier].eq(records["actual_label"])
        selected &= correct.eq(filters.classifier_correct)
    if query := filters.record_id.strip():
        selected &= records["row_number"].astype(str).eq(query)
    return records.loc[selected]


def sample_records(
    eligible: pd.DataFrame, seed: int = SAMPLE_SEED, *, previews: dict[int, EmailPreview] | None = None,
) -> pd.DataFrame:
    """Draw up to ten examples, prioritizing correctness patterns and both labels."""
    shuffled = eligible.sort_values("row_number").sample(frac=1, random_state=seed)
    if previews:
        has_text = shuffled["row_number"].map(
            lambda row_id: row_id in previews and previews[row_id].had_neutral_preview,
        )
        shuffled = pd.concat([shuffled.loc[has_text], shuffled.loc[~has_text]])
    strata = shuffled.drop_duplicates(["actual_label", "correctness_pattern"])
    patterns = strata.drop_duplicates("correctness_pattern")
    other_labels = strata.loc[~strata["actual_label"].isin(patterns["actual_label"])].drop_duplicates("actual_label")
    return (
        pd.concat([patterns, other_labels, strata, shuffled])
        .drop_duplicates("row_number")
        .head(SAMPLE_SIZE)
    )
