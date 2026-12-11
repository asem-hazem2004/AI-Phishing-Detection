"""Evaluate language-specific classifiers with stratified group cross-validation."""

import argparse
import json
import warnings
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from src.artifacts import publish_latest_run
from src.charts import export_charts, export_cv_chart
from src.config import (
    BASELINE_RUN_ID,
    CV_FOLDS,
    DATASET_DOI,
    DATASET_LICENSE,
    DATASET_NAME,
    DATASET_PATH,
    DATASET_URL,
    ENGLISH_DATASET_PATH,
    ENGLISH_METADATA_PATH,
    GROUPED_MODELS_DIR,
    GROUPED_RESULTS_DIR,
    LANGUAGES,
    MODEL_NAMES,
    RANDOM_STATE,
    RESULTS_DIR,
    SCORE_NAMES,
)
from src.data import class_counts, load_dataset
from src.evaluation import binary_metrics
from src.grouping import JACCARD_THRESHOLD, SHINGLE_LENGTH, group_messages
from src.train import PREDICTION_REPEATS, build_models, build_vectorizer, elapsed_ms, fit_and_measure

REFERENCE_FOLD = 1
DATASET_PATHS = {"es": DATASET_PATH, "en": ENGLISH_DATASET_PATH}


def make_folds(labels: pd.Series, groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create five folds and check that each partition has both classes."""
    group_counts = pd.DataFrame({"label": labels.to_numpy(), "group": groups}).groupby("label")["group"].nunique()
    if len(group_counts) != 2 or group_counts.min() < CV_FOLDS:
        raise ValueError("Grouped cross-validation requires at least five groups containing each class.")
    splitter = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(splitter.split(np.zeros(len(labels)), labels, groups))
    for train, test in folds:
        if np.intersect1d(groups[train], groups[test]).size:
            raise RuntimeError("A detected message group crosses a fold boundary.")
        if labels.iloc[train].nunique() != 2 or labels.iloc[test].nunique() != 2:
            raise ValueError("A grouped fold lacks one of the two classes.")
    return folds


def summarize_folds(scores: pd.DataFrame) -> pd.DataFrame:
    """Calculate equally weighted fold means and sample standard deviations."""
    summary = scores.groupby(["model_id", "model"], sort=False)[list(SCORE_NAMES)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    return summary.reset_index()


def _score_fold(train: pd.DataFrame, test: pd.DataFrame, fold: int) -> tuple[dict, list, pd.DataFrame, dict]:
    vectorizer = build_vectorizer()
    started = perf_counter_ns()
    train_features = vectorizer.fit_transform(train["text"])
    tfidf_fit_ms = elapsed_ms(started)
    started = perf_counter_ns()
    test_features = vectorizer.transform(test["text"])
    tfidf_transform_ms = elapsed_ms(started)

    models = build_models()
    metrics = []
    predictions = pd.DataFrame({
        "row_number": test.index + 1,
        "group_id": test["group_id"].to_numpy(),
        "fold": fold,
        "actual_label": test["label"].to_numpy(),
    })
    for model_id, estimator in models.items():
        predicted, fit_ms, predict_ms = fit_and_measure(estimator, train_features, train["label"], test_features)
        metrics.append({
            "fold": fold, "model_id": model_id, "model": MODEL_NAMES[model_id],
            **binary_metrics(test["label"], predicted), "train_ms": fit_ms, "predict_ms": predict_ms,
        })
        predictions[model_id] = predicted

    train_counts = class_counts(train["label"])
    test_counts = class_counts(test["label"])
    fold_info = {
        "fold": fold,
        "train_rows": len(train), "train_legitimate": train_counts["0"], "train_phishing": train_counts["1"],
        "test_rows": len(test), "test_legitimate": test_counts["0"], "test_phishing": test_counts["1"],
        "train_groups": train["group_id"].nunique(), "test_groups": test["group_id"].nunique(),
        "overlapping_groups": len(set(train["group_id"]) & set(test["group_id"])),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "tfidf_fit_ms": tfidf_fit_ms, "tfidf_transform_ms": tfidf_transform_ms,
        "test_rows_with_no_features": int(np.count_nonzero(test_features.getnnz(axis=1) == 0)),
    }
    return {"vectorizer": vectorizer, "models": models}, metrics, predictions, fold_info


def _dataset_info(language: str, path: Path, stats: dict) -> dict:
    source = {"name": "Custom local CSV"}
    if language == "es" and path.resolve() == DATASET_PATH:
        source = {"name": DATASET_NAME, "url": DATASET_URL, "doi": DATASET_DOI, "license": DATASET_LICENSE}
    elif language == "en" and path.resolve() == ENGLISH_DATASET_PATH:
        source = json.loads(ENGLISH_METADATA_PATH.read_text(encoding="utf-8"))
        if source["csv_sha256"] != stats["sha256"]:
            raise ValueError("The English CSV and provenance differ. Rebuild them with src.prepare_english.")
    return {**source, "language": LANGUAGES[language], "filename": path.name, **stats}


def _compare_baseline(baseline_path: Path, dataset: dict, predictions: pd.DataFrame,
                      holdout: pd.DataFrame, summary: pd.DataFrame) -> tuple[pd.DataFrame | None, dict | None]:
    try:
        baseline = json.loads((baseline_path / "experiment.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, None
    if baseline["dataset"]["sha256"] != dataset["sha256"]:
        return None, None

    original_test_rows = pd.read_csv(baseline_path / "test_predictions.csv")["row_number"]
    original_test = predictions["row_number"].isin(original_test_rows)
    if int(original_test.sum()) != len(original_test_rows):
        raise ValueError("The baseline does not match the cleaned Spanish row numbers.")
    shared_groups = set(predictions.loc[original_test, "group_id"]) & set(predictions.loc[~original_test, "group_id"])
    audit = {
        "run_id": baseline_path.name,
        "original_test_rows": len(original_test_rows),
        "groups_crossing_original_split": len(shared_groups),
        "original_test_rows_in_crossing_groups": int((original_test & predictions["group_id"].isin(shared_groups)).sum()),
    }

    original = pd.read_csv(baseline_path / "metrics.csv").set_index("model_id")
    grouped = holdout.set_index("model_id")
    cross_validation = summary.set_index("model_id")
    rows = []
    for model_id in MODEL_NAMES:
        for metric in SCORE_NAMES:
            baseline_value = original.loc[model_id, metric]
            grouped_value = grouped.loc[model_id, metric]
            cv_value = cross_validation.loc[model_id, f"{metric}_mean"]
            rows.append({
                "model_id": model_id, "model": MODEL_NAMES[model_id], "metric": metric,
                "original_holdout": baseline_value, "grouped_holdout": grouped_value, "cv_mean": cv_value,
                "grouped_holdout_minus_original": grouped_value - baseline_value,
                "cv_mean_minus_original": cv_value - baseline_value,
            })
    return pd.DataFrame(rows), audit


def run_grouped_experiment(language: str, dataset_path: Path | None = None, *,
                           models_dir: Path = GROUPED_MODELS_DIR, results_dir: Path = GROUPED_RESULTS_DIR) -> Path:
    """Save audited fold predictions and the predeclared reference fold's models."""
    started_at = datetime.now(UTC)
    dataset_path = dataset_path if dataset_path is not None else DATASET_PATHS[language]
    data, stats = load_dataset(dataset_path)
    dataset = _dataset_info(language, dataset_path, stats)
    families = data.get("source_family", ())
    group_indices, pair_count = group_messages(data["text"], families)
    data["group_id"] = data.index.to_numpy()[group_indices] + 1
    folds = make_folds(data["label"], data["group_id"].to_numpy())

    fold_scores, fold_predictions, fold_coverage = [], [], []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for fold, (train, test) in enumerate(folds, start=1):
            bundle, metrics, predictions, coverage = _score_fold(data.iloc[train], data.iloc[test], fold)
            fold_scores.extend(metrics)
            fold_predictions.append(predictions)
            fold_coverage.append(coverage)
            if fold == REFERENCE_FOLD:
                reference_bundle = bundle
                reference = coverage

    scores = pd.DataFrame(fold_scores)
    summary = summarize_folds(scores)
    holdout = scores.loc[scores["fold"].eq(REFERENCE_FOLD)].drop(columns="fold")
    predictions = pd.concat(fold_predictions, ignore_index=True).sort_values("row_number")
    if predictions["row_number"].tolist() != (data.index + 1).tolist():
        raise RuntimeError("Every cleaned message must receive exactly one out-of-fold prediction.")
    if predictions.groupby("group_id")["fold"].nunique().max() != 1:
        raise RuntimeError("Every detected group must be assigned to one test fold.")

    sizes = data["group_id"].value_counts()
    grouped = sizes[sizes.gt(1)]
    experiment = {
        "started_at_utc": started_at.isoformat(), "dataset": dataset,
        "grouping": {
            "threshold": JACCARD_THRESHOLD, "word_shingle_length": SHINGLE_LENGTH,
            "matching_pairs": pair_count, "groups": len(sizes), "multi_email_groups": len(grouped),
            "source_families": len(set(families) - {""}),
            "emails_in_multi_email_groups": int(grouped.sum()), "largest_group": int(sizes.max()),
            "mixed_label_groups": int(data.groupby("group_id")["label"].nunique().gt(1).sum()),
        },
        "split": {
            "strategy": "StratifiedGroupKFold", "folds": CV_FOLDS, "reference_fold": REFERENCE_FOLD,
            "random_state": RANDOM_STATE, "shuffle": True,
            "train_class_counts": {"0": reference["train_legitimate"], "1": reference["train_phishing"]},
            "test_class_counts": {"0": reference["test_legitimate"], "1": reference["test_phishing"]},
            "overlapping_groups": reference["overlapping_groups"],
        },
        "tfidf": {"vocabulary_size": reference["vocabulary_size"], **reference_bundle["vectorizer"].get_params()},
        "timing": {"prediction_batch_repeats": PREDICTION_REPEATS, "numerical_thread_limit": 1},
        "models": {name: model.get_params(deep=False) for name, model in reference_bundle["models"].items()},
    }
    # Store the vectorizer's numeric type as text for JSON serialization.
    experiment["tfidf"]["dtype"] = np.dtype(experiment["tfidf"]["dtype"]).name
    comparison = None
    if language == "es":
        comparison, audit = _compare_baseline(RESULTS_DIR / BASELINE_RUN_ID, dataset, predictions, holdout, summary)
        if audit is not None:
            experiment["baseline_audit"] = audit

    run_id = started_at.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    result_path = results_dir / language / run_id
    model_path = models_dir / language / run_id
    result_path.mkdir(parents=True)
    model_path.mkdir(parents=True)
    joblib.dump(reference_bundle, model_path / "classifiers.joblib", compress=3)
    holdout.to_csv(result_path / "metrics.csv", index=False)
    scores.to_csv(result_path / "cv_metrics.csv", index=False)
    summary.to_csv(result_path / "cv_summary.csv", index=False)
    predictions.to_csv(result_path / "cv_predictions.csv", index=False)
    pd.DataFrame(fold_coverage).to_csv(result_path / "folds.csv", index=False)
    if comparison is not None:
        comparison.to_csv(result_path / "baseline_comparison.csv", index=False)
    (result_path / "experiment.json").write_text(json.dumps(experiment, indent=2) + "\n", encoding="utf-8")
    export_charts(holdout, stats, result_path)
    export_cv_chart(summary, result_path)
    publish_latest_run(results_dir / language, run_id)
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=[*LANGUAGES, "all"], default="all")
    args = parser.parse_args()
    languages = LANGUAGES if args.language == "all" else (args.language,)
    for language in languages:
        try:
            path = run_grouped_experiment(language)
        except (OSError, ValueError, ConvergenceWarning) as error:
            parser.exit(1, f"{LANGUAGES[language]} evaluation failed. {error}\n")
        print(f"{LANGUAGES[language]} grouped cross-validation")
        print(pd.read_csv(path / "cv_summary.csv").drop(columns="model_id").to_string(index=False, float_format="{:.4f}".format))
        print(f"Saved results to {path}")


if __name__ == "__main__":
    main()
