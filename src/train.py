"""Train, evaluate, and save the three models on one stratified holdout."""

import argparse
import json
import platform
import warnings
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import linear_kernel
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from src.artifacts import publish_latest_run
from src.charts import export_charts
from src.config import (
    DATASET_DOI,
    DATASET_LICENSE,
    DATASET_NAME,
    DATASET_PATH,
    DATASET_URL,
    MODEL_NAMES,
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TEST_FRACTION,
)
from src.data import class_counts, load_dataset
from src.evaluation import binary_metrics, similarity_metrics

PREDICTION_REPEATS = 25
SIMILARITY_THRESHOLD = 0.90


def build_models() -> dict:
    """Construct the three classifiers with settings fixed before evaluation."""
    return {
        "naive_bayes": MultinomialNB(alpha=1.0),
        "logistic_regression": LogisticRegression(C=1.0, solver="lbfgs", max_iter=1_000),
        "linear_svc": LinearSVC(C=1.0, dual="auto", max_iter=5_000, random_state=RANDOM_STATE),
    }


def build_vectorizer() -> TfidfVectorizer:
    """Return an unfitted vectorizer with the baseline feature settings."""
    return TfidfVectorizer(
        lowercase=False, ngram_range=(1, 2), min_df=2, max_features=40_000, sublinear_tf=True
    )


def elapsed_ms(start: int) -> float:
    return (perf_counter_ns() - start) / 1_000_000


def fit_and_measure(estimator, train_features, train_labels, test_features) -> tuple:
    """Time one fit and take the median of warm predictions of the full test batch."""
    started = perf_counter_ns()
    estimator.fit(train_features, train_labels)
    train_ms = elapsed_ms(started)

    predicted = estimator.predict(test_features)
    durations = []
    for _ in range(PREDICTION_REPEATS):
        started = perf_counter_ns()
        estimator.predict(test_features)
        durations.append(elapsed_ms(started))
    return predicted, train_ms, median(durations)


def run_experiment(
    dataset_path: Path = DATASET_PATH,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Publish a new run after its models, metrics, predictions, and plots are complete."""
    started_at = datetime.now(UTC)
    data, stats = load_dataset(dataset_path)
    if data["label"].nunique() != 2:
        raise ValueError("Both legitimate and phishing rows are required after cleaning.")
    train, test = train_test_split(
        data, test_size=TEST_FRACTION, stratify=data["label"], random_state=RANDOM_STATE
    )
    if train["label"].nunique() != 2 or test["label"].nunique() != 2:
        raise ValueError("Add enough examples of both classes for the 80/20 stratified split.")

    vectorizer = build_vectorizer()
    models = build_models()
    predictions = pd.DataFrame({"row_number": test.index + 1, "actual_label": test["label"].to_numpy()})
    measurements = []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        started = perf_counter_ns()
        train_features = vectorizer.fit_transform(train["text"])
        tfidf_fit_ms = elapsed_ms(started)
        started = perf_counter_ns()
        test_features = vectorizer.transform(test["text"])
        tfidf_transform_ms = elapsed_ms(started)

        for model_id, estimator in models.items():
            predicted, train_ms, predict_ms = fit_and_measure(
                estimator, train_features, train["label"], test_features
            )
            measurements.append({
                "model_id": model_id,
                "model": MODEL_NAMES[model_id],
                **binary_metrics(test["label"], predicted),
                "train_ms": train_ms,
                "predict_ms": predict_ms,
            })
            predictions[model_id] = predicted

        # Audit overlap after prediction. L2-normalized dot products give cosine similarity.
        nearest_train = linear_kernel(test_features, train_features).max(axis=1)

    predictions["max_train_cosine"] = nearest_train
    metrics = pd.DataFrame(measurements)
    source = {"name": "Custom local CSV"}
    if dataset_path.resolve() == DATASET_PATH:
        source = {
            "name": DATASET_NAME,
            "url": DATASET_URL,
            "doi": DATASET_DOI,
            "license": DATASET_LICENSE,
            "language": "Spanish",
        }
    experiment = {
        "started_at_utc": started_at.isoformat(),
        "dataset": {**source, "filename": dataset_path.name, **stats},
        "split": {
            "test_fraction": TEST_FRACTION,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "train_class_counts": class_counts(train["label"]),
            "test_class_counts": class_counts(test["label"]),
        },
        "tfidf": {
            "ngram_range": vectorizer.ngram_range,
            "min_df": vectorizer.min_df,
            "max_features": vectorizer.max_features,
            "sublinear_tf": vectorizer.sublinear_tf,
            "vocabulary_size": len(vectorizer.vocabulary_),
            "train_fit_transform_ms": tfidf_fit_ms,
            "test_transform_ms": tfidf_transform_ms,
        },
        "overlap_audit": {
            "cosine_threshold": SIMILARITY_THRESHOLD,
            "test_rows_at_or_above_threshold": int(np.count_nonzero(nearest_train >= SIMILARITY_THRESHOLD)),
            "test_rows_with_no_features": int(np.count_nonzero(test_features.getnnz(axis=1) == 0)),
        },
        "timing": {"prediction_batch_repeats": PREDICTION_REPEATS, "numerical_thread_limit": 1},
        "models": {name: model.get_params(deep=False) for name, model in models.items()},
        "environment": {
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
            "packages": {
                library: version(library)
                for library in ("pandas", "numpy", "scikit-learn", "joblib", "matplotlib", "seaborn")
            },
        },
    }

    run_id = started_at.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    result_path = results_dir / run_id
    model_path = models_dir / run_id
    result_path.mkdir(parents=True)
    model_path.mkdir(parents=True)
    joblib.dump({"vectorizer": vectorizer, "models": models}, model_path / "classifiers.joblib", compress=3)
    metrics.to_csv(result_path / "metrics.csv", index=False)
    predictions.sort_values("row_number").to_csv(result_path / "test_predictions.csv", index=False)
    similarity_metrics(predictions, SIMILARITY_THRESHOLD).to_csv(result_path / "similarity_audit.csv", index=False)
    (result_path / "experiment.json").write_text(json.dumps(experiment, indent=2) + "\n", encoding="utf-8")
    export_charts(metrics, stats, result_path)
    publish_latest_run(results_dir, run_id)
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH, help="Local CSV with text and label columns")
    args = parser.parse_args()
    try:
        results = run_experiment(args.dataset)
    except (ValueError, OSError, ConvergenceWarning) as error:
        parser.exit(1, f"Training failed. {error}\n")
    metrics = pd.read_csv(results / "metrics.csv")
    fields = ["model", "accuracy", "precision", "recall", "f1", "train_ms", "predict_ms"]
    print(metrics[fields].to_string(index=False, float_format="{:.4f}".format))
    print(f"Saved experimental results to {results}")


if __name__ == "__main__":
    main()
