"""Read the saved studies and display the evaluation and dataset views."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st

from src import artifacts
from src.config import (
    BASELINE_RUN_ID,
    DATA_LABELS,
    GROUPED_MODELS_DIR,
    GROUPED_RESULTS_DIR,
    LANGUAGES,
    MODEL_NAMES,
    MODELS_DIR,
    RESULTS_DIR,
    SCORE_NAMES,
)
from src.dashboard_charts import (
    METRIC_HELP,
    comparison_chart,
    confusion_matrix_chart,
    cross_validation_chart,
    distribution_donut,
    show_chart,
)
from src.presentation import panel_heading


@dataclass(frozen=True)
class StudyRun:
    path: Path
    model_file: Path
    experiment: dict
    scores: pd.DataFrame


def read_study_run(path: Path, models_path: Path) -> StudyRun:
    return StudyRun(
        path,
        models_path / "classifiers.joblib",
        json.loads((path / "experiment.json").read_text(encoding="utf-8")),
        pd.read_csv(path / "metrics.csv"),
    )


def read_available_runs() -> tuple[StudyRun, dict[str, StudyRun]]:
    recent = artifacts.read_latest_run()
    original_exists = (RESULTS_DIR / BASELINE_RUN_ID / "experiment.json").is_file()
    baseline_id = BASELINE_RUN_ID if original_exists else recent
    baseline = read_study_run(RESULTS_DIR / baseline_id, MODELS_DIR / baseline_id)

    grouped = {}
    for code in LANGUAGES:
        try:
            result_root = GROUPED_RESULTS_DIR / code
            run_id = artifacts.read_latest_run(result_root)
            grouped[code] = read_study_run(result_root / run_id, GROUPED_MODELS_DIR / code / run_id)
        except (OSError, ValueError):
            continue
    return baseline, grouped


def show_performance(run: StudyRun) -> None:
    scores = run.scores
    split = run.experiment["split"]
    test_size = sum(split["test_class_counts"].values())
    if "reference_fold" in split:
        st.subheader("Grouped reference fold")
        st.caption(
            f"Fold {split['reference_fold']} of {split['folds']} · "
            f"{split['overlapping_groups']} detected groups shared with training"
        )
    else:
        st.subheader("Original held-out test results")
    st.caption(f"All three models scored the same {test_size:,} emails. Phishing is the positive class.")

    score_column, matrix_column = st.columns([1.3, 1], gap="medium")
    with score_column, st.container(key="glass-reference-scores"):
        panel_heading("Model comparison", "analytics")
        show_chart(comparison_chart(scores), "reference-scores", "Accuracy, precision, recall, and F1 by model.")
    with matrix_column, st.container(key="glass-matrix"):
        panel_heading("Confusion matrix", "grid_view")
        choice = st.selectbox(
            "Confusion matrix model", list(MODEL_NAMES), format_func=MODEL_NAMES.__getitem__,
            help="Each cell counts emails for one actual and predicted label pair.",
        )
        selected = scores.set_index("model_id").loc[choice]
        maximum = int(scores[["tn", "fp", "fn", "tp"]].to_numpy().max())
        show_chart(
            confusion_matrix_chart(selected, maximum), "reference-matrix",
            f"Confusion matrix for {MODEL_NAMES[choice]} with actual labels in rows.",
        )

    fields = ["model", *SCORE_NAMES, "train_ms", "predict_ms"]
    formats = {
        field: st.column_config.NumberColumn(title, format="percent", help=METRIC_HELP[field])
        for field, title in SCORE_NAMES.items()
    }
    formats["train_ms"] = st.column_config.NumberColumn("Fit (ms)", format="%.3f")
    formats["predict_ms"] = st.column_config.NumberColumn("Batch predict (ms)", format="%.3f")
    st.dataframe(scores[fields], hide_index=True, width="stretch", column_config={"model": "Model", **formats})
    repeats = run.experiment["timing"]["prediction_batch_repeats"]
    st.caption(f"Batch prediction time is the median of {repeats} timed calls on precomputed TF-IDF features.")


def show_cross_validation(run: StudyRun) -> None:
    summary = pd.read_csv(run.path / "cv_summary.csv")
    folds = pd.read_csv(run.path / "folds.csv")
    st.subheader("Stratified 5-fold cross-validation")
    st.caption("Points show fold means. Whiskers span one sample standard deviation on the 0–100% scale.")
    with st.container(key="glass-cross-validation"):
        metric = st.selectbox("Chart metric", list(SCORE_NAMES), index=3, format_func=SCORE_NAMES.__getitem__)
        show_chart(
            cross_validation_chart(summary, metric), "cv-comparison",
            f"Mean {SCORE_NAMES[metric]} and sample standard deviation for each model.",
        )

    table = pd.DataFrame({"Model": summary["model"]})
    for metric_name, title in SCORE_NAMES.items():
        table[title] = [
            f"{mean:.2%} ± {sd * 100:.2f} pp"
            for mean, sd in zip(summary[f"{metric_name}_mean"], summary[f"{metric_name}_std"], strict=True)
        ]
    descriptions = {title: st.column_config.TextColumn(help=METRIC_HELP[key]) for key, title in SCORE_NAMES.items()}
    st.dataframe(table, hide_index=True, width="stretch", column_config=descriptions)

    with st.expander("Fold sizes and group checks", icon=":material/account_tree:"):
        fields = {
            "fold": "Fold", "train_rows": "Train rows", "test_rows": "Test rows",
            "test_legitimate": "Test legitimate", "test_phishing": "Test phishing",
            "test_groups": "Test groups", "overlapping_groups": "Shared groups",
        }
        st.dataframe(folds[list(fields)].rename(columns=fields), hide_index=True, width="stretch")
        st.caption("Each test fold kept related messages together. Each fold learned its own TF-IDF vocabulary.")

    comparison_path = run.path / "baseline_comparison.csv"
    if comparison_path.is_file():
        comparison = pd.read_csv(comparison_path)
        with st.expander("Original Spanish holdout and grouped evaluation", icon=":material/history:"):
            comparison = comparison.loc[comparison["metric"].eq(metric), [
                "model", "original_holdout", "grouped_holdout", "cv_mean",
            ]].rename(columns={
                "model": "Model", "original_holdout": "Original holdout",
                "grouped_holdout": "Grouped reference fold", "cv_mean": "Grouped 5-fold mean",
            })
            formats = {name: st.column_config.NumberColumn(format="percent") for name in comparison.columns[1:]}
            st.dataframe(comparison, hide_index=True, width="stretch", column_config=formats)
            audit = run.experiment["baseline_audit"]
            st.caption(
                f"The original holdout shared {audit['groups_crossing_original_split']:,} detected groups "
                "with training. The protocols use different test partitions."
            )


def show_dataset(studies: dict[str, StudyRun]) -> None:
    st.subheader("Dataset comparison")
    cards = st.columns(len(studies), gap="medium")
    rows = []
    for (language, study), card in zip(studies.items(), cards, strict=True):
        experiment = study.experiment
        dataset = experiment["dataset"]
        cleaned = dataset["cleaned_class_counts"]
        language_name = LANGUAGES[language]
        with card, st.container(key=f"glass-dataset-{language}"):
            panel_heading(f"{language_name} · {dataset['name']}", "database")
            origin = "Publisher-generated simulation" if dataset.get("data_type") == "synthetic" else "Anonymized historical email"
            st.caption(f"{origin}. {dataset.get('license', '')}.")
            show_chart(distribution_donut(cleaned), f"split-{language}", f"{language_name} class distribution after cleaning.")
            if dataset.get("url"):
                st.markdown(f"[Source record]({dataset['url']})")

        stages = {"Published release": dataset.get("release_class_counts", dataset["input_class_counts"])}
        if dataset.get("data_type") == "synthetic":
            stages["Simulation input"] = dataset["input_class_counts"]
        split = experiment["split"]
        stages.update({
            "After cleaning": cleaned, "Reference training": split["train_class_counts"],
            "Reference test": split["test_class_counts"],
        })
        for stage, counts in stages.items():
            rows.append((language_name, stage, counts["0"], counts["1"], sum(counts.values())))
    st.dataframe(
        pd.DataFrame(rows, columns=["Language", "Stage", *DATA_LABELS, "Total"]), hide_index=True, width="stretch"
    )
    st.caption("Training and test counts refer to the reference split for each language.")
    with st.expander("Cleaning and feature details", icon=":material/filter_alt:"):
        for language, study in studies.items():
            dataset = study.experiment["dataset"]
            st.markdown(
                f"**{LANGUAGES[language]}** removed {dataset['dropped_duplicate_rows']:,} exact duplicates, "
                f"{dataset['dropped_empty_text']:,} empty texts, {dataset['dropped_invalid_label']:,} unsupported labels, "
                f"and {dataset['dropped_conflicting_rows']:,} conflicting rows. The reference training partition "
                f"produced {study.experiment['tfidf']['vocabulary_size']:,} TF-IDF features."
            )
    if "en" not in studies:
        st.caption("The English simulation appears after dataset preparation and grouped English training.")
