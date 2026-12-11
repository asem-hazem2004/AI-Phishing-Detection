"""Overview of the currently published language-specific experiments."""

import json

import pandas as pd
import streamlit as st

from src.config import LANGUAGES, SCORE_NAMES
from src.dashboard_charts import METRIC_HELP, comparison_chart, show_chart
from src.presentation import Statistic, panel_heading, show_hero, show_statistics
from src.study_dashboard import StudyRun, read_available_runs
from src.verify_tests import TEST_REPORT_PATH


def coverage_statistics(studies: dict[str, StudyRun]) -> list[Statistic]:
    splits = [run.experiment["split"] for run in studies.values()]
    usable = sum(run.experiment["dataset"]["cleaned_rows"] for run in studies.values())
    training = sum(sum(split["train_class_counts"].values()) for split in splits)
    testing = sum(sum(split["test_class_counts"].values()) for split in splits)
    models = sum(len(run.experiment["models"]) for run in studies.values())
    detail = "Saved reference splits"
    return [
        Statistic("Dataset emails", usable, f"{len(studies)} corpora after cleaning", "database"),
        Statistic("Training emails", training, detail, "schema", accent="teal"),
        Statistic("Testing emails", testing, detail, "fact_check", accent="violet"),
        Statistic("Trained models", models, "Classifiers in recorded experiments", "hub"),
    ]


def _test_statistic() -> Statistic:
    try:
        report = json.loads(TEST_REPORT_PATH.read_text(encoding="utf-8"))
        return Statistic(
            "Automated tests",
            int(report["passed"]),
            f"Passed out of {report['tests_run']} cases",
            "checklist",
            accent="teal",
            help=(
                f"Recorded local unittest run. {report['failures']} failures, "
                f"{report['errors']} errors, {report['skipped']} skipped."
            ),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return Statistic("Automated tests", "Pending", "Run the local test report command", "checklist", accent="teal")


def _best_score(scores: pd.DataFrame, metric: str, *, grouped: bool, color: str, icon: str) -> Statistic:
    best = scores.loc[scores[metric].idxmax()]
    score = float(best[metric])
    name = "accuracy" if metric == "accuracy" else SCORE_NAMES[metric]
    label = f"Best {'mean ' if grouped else ''}{name}"
    return Statistic(label, f"{score:.2%}", best["model"], icon, color, METRIC_HELP[metric], score)


def _show_methodology() -> None:
    with st.container(key="glass-method-overview"):
        panel_heading("Research methodology", "science")
        st.markdown(
            "1. **Prepare the text.** Sanitize the two corpora and remove exact duplicates.\n"
            "2. **Group related emails.** Keep similar texts and published English templates together.\n"
            "3. **Evaluate five folds.** Fit TF-IDF inside each training fold and compare the three models "
            "on shared test partitions."
        )
        st.caption("The archived Spanish holdout is available under Model performance.")


def show_overview() -> None:
    show_hero(
        "Research overview",
        "Explore dataset coverage and measured performance for the English and Spanish classifiers.",
        icon="analytics", context="Experiment dashboard",
    )
    try:
        baseline, grouped = read_available_runs()
    except (OSError, ValueError):
        st.info("Run the training commands in the README to publish the research results.")
        return

    studies = {"es": baseline, **grouped}
    show_statistics(coverage_statistics(studies), "Dataset and model coverage")

    language = st.radio(
        "Study language", list(studies), horizontal=True, format_func=LANGUAGES.__getitem__, key="overview_language"
    )
    run = studies[language]
    is_grouped = language in grouped
    if is_grouped:
        renamed = {f"{metric}_mean": metric for metric in SCORE_NAMES}
        scores = pd.read_csv(run.path / "cv_summary.csv").rename(columns=renamed)
        scope = "Stratified group cross-validation · mean across five folds"
    else:
        scores = run.scores
        scope = "Original Spanish held-out test"
    st.caption(scope)
    show_statistics([
        _best_score(scores, "accuracy", grouped=is_grouped, color="cyan", icon="target"),
        _best_score(scores, "f1", grouped=is_grouped, color="violet", icon="insights"),
        _test_statistic(),
    ], "Best measured scores and latest test results")

    comparison, methodology = st.columns([1.75, 1], gap="medium")
    with comparison, st.container(key="glass-overview-chart"):
        panel_heading("Model comparison", "bar_chart")
        show_chart(
            comparison_chart(scores), "overview-scores",
            f"{LANGUAGES[language]} measured accuracy, precision, recall, and F1 by classifier.",
        )
    with methodology:
        _show_methodology()

    if run.experiment["dataset"].get("data_type") == "synthetic":
        st.caption("The English experiment measures performance on held-out simulation templates.")


if __name__ == "__main__":
    show_overview()
