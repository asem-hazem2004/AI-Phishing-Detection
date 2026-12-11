"""Streamlit page for bilingual out-of-fold agreement and error analysis."""

from pathlib import Path

import streamlit as st

from src.artifacts import read_latest_run
from src.config import DATASET_PATH, ENGLISH_DATASET_PATH, GROUPED_RESULTS_DIR, LANGUAGES, MODEL_NAMES, SCORE_NAMES
from src.dashboard_charts import METRIC_HELP, comparison_chart, show_chart
from src.disagreement import MAJORITY_VOTE, DisagreementAnalysis, DisagreementStudy, read_disagreement_study
from src.disagreement_charts import (
    CLASSIFIER_COLORS,
    CLASSIFIER_NAMES,
    agreement_by_label_chart,
    agreement_donut,
    correctness_chart,
    error_chart,
    language_agreement_chart,
    language_f1_chart,
    pairwise_heatmap,
)
from src.disagreement_explorer import retain_explorer_controls, show_explorer
from src.email_previews import SPANISH_SUBJECTS
from src.presentation import Statistic, panel_heading, show_hero, show_statistics

_DATASETS = {"es": DATASET_PATH, "en": ENGLISH_DATASET_PATH}


@st.cache_data(show_spinner=False, max_entries=4)
def _cached_study(
    language: str, run: Path, dataset: Path, file_versions: tuple[int, int, int | None, int | None],
) -> DisagreementStudy:
    """Cache the derived analysis until any of the local input files change."""
    return read_disagreement_study(language, run, dataset)


def _read_studies() -> dict[str, DisagreementStudy]:
    studies = {}
    for language, dataset in _DATASETS.items():
        root = GROUPED_RESULTS_DIR / language
        try:
            run = root / read_latest_run(root)
            versions = (
                (run / "experiment.json").stat().st_mtime_ns,
                (run / "cv_predictions.csv").stat().st_mtime_ns,
                dataset.stat().st_mtime_ns if dataset.is_file() else None,
                SPANISH_SUBJECTS.stat().st_mtime_ns if language == "es" and SPANISH_SUBJECTS.is_file() else None,
            )
            studies[language] = _cached_study(language, run, dataset, versions)
        except (OSError, ValueError, KeyError, TypeError):
            st.warning(f"The {LANGUAGES[language]} grouped prediction archive is missing or could not be verified.")
    return studies


def _show_summary(analysis: DisagreementAnalysis) -> None:
    agreement_rate = analysis.unanimous / analysis.total
    split_rate = analysis.disagreements / analysis.total
    vote_f1 = float(analysis.scores.at[MAJORITY_VOTE, "f1"])
    show_statistics([
        Statistic("Evaluated emails", analysis.total, "One held-out prediction per email", "fact_check"),
        Statistic(
            "Unanimous predictions", analysis.unanimous, f"{agreement_rate:.2%} of evaluated emails",
            "done_all", "teal", "All three classifiers predicted the same label.", agreement_rate,
        ),
        Statistic(
            "Disagreements", analysis.disagreements, f"{split_rate:.2%} of evaluated emails",
            "fork_right", "violet", "One classifier predicted a different label.", split_rate,
        ),
        Statistic("Majority vote F1", f"{vote_f1:.2%}", "Pooled out-of-fold predictions",
                  "how_to_vote", "cyan", METRIC_HELP["f1"], vote_f1),
    ], "Agreement and majority vote measurements")


def _show_performance_table(analysis: DisagreementAnalysis) -> None:
    scores = analysis.scores.rename(index=CLASSIFIER_NAMES).rename_axis("Classifier").reset_index()
    columns = {
        metric: st.column_config.NumberColumn(title, format="percent", help=METRIC_HELP[metric])
        for metric, title in SCORE_NAMES.items()
    }
    columns["fp"] = st.column_config.NumberColumn("False positives", format="%d", help="Legitimate emails flagged as phishing.")
    columns["fn"] = st.column_config.NumberColumn("False negatives", format="%d", help="Phishing emails missed.")
    st.dataframe(
        scores[["Classifier", *SCORE_NAMES, "fp", "fn"]],
        hide_index=True, width="stretch", column_config=columns,
    )


def _show_measurements(analysis: DisagreementAnalysis) -> None:
    st.subheader("Agreement and performance")
    st.caption("Scores pool held-out predictions from the five folds. Phishing is the positive class.")
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="glass-agreement-donut"):
        panel_heading("Unanimous or split", "donut_large")
        show_chart(agreement_donut(analysis), "agreement-donut", "Counts of unanimous and split predictions.")
    with right, st.container(key="glass-agreement-pairwise"):
        panel_heading("Pairwise agreement", "grid_view")
        show_chart(pairwise_heatmap(analysis), "agreement-pairwise", "Percentage of matching predictions for each classifier pair.")

    left, right = st.columns(2, gap="medium")
    with left, st.container(key="glass-agreement-correctness"):
        panel_heading("Correct classifiers per email", "checklist")
        show_chart(correctness_chart(analysis), "agreement-correctness", "Emails with zero, one, two, or three correct predictions.")
    with right, st.container(key="glass-agreement-actual"):
        panel_heading("Agreement by actual label", "splitscreen")
        show_chart(agreement_by_label_chart(analysis), "agreement-actual", "Agreement and disagreement within each actual class.")

    with st.container(key="glass-agreement-scores"):
        panel_heading("Classifiers and majority vote", "bar_chart")
        chart = comparison_chart(analysis.scores.reset_index(), models=CLASSIFIER_NAMES, colors=CLASSIFIER_COLORS)
        show_chart(chart, "agreement-scores", "Pooled accuracy, precision, recall, and F1 for the three models and majority vote.")
    with st.container(key="glass-agreement-errors"):
        panel_heading("False positives and false negatives", "rule")
        show_chart(error_chart(analysis), "agreement-errors", "False positive and false negative counts by classifier and majority vote.")
        _show_performance_table(analysis)


def _show_language_comparison(studies: dict[str, DisagreementStudy]) -> None:
    st.subheader("English and Spanish comparison")
    if len(studies) < len(LANGUAGES):
        st.info("The comparison needs both grouped prediction archives.")
        return
    st.caption(
        "Spanish contains historical emails. English contains publisher-generated simulations with template families. "
        "Corpus origin, collection and template structure differ as well as language."
    )
    analyses = {language: study.analysis for language, study in studies.items()}
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="glass-language-agreement"):
        panel_heading("Agreement within each corpus", "compare_arrows")
        show_chart(language_agreement_chart(analyses), "language-agreement", "Unanimous and split percentages in each corpus.")
    with right, st.container(key="glass-language-f1"):
        panel_heading("F1 by classifier and corpus", "bar_chart")
        show_chart(language_f1_chart(analyses), "language-f1", "Pooled phishing F1 in each corpus for each classifier and majority vote.")


def _show_critical_analysis(language: str, analysis: DisagreementAnalysis) -> None:
    st.subheader("Critical analysis")
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="glass-agreement-method"):
        panel_heading("Why the models disagree", "psychology")
        st.write(
            "The three classifiers saw the same fold-specific TF-IDF features. Multinomial Naive Bayes estimates "
            "class-conditional term weights under a conditional independence assumption. Logistic Regression "
            "fits a linear score using logistic loss. Linear SVM learns a linear boundary by optimizing a "
            "margin-based loss. These objectives can put the same email on different sides of the boundary."
        )
        panel_heading("Limits of this comparison", "science")
        st.write(
            "The Spanish archive covers a limited set of historical inboxes. The English corpus is simulated and "
            "its folds hold out template families. The corpora also differ in collection, era, wording and class mix. "
            "Their score differences cannot isolate a language effect. This analysis describes prediction patterns. "
            "It provides no attribution to individual words or estimates for current inboxes."
        )
    with right, st.container(key="glass-agreement-interpretation"):
        panel_heading("When consensus is wrong", "warning")
        wrong = analysis.records.loc[analysis.records["correct_count"].eq(0), "actual_label"]
        missed = int(wrong.sum())
        st.write(
            f"In the {LANGUAGES[language]} study, {len(wrong):,} unanimous predictions were incorrect "
            f"({len(wrong) / analysis.unanimous:.2%} of unanimous cases). All three models missed {missed:,} "
            f"phishing emails and flagged {len(wrong) - missed:,} legitimate emails. Missed phishing can reach "
            "an inbox. False alarms can delay legitimate mail and add review work."
            if analysis.unanimous else f"The {LANGUAGES[language]} archive has no unanimous predictions."
        )
        panel_heading("What the majority vote changed", "how_to_vote")
        singles = analysis.scores.loc[list(MODEL_NAMES)]
        best_model = singles["f1"].idxmax()
        best = singles.loc[best_model]
        vote = analysis.scores.loc[MAJORITY_VOTE]
        difference = (vote["f1"] - best["f1"]) * 100
        st.write(
            f"The vote achieved {vote['accuracy']:.2%} accuracy and {vote['f1']:.2%} F1. "
            f"Its F1 difference from {MODEL_NAMES[best_model]}, the best individual model by F1, "
            f"was {difference:+.2f} percentage points. It produced {int(vote['fp']):,} false positives "
            f"and {int(vote['fn']):,} false negatives. A vote inherits every unanimous error."
        )
    st.caption("These are descriptive results on the saved folds. A separate test set would be needed to validate ensemble selection.")


def show_disagreement() -> None:
    with st.container(key="disagreement-page", gap="medium"):
        show_hero(
            "Model Disagreement Analysis",
            "See where the three classifiers agree, examine their errors, and explore the emails behind the results.",
            icon="compare_arrows", context="Out-of-fold evaluation",
        )
        studies = _read_studies()
        if not studies:
            st.info("This dashboard needs saved grouped cross-validation predictions.")
            return

        with st.container(
            key="glass-agreement-scope", horizontal=True, vertical_alignment="bottom", wrap=True, gap="medium",
        ):
            language = st.segmented_control(
                "Dataset language", list(studies), format_func=LANGUAGES.__getitem__,
                default=next(iter(studies)), required=True, key="disagreement_language",
            )
            st.caption("Grouped five-fold cross-validation · one out-of-fold row per email")
        study = studies[language]
        analysis = study.analysis
        _show_summary(analysis)

        measures, comparison, explorer, critical = st.tabs(
            ["Agreement & performance", "Compare languages", "Email explorer", "Critical analysis"],
            key="analysis-tabs", on_change="rerun",
        )
        if not explorer.open:
            retain_explorer_controls()
        if measures.open:
            with measures:
                _show_measurements(analysis)
        if comparison.open:
            with comparison:
                _show_language_comparison(studies)
        if explorer.open:
            with explorer:
                show_explorer(study, language)
        if critical.open:
            with critical:
                _show_critical_analysis(language, analysis)


if __name__ == "__main__":
    show_disagreement()
