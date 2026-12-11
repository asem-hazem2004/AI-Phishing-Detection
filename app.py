"""Local Streamlit workbench for phishing email classification."""

from pathlib import Path
from pickle import UnpicklingError

import streamlit as st

from src.config import CLASS_NAMES, LANGUAGES, MAX_EMAIL_CHARS, MODEL_NAMES, PHISHING
from src.predict import InvalidEmail, load_bundle, predict_models
from src.presentation import LOADING_ANALYSIS, apply_styles, panel_heading, show_hero
from src.study_dashboard import StudyRun, read_available_runs, show_cross_validation, show_dataset, show_performance

PROJECT_TITLE = "AI-Based Phishing Email Detection System"
TRAIN_COMMAND = r".\.venv\Scripts\python.exe -m src.train"


@st.cache_resource(show_spinner=False, max_entries=3)
def get_bundle(path: Path) -> dict:
    """Cache only artifacts written by the local training commands."""
    return load_bundle(path)


def show_verdict(classifier: str, label: int) -> None:
    risk = label == PHISHING
    appearance = "risk" if risk else "safe"
    with st.container(key=f"verdict-{appearance}-{classifier}"):
        st.markdown(f"**{MODEL_NAMES[classifier]}**")
        if risk:
            st.warning(CLASS_NAMES[label], icon=":material/warning:")
        else:
            st.success(CLASS_NAMES[label], icon=":material/check_circle:")


def show_analyzer(run: StudyRun, language: str) -> None:
    model_available = run.model_file.is_file()
    composer, review = st.columns([1.75, 1], gap="medium")
    with composer, st.container(key="glass-composer"):
        panel_heading("Message input", "mail")
        with st.form("email-analyzer", border=False):
            email = st.text_area(
                "Email text",
                placeholder=f"Paste the subject and body of an email in {LANGUAGES[language]}.",
                height=185,
                max_chars=MAX_EMAIL_CHARS,
                key="email_text",
                help="Paste redacted text. The app processes the message locally in memory.",
            )
            model_id = st.selectbox(
                "Model for single analysis", options=list(MODEL_NAMES), index=1,
                format_func=MODEL_NAMES.__getitem__, key="email_model",
            )
            all_models = st.checkbox("Analyze with all three models", key="all_models")
            with st.container(key="submit-control"):
                submitted = st.form_submit_button(
                    "Analyze Email", type="primary", icon=":material/travel_explore:", width="stretch",
                    disabled=not model_available,
                )
        st.caption(":material/lock: Use redacted text. Analysis runs locally.")
        if run.experiment["dataset"].get("data_type") == "synthetic":
            st.caption("English classifiers were trained on published simulations.")

    predictions = {}
    with review, st.container(key="glass-analysis-review"):
        st.subheader("Review the predictions" if submitted and all_models else "Prediction")
        if submitted:
            progress = st.empty()
            progress.html(LOADING_ANALYSIS)
            try:
                bundle = get_bundle(run.model_file)
                predictions = predict_models(bundle, MODEL_NAMES if all_models else (model_id,), email)
            except InvalidEmail as error:
                st.info(str(error))
            except (OSError, EOFError, UnpicklingError, ImportError):
                st.error("The local classifiers could not be loaded. See the README for the training commands.")
            finally:
                progress.empty()
            if predictions and not all_models:
                show_verdict(model_id, predictions[model_id])
            elif predictions:
                st.markdown(f"[View the three verdicts](#{LANGUAGES[language].lower()}-model-predictions)")
        elif model_available:
            st.write("Submit a message to see its text classification.")
        else:
            st.info("Prepare the corpus and train local classifiers to enable email analysis. See the README.")
        st.divider()
        panel_heading("Verify before acting", "verified_user")
        st.caption("Either label can be wrong, even when the classifiers agree. Confirm unexpected requests through a trusted channel.")

    if all_models and predictions:
        st.subheader(f"{LANGUAGES[language]} model predictions")
        for column, (classifier, label) in zip(st.columns(3), predictions.items(), strict=True):
            with column:
                show_verdict(classifier, label)


def show_safety(experiment: dict) -> None:
    actions, limits = st.columns(2, gap="medium")
    with actions, st.container(key="glass-safety-actions"):
        panel_heading("Verification steps", "shield")
        st.subheader("When an email seems suspicious")
        st.markdown(
            "1. Pause if a message creates urgency or asks for passwords, payments, or verification codes.\n"
            "2. Verify the request with a known phone number, a saved contact, or an official app. "
            "Leave links and attachments in the email untouched while you check.\n"
            "3. Use your email provider’s reporting button or contact your school or workplace IT team.\n\n"
            "[FTC guide to recognizing and reporting phishing](https://consumer.ftc.gov/articles/how-recognize-avoid-phishing-scams)"
        )
    with limits, st.container(key="glass-safety-limits"):
        panel_heading("Interpreting the result", "info")
        st.subheader("Model limitations")
        st.markdown(
            "- The prediction uses subject and body wording. Sender identity, attachments, link destinations, "
            "and mailbox context are outside the analysis.\n"
            "- The Spanish study uses historical email. The English study uses synthetic examples. "
            "Performance on real English inboxes and new campaigns remains unmeasured.\n"
            "- A Legitimate prediction can miss phishing. A Potential Phishing prediction can flag ordinary mail.\n"
            "- This is a classroom research tool. Use your organization’s reporting process for sensitive messages."
        )
    audit = experiment["overlap_audit"]
    count = audit["test_rows_at_or_above_threshold"]
    threshold = audit["cosine_threshold"]
    st.caption(
        f"In the original Spanish holdout, {count} test emails had a training neighbor at TF-IDF cosine similarity "
        f"of at least {threshold:.2f}. The grouped evaluation keeps detected families together."
    )


def show_dashboard() -> None:
    show_hero(
        PROJECT_TITLE,
        "Analyze redacted email in Spanish or English and compare three locally trained classifiers.",
        icon="shield_lock", context="Bilingual email analysis",
    )
    try:
        baseline, grouped = read_available_runs()
    except (OSError, ValueError):
        st.info("Run the training command to populate the analyzer and performance dashboard.")
        st.code(TRAIN_COMMAND, language="powershell")
        return

    studies = {"es": baseline, **grouped}
    language = st.radio(
        "Language", list(studies), format_func=LANGUAGES.__getitem__, horizontal=True, key="study_language",
    )
    selected = studies[language]
    with st.container(key="workbench"):
        analyzer, performance, dataset, safety = st.tabs(
            ["Analyze email", "Model performance", "Dataset", "Safety & limitations"]
        )
        with analyzer:
            show_analyzer(selected, language)
        with performance:
            options = ["Grouped reference fold", "Cross-validation"] if language in grouped else []
            if language == "es":
                options.append("Original Spanish baseline")
            default_evaluation = options.index("Cross-validation") if language == "en" else 0
            evaluation = st.radio(
                "Evaluation view", options, index=default_evaluation, horizontal=True, key=f"evaluation_{language}",
            )
            if evaluation == "Cross-validation":
                show_cross_validation(selected)
            else:
                show_performance(baseline if evaluation == "Original Spanish baseline" else selected)
        with dataset:
            show_dataset(studies)
        with safety:
            show_safety(baseline.experiment)


def main() -> None:
    st.set_page_config(page_title=PROJECT_TITLE, page_icon=":material/shield:", layout="wide")
    analyzer = st.Page(show_dashboard, title="Email analysis", icon=":material/mail:", default=True)
    overview = st.Page("src/overview_page.py", title="Research overview", icon=":material/analytics:", url_path="overview")
    disagreement = st.Page(
        "src/disagreement_page.py", title="Model Disagreement Analysis", icon=":material/compare_arrows:",
        url_path="disagreement",
    )
    about = st.Page("src/about_page.py", title="About the Project", icon=":material/school:", url_path="about")
    pages = [overview, analyzer, disagreement, about]
    current = st.navigation(pages, position="hidden")
    apply_styles()
    with st.sidebar:
        with st.container(key="sidebar-brand"):
            st.markdown(":material/policy: **Phishing Research**")
        with st.container(key="primary-nav", gap="small"):
            for index, page in enumerate(pages):
                state = "active" if current.url_path == page.url_path else "link"
                with st.container(key=f"nav-{state}-{index}"):
                    st.page_link(page, width="stretch")
        st.caption(":material/contrast: Change the theme in the app menu.")
    with st.container(key="page-shell"):
        current.run()


if __name__ == "__main__":
    main()
