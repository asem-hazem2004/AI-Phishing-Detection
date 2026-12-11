"""Browse small groups of redacted records from the saved predictions."""

from html import escape

import pandas as pd
import streamlit as st

from src.config import CV_FOLDS, DATA_LABELS, LANGUAGES, MODEL_NAMES
from src.dashboard_charts import SHORT_NAMES
from src.disagreement import (
    MAJORITY_VOTE,
    SAMPLE_SEED,
    SAMPLE_SIZE,
    DisagreementStudy,
    RecordFilters,
    filter_records,
    sample_records,
)
from src.email_previews import EmailPreview

_PAGE_SIZE = 5
_FILTER_DEFAULTS = {
    "case-actual": None, "case-correctness": None, "case-classifier": None,
    "case-classifier-outcome": True, "case-id": "",
}


def retain_explorer_controls() -> None:
    """Keep these widget values when the user briefly visits another dashboard tab."""
    for key in (*_FILTER_DEFAULTS, "case-agreement-tab"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def _reset_filters() -> None:
    st.session_state.update(_FILTER_DEFAULTS)
    st.session_state["case-scope"] = None


def _filters() -> RecordFilters:
    with st.container(key="glass-case-filters"):
        actual_column, count_column, model_column, id_column = st.columns(4, gap="small")
        with actual_column:
            actual = st.selectbox(
                "Actual label", [None, 0, 1], key="case-actual",
                format_func=lambda label: "Any label" if label is None else DATA_LABELS[label],
            )
        with count_column:
            count = st.selectbox(
                "Correct classifiers", [None, 0, 1, 2, 3], key="case-correctness",
                format_func=lambda value: "Any count" if value is None else f"{value} of 3",
            )
        with model_column:
            classifier = st.selectbox(
                "Classifier", [None, *MODEL_NAMES], key="case-classifier",
                format_func=lambda model: "Any classifier" if model is None else SHORT_NAMES[model],
            )
        with id_column:
            record_id = st.text_input("Record ID", key="case-id", placeholder="Enter a row number", max_chars=12)
        with st.container(horizontal=True, vertical_alignment="bottom", gap="medium", key="filter-actions"):
            outcome = True
            if classifier is not None:
                outcome = st.segmented_control(
                    "Selected classifier outcome", [True, False], key="case-classifier-outcome",
                    format_func=lambda correct: "Correct" if correct else "Incorrect", default=True, required=True,
                )
            st.button("Reset Filters", icon=":material/filter_alt_off:", on_click=_reset_filters)
    return RecordFilters(actual, count, classifier, outcome, record_id)


def _step_page(page_key: str, shift: int) -> None:
    st.session_state[page_key] += shift


def _refresh(page_key: str, revision_key: str) -> None:
    st.session_state[revision_key] = st.session_state.get(revision_key, 0) + 1
    st.session_state[page_key] = 0


def _set_expanded(keys: tuple[str, ...], opened: bool) -> None:
    for key in keys:
        st.session_state[key] = opened


def _show_predictions(row: pd.Series) -> None:
    actual = int(row["actual_label"])
    panels = []
    for model, name in MODEL_NAMES.items():
        prediction = int(row[model])
        correct = prediction == actual
        status, icon = ("Correct", "check_circle") if correct else ("Incorrect", "error")
        panels.append(
            f'<div class="case-prediction" data-correct="{str(correct).lower()}">'
            f'<div class="case-model-name">{escape(name)}</div>'
            f'<strong>{escape(DATA_LABELS[prediction])}</strong>'
            f'<div class="case-outcome"><span class="lab-icon" aria-hidden="true">{icon}</span>{status}</div></div>'
        )
    st.html('<div class="case-prediction-grid" aria-label="Archived model predictions">' + "".join(panels) + "</div>")


def _show_content(preview: EmailPreview | None, subject: str | None, language: str, key: str) -> None:
    unavailable = (
        "This dataset contains email bodies only." if language == "en"
        else "No verified subject is available for display."
    )
    subject_note = ""
    if subject:
        subject_note = "<small>Redacted original</small>"
    elif preview is not None and preview.topics:
        subject_note = f"<small>Inferred topic · {escape(preview.topics[0])}</small>"
    st.html(
        '<div class="case-subject"><span>Subject</span>'
        f'<strong>{escape(subject or unavailable)}</strong>'
        f"{subject_note}"
        "</div>"
    )
    if preview is None:
        st.caption("Prepare the matching local corpus to view excerpts and text statistics.")
        return

    stats = preview.statistics
    figures = (
        ("Words", f"{stats.words:,}"),
        ("Characters", f"{stats.characters:,}"),
        ("Unique words", f"{stats.unique_words:,}"),
        ("Avg. word length", f"{stats.average_word_length:.1f}"),
    )
    fields = "".join(f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in figures)
    st.html(f'<dl class="case-text-stats" aria-label="Archived text statistics">{fields}</dl>')

    if preview.summary:
        content_kind, kind, content = "Generated safety summary", "summary", preview.summary
    elif preview.excerpt:
        content_kind, kind, content = "Redacted original excerpt", "excerpt", preview.excerpt
    elif preview.topics:
        content_kind, kind = "Generated topic summary", "summary"
        content = f"The archived text mentions {' and '.join(preview.topics[:2])}."
    else:
        content_kind, kind = "Original excerpt unavailable", "excerpt"
        content = "No sufficiently readable passage was available after redaction."
    st.html(f'<span class="case-content-kind" data-kind="{kind}">{content_kind}</span>')
    with st.container(key=f"case-preview-{key}"):
        st.text(content)


def _show_characteristics(preview: EmailPreview, key: str) -> None:
    if not st.toggle("Show email characteristics", key=f"{key}-characteristics"):
        return
    topics = ", ".join(preview.topics) if preview.topics else "No recurring topic matched the display rules."
    findings = "".join(f"<li>{escape(item)}</li>" for item in preview.indicators)
    observations = f"<ul>{findings}</ul>" if findings else "<p>No request or persuasion cue matched the display rules.</p>"
    st.html(
        '<div class="case-characteristics" aria-label="Email characteristics">'
        f'<p><strong>Observed topics</strong> · {escape(topics)}</p>{observations}'
        "<p>Rules look for phrases such as time pressure, requests for information, or a promised reward. "
        "These observations describe the wording. Classifier feature attribution was outside this evaluation.</p>"
        "<p>Counts use the archived normalized text before display redactions. Character count includes spaces. "
        "Average word length excludes spaces.</p></div>"
    )


def _show_record(
    row: pd.Series, preview: EmailPreview | None, subject: str | None, language: str, key: str,
) -> None:
    actual = int(row["actual_label"])
    majority = int(row[MAJORITY_VOTE])
    agreement = bool(row["unanimous"])
    status = "Unanimous" if agreement else "Disagreement"
    vote_outcome = "Correct" if majority == actual else "Incorrect"
    label = f"Record {int(row['row_number'])} · {DATA_LABELS[actual]} · {int(row['correct_count'])}/3 correct"
    with st.container(key=f"glass-record-{key}"):
        card = st.expander(
            label, key=key, on_change="rerun", icon=":material/done_all:" if agreement else ":material/fork_right:",
        )
        if card.open:
            with card:
                st.caption(f"{LANGUAGES[language]} · Test fold {int(row['fold'])} of {CV_FOLDS} · Actual class {DATA_LABELS[actual]}")
                _show_content(preview, subject, language, key)
                _show_predictions(row)
                if preview is not None:
                    _show_characteristics(preview, key)
                st.markdown(
                    f":material/how_to_vote: **Majority vote** · {DATA_LABELS[majority]} · {vote_outcome}"
                    f"  \n:material/compare_arrows: **{status}**"
                )


def _show_cases(study: DisagreementStudy, language: str, unanimous: bool, filters: RecordFilters) -> None:
    eligible = filter_records(study.analysis.records, unanimous, filters)
    group = "agree" if unanimous else "split"
    prefix = f"case-{language}-{group}"
    page_key, revision_key = f"{prefix}-page", f"{prefix}-revision"
    scope = (study.run_id, language, unanimous, filters)
    if scope != st.session_state.get("case-scope"):
        st.session_state["case-scope"] = scope
        st.session_state[page_key] = 0
    page = st.session_state[page_key]
    seed = SAMPLE_SEED + st.session_state.get(revision_key, 0)
    sample = sample_records(eligible, seed, previews=study.previews)
    if sample.empty:
        st.info("No saved records in this category match the current filters.")
        return
    if len(sample) < SAMPLE_SIZE:
        count = len(sample)
        st.info(f"Showing all {count} matching {'record' if count == 1 else 'records'}. This category has fewer than {SAMPLE_SIZE} matches.")
    start = page * _PAGE_SIZE
    visible = sample.iloc[start : start + _PAGE_SIZE]
    record_keys = tuple(f"{prefix}-open-{record_id}" for record_id in visible["row_number"])
    with st.container(key="comparison-actions", horizontal=True, wrap=True, gap="small"):
        st.button("Previous", key=f"{prefix}-previous", icon=":material/chevron_left:",
                  disabled=page == 0, on_click=_step_page, args=(page_key, -1))
        st.button("Next", key=f"{prefix}-next", icon=":material/chevron_right:",
                  disabled=start + _PAGE_SIZE >= len(sample), on_click=_step_page, args=(page_key, 1))
        st.button("Refresh Samples", key=f"{prefix}-refresh", icon=":material/refresh:",
                  on_click=_refresh, args=(page_key, revision_key))
        st.button("Expand All", key=f"{prefix}-expand", icon=":material/unfold_more:",
                  help="Expand the records on this page.", on_click=_set_expanded, args=(record_keys, True))
        st.button("Collapse All", key=f"{prefix}-collapse", icon=":material/unfold_less:",
                  help="Collapse the records on this page.", on_click=_set_expanded, args=(record_keys, False))
    st.caption(f"Showing {start + 1}–{start + len(visible)} of {len(sample)} sampled records · {len(eligible):,} eligible · seed {seed}")
    for (_, row), record_key in zip(visible.iterrows(), record_keys, strict=True):
        row_id = int(row["row_number"])
        preview = (study.previews or {}).get(row_id)
        _show_record(row, preview, study.subjects.get(row_id), language, record_key)


def show_explorer(study: DisagreementStudy, language: str) -> None:
    st.subheader("Email comparison explorer")
    st.caption(
        "Search the original row ID in the archived, language-specific sanitized dataset. "
        "Samples prioritize distinct correctness patterns, both actual labels, and available text context. "
        f"The initial seed is {SAMPLE_SEED} and increases by one on refresh."
    )
    if study.previews is None:
        st.info(
            "Cards show archived predictions and any reviewed subjects. "
            "See the README for local dataset preparation to enable body previews."
        )
    else:
        st.caption("Legitimate cards show redacted original wording. Phishing cards show locally generated safety summaries.")
    filters = _filters()
    agree, disagree = st.tabs(
        ["All Models Agree", "Models Disagree"], key="case-agreement-tab", on_change="rerun",
    )
    if agree.open:
        with agree:
            _show_cases(study, language, True, filters)
    if disagree.open:
        with disagree:
            _show_cases(study, language, False, filters)
