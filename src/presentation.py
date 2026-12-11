"""Accessible presentation helpers shared across the Streamlit pages."""

from dataclasses import dataclass
from html import escape

import streamlit as st

from src.config import ROOT

STYLESHEET = ROOT / "ui" / "dashboard.css"
LOADING_ANALYSIS = (
    '<div class="lab-loader" role="status" aria-live="polite">'
    '<span class="lab-loader-indicator" aria-hidden="true"></span>Analyzing email text…</div>'
)


def apply_styles() -> None:
    # The HTML renderer filters style tags. Markdown renders this trusted local stylesheet.
    stylesheet = STYLESHEET.read_text(encoding="utf-8")
    with st.container(key="style-host"):
        st.markdown(f"<style>\n{stylesheet}\n</style>", unsafe_allow_html=True)


@dataclass(frozen=True)
class Statistic:
    label: str
    value: int | str
    detail: str
    icon: str
    accent: str = "cyan"
    help: str = ""
    fraction: float | None = None


def show_hero(title: str, description: str, *, icon: str, context: str) -> None:
    with st.container(key="hero", gap="small"):
        st.markdown(f":material/{icon}: **{context}**")
        st.title(title, anchor=False)
        st.write(description)


def panel_heading(title: str, icon: str) -> None:
    st.markdown(f":material/{icon}: **{title}**")


def _stat_markup(statistic: Statistic) -> str:
    value = f"{statistic.value:,}" if isinstance(statistic.value, int) else statistic.value
    number = escape(value)
    # Preserve formatted thousands and leave an exact text value for assistive technology.
    if isinstance(statistic.value, int) and 0 <= statistic.value <= 999:
        number = (
            f'<span class="lab-count" aria-hidden="true" data-value="{number}" '
            f'style="--lab-count-end:{statistic.value}"></span>'
            f'<span class="lab-screen-reader">{number}</span>'
        )
    progress = ""
    if statistic.fraction is not None:
        measured = min(1.0, max(0.0, statistic.fraction))
        progress = (
            f'<div class="lab-progress" aria-hidden="true">'
            f'<span style="--measured-share:{measured:.8f}"></span></div>'
        )
    return (
        f'<article class="lab-stat" data-accent="{escape(statistic.accent)}" tabindex="0" '
        f'title="{escape(statistic.help or statistic.detail)}">'
        f'<div class="lab-stat-label"><span class="lab-icon" aria-hidden="true">{escape(statistic.icon)}</span>'
        f'{escape(statistic.label)}</div><strong class="lab-stat-number">{number}</strong>'
        f'<div class="lab-stat-detail">{escape(statistic.detail)}</div>{progress}</article>'
    )


def show_statistics(statistics: list[Statistic], label: str) -> None:
    # Use only app labels and serialized numeric artifacts in this HTML.
    cards = "".join(_stat_markup(item) for item in statistics)
    st.html(f'<section class="lab-stat-grid" aria-label="{escape(label)}">{cards}</section>')
