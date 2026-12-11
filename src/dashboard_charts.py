"""Plotly charts for the measured figures in the Streamlit application."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DATA_LABELS, MODEL_NAMES, SCORE_NAMES

MODEL_COLORS = {"naive_bayes": "#2FAAC9", "logistic_regression": "#28AC92", "linear_svc": "#9B83E9"}
SHORT_NAMES = {"naive_bayes": "Naive Bayes", "logistic_regression": "Logistic Regression", "linear_svc": "LinearSVC"}
METRIC_HELP = {
    "accuracy": "Share of all emails the classifier labeled correctly.",
    "precision": "Share of flagged emails labeled phishing in the dataset.",
    "recall": "Share of phishing emails the classifier flagged.",
    "f1": "Harmonic mean of phishing precision and recall.",
}
CLASS_COLORS = ["#28AC92", "#E5A354"]
_GRID_COLOR = "rgba(128,155,185,.20)"


def chart_canvas(height: int, *, bottom: int = 38, top: int = 9) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        height=height,
        autosize=True,
        margin={"l": 8, "r": 10, "t": top, "b": bottom},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"size": 12},
        hovermode="closest",
        hoverlabel={"namelength": -1},
        legend={"orientation": "h", "x": 0, "y": -0.17, "yanchor": "top"},
        dragmode=False,
    )
    return figure


def percentage_axes(figure: go.Figure) -> None:
    figure.update_xaxes(
        range=[0, 1], tickformat=".0%", nticks=6, gridcolor=_GRID_COLOR,
        zeroline=False, fixedrange=True, automargin=True,
    )
    figure.update_yaxes(autorange="reversed", fixedrange=True, automargin=True, showgrid=False)


def comparison_chart(
    scores: pd.DataFrame, *, models: dict[str, str] = MODEL_NAMES, colors: dict[str, str] = MODEL_COLORS,
) -> go.Figure:
    """Plot the same four scored measures for each classifier."""
    figure = chart_canvas(350, bottom=78)
    rows = scores.set_index("model_id")
    for model_id, name in models.items():
        row = rows.loc[model_id]
        figure.add_bar(
            x=[float(row[metric]) for metric in SCORE_NAMES],
            y=list(SCORE_NAMES.values()),
            name=SHORT_NAMES.get(model_id, name),
            meta=name,
            customdata=list(METRIC_HELP.values()),
            orientation="h",
            marker_color=colors[model_id],
            hovertemplate="<b>%{meta}</b><br>%{y} %{x:.4%}<br>%{customdata}<extra></extra>",
        )
    figure.update_layout(barmode="group", bargap=0.29, bargroupgap=0.13, barcornerradius=4)
    percentage_axes(figure)
    return figure


def confusion_matrix_chart(row: pd.Series, maximum: int) -> go.Figure:
    """Plot exact counts with the actual labels in rows."""
    figure = chart_canvas(264)
    figure.add_heatmap(
        z=[[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]],
        x=list(DATA_LABELS),
        y=list(DATA_LABELS),
        zmin=0,
        zmax=maximum,
        colorscale=[[0, "#172A47"], [0.48, "#245477"], [1, "#197E89"]],
        showscale=False,
        xgap=6,
        ygap=6,
        texttemplate="%{z}",
        textfont={"size": 23, "color": "#F1FEFF"},
        hovertemplate="Actual %{y}<br>Predicted %{x}<br><b>%{z:,} emails</b><extra></extra>",
    )
    figure.update_xaxes(title_text="Predicted label", side="bottom", fixedrange=True, automargin=True)
    figure.update_yaxes(title_text="Actual label", autorange="reversed", fixedrange=True, automargin=True)
    return figure


def cross_validation_chart(summary: pd.DataFrame, metric: str) -> go.Figure:
    """Show fold means with one sample standard deviation per model."""
    figure = chart_canvas(235)
    rows = summary.set_index("model_id")
    for model_id, name in MODEL_NAMES.items():
        row = rows.loc[model_id]
        mean = float(row[f"{metric}_mean"])
        deviation = float(row[f"{metric}_std"])
        color = MODEL_COLORS[model_id]
        figure.add_scatter(
            x=[mean],
            y=[SHORT_NAMES[model_id]],
            mode="markers",
            name=name,
            meta=name,
            customdata=[[deviation * 100, METRIC_HELP[metric]]],
            marker={"size": 13, "color": color},
            error_x={"type": "data", "array": [deviation], "color": color, "thickness": 2.5, "width": 5},
            hovertemplate=(
                "<b>%{meta}</b><br>Fold mean %{x:.4%}<br>"
                "Sample SD %{customdata[0]:.4f} pp<br>%{customdata[1]}<extra></extra>"
            ),
            showlegend=False,
        )
    percentage_axes(figure)
    figure.update_xaxes(title_text=SCORE_NAMES[metric])
    return figure


def count_donut(
    labels: list[str], values: list[int], colors: list[str], detail: str, hover_scope: str,
) -> go.Figure:
    """Show count and proportion for each category and the total in the center."""
    figure = chart_canvas(235, bottom=50)
    figure.add_pie(
        labels=labels,
        values=values,
        hole=0.72,
        sort=False,
        direction="clockwise",
        rotation=0,
        textinfo="none",
        marker={"colors": colors, "line": {"color": "rgba(0,0,0,0)", "width": 0}},
        hovertemplate="<b>%{label}</b><br>%{value:,} emails<br>%{percent:.4%} " + hover_scope + "<extra></extra>",
    )
    figure.add_annotation(
        x=0.5, y=0.55, xref="paper", yref="paper", text=f"<b>{sum(values):,}</b>",
        showarrow=False, font={"size": 26},
    )
    figure.add_annotation(x=0.5, y=0.42, xref="paper", yref="paper", text=detail, showarrow=False)
    figure.update_layout(legend={"x": 0.5, "xanchor": "center", "y": -0.04, "yanchor": "top"})
    return figure


def distribution_donut(counts: dict[str, int]) -> go.Figure:
    """Show the legitimate and phishing counts in one cleaned corpus."""
    values = [int(counts[str(label)]) for label in range(len(DATA_LABELS))]
    return count_donut(list(DATA_LABELS), values, CLASS_COLORS, "usable emails", "of this dataset")


def show_chart(figure: go.Figure, key: str, alt_text: str) -> None:
    st.plotly_chart(
        figure, key=key, width="stretch", theme="streamlit", alt=alt_text,
        config={"displayModeBar": False, "displaylogo": False, "responsive": True, "scrollZoom": False},
    )
