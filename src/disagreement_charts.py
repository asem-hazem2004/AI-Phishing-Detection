"""Interactive figures calculated from the archived disagreement analysis."""

import pandas as pd
import plotly.graph_objects as go

from src.config import DATA_LABELS, LANGUAGES, MODEL_NAMES
from src.dashboard_charts import (
    METRIC_HELP,
    MODEL_COLORS,
    SHORT_NAMES,
    chart_canvas,
    count_donut,
    percentage_axes,
)
from src.disagreement import MAJORITY_NAME, MAJORITY_VOTE, DisagreementAnalysis

CLASSIFIER_NAMES = {**MODEL_NAMES, MAJORITY_VOTE: MAJORITY_NAME}
CLASSIFIER_COLORS = {**MODEL_COLORS, MAJORITY_VOTE: "#DD9D51"}
_AGREEMENT_LABELS = ["Unanimous", "Disagreed"]
_AGREEMENT_COLORS = ["#28AC92", "#9B83E9"]


def agreement_donut(analysis: DisagreementAnalysis) -> go.Figure:
    return count_donut(
        _AGREEMENT_LABELS, [analysis.unanimous, analysis.disagreements],
        _AGREEMENT_COLORS, "evaluated emails", "of evaluated emails",
    )


def pairwise_heatmap(analysis: DisagreementAnalysis) -> go.Figure:
    models = list(MODEL_NAMES)
    row_labels = ["Naive Bayes", "Logistic Reg.", "Linear SVM"]
    column_labels = ["Naive<br>Bayes", "Logistic<br>Reg.", "Linear<br>SVM"]
    counts = analysis.pairwise_counts.loc[models, models].to_numpy()
    details = [
        [[MODEL_NAMES[row], MODEL_NAMES[column], int(counts[i, j]), analysis.total] for j, column in enumerate(models)]
        for i, row in enumerate(models)
    ]
    figure = chart_canvas(246, bottom=45)
    figure.add_heatmap(
        x=models, y=models, z=counts / analysis.total, customdata=details,
        zmin=0, zmax=1, xgap=5, ygap=5, showscale=False,
        colorscale=[[0, "#231E44"], [0.65, "#315D83"], [1, "#16777D"]],
        texttemplate="%{z:.1%}", textfont={"color": "#F1FEFF", "size": 13},
        hovertemplate=(
            "<b>%{customdata[0]}<br>%{customdata[1]}</b><br>"
            "%{customdata[2]:,} of %{customdata[3]:,} matched<br>%{z:.4%} agreement<extra></extra>"
        ),
    )
    figure.update_xaxes(tickmode="array", tickvals=models, ticktext=column_labels, fixedrange=True, automargin=True)
    figure.update_yaxes(
        tickmode="array", tickvals=models, ticktext=row_labels, autorange="reversed",
        fixedrange=True, automargin=True,
    )
    return figure


def correctness_chart(analysis: DisagreementAnalysis) -> go.Figure:
    counts = analysis.correctness.loc[[3, 2, 1, 0]].to_numpy()
    figure = chart_canvas(236)
    figure.add_bar(
        x=counts, y=["3 correct", "2 correct", "1 correct", "0 correct"], orientation="h",
        marker_color=["#28AC92", "#2FAAC9", "#9B83E9", "#DD9D51"], customdata=counts / analysis.total,
        texttemplate="%{x:,}", textposition="outside", cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{x:,} emails<br>%{customdata:.4%} of evaluated emails<extra></extra>",
    )
    figure.update_layout(barcornerradius=4, bargap=0.40, showlegend=False)
    figure.update_xaxes(range=[0, int(max(counts)) * 1.24], nticks=5, automargin=True, fixedrange=True)
    figure.update_yaxes(autorange="reversed", automargin=True, fixedrange=True)
    return figure


def _agreement_share_chart(counts: pd.DataFrame) -> go.Figure:
    figure = chart_canvas(236, bottom=60)
    totals = counts.sum(axis=1)
    shares = counts.div(totals.where(totals.ne(0)), axis=0).fillna(0)
    for unanimous, name, color in zip((True, False), _AGREEMENT_LABELS, _AGREEMENT_COLORS, strict=True):
        figure.add_bar(
            x=shares[unanimous], y=counts.index.tolist(), name=name, orientation="h", marker_color=color,
            customdata=list(zip(counts[unanimous], totals, strict=True)),
            hovertemplate=(
                "<b>%{y} · " + name + "</b><br>%{customdata[0]:,} of %{customdata[1]:,} emails"
                "<br>%{x:.4%}<extra></extra>"
            ),
        )
    figure.update_layout(barmode="stack", bargap=0.43, barcornerradius=4, legend_traceorder="normal")
    percentage_axes(figure)
    return figure


def agreement_by_label_chart(analysis: DisagreementAnalysis) -> go.Figure:
    counts = analysis.agreement_by_label.rename(index=dict(enumerate(DATA_LABELS)))
    return _agreement_share_chart(counts)


def error_chart(analysis: DisagreementAnalysis) -> go.Figure:
    figure = chart_canvas(255, bottom=82)
    for model, name in CLASSIFIER_NAMES.items():
        scores = analysis.scores.loc[model]
        figure.add_bar(
            x=[int(scores["fp"]), int(scores["fn"])], y=["False positive", "False negative"],
            name=SHORT_NAMES.get(model, name), meta=name, orientation="h", marker_color=CLASSIFIER_COLORS[model],
            customdata=["Legitimate email flagged as phishing", "Phishing email missed"],
            hovertemplate="<b>%{meta}</b><br>%{y} · %{x:,}<br>%{customdata}<extra></extra>",
        )
    figure.update_layout(barmode="group", bargap=0.29, bargroupgap=0.15, barcornerradius=4)
    figure.update_xaxes(rangemode="tozero", automargin=True, fixedrange=True)
    figure.update_yaxes(autorange="reversed", automargin=True, fixedrange=True)
    return figure


def language_agreement_chart(analyses: dict[str, DisagreementAnalysis]) -> go.Figure:
    counts = pd.DataFrame.from_dict(
        {LANGUAGES[code]: {True: item.unanimous, False: item.disagreements} for code, item in analyses.items()},
        orient="index",
    )
    return _agreement_share_chart(counts)


def language_f1_chart(analyses: dict[str, DisagreementAnalysis]) -> go.Figure:
    figure = chart_canvas(270, bottom=84)
    for model, name in CLASSIFIER_NAMES.items():
        figure.add_bar(
            x=[float(item.scores.at[model, "f1"]) for item in analyses.values()],
            y=[LANGUAGES[code] for code in analyses], name=SHORT_NAMES.get(model, name),
            orientation="h", meta=name, marker_color=CLASSIFIER_COLORS[model],
            hovertemplate="<b>%{y} · %{meta}</b><br>F1-score %{x:.4%}<br>" + METRIC_HELP["f1"] + "<extra></extra>",
        )
    figure.update_layout(barmode="group", bargap=0.29, bargroupgap=0.15, barcornerradius=4)
    percentage_axes(figure)
    return figure
