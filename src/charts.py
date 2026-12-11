"""Export comparison figures from one completed experiment."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter

from src.config import DATA_LABELS, SCORE_NAMES

_MODEL_COLORS = ["#147873", "#325F9E", "#95541D"]
_SCORE_COLORS = ["#285F9B", "#148278", "#AA5919", "#714F9C"]


def _save(figure, directory: Path, filename: str) -> None:
    figure.savefig(directory / filename, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def export_charts(metrics: pd.DataFrame, dataset_stats: dict, directory: Path) -> None:
    """Write score, timing, error, and class distribution charts as PNGs."""
    with sns.axes_style("whitegrid"), sns.plotting_context("notebook"):
        _plot_scores(metrics, directory)
        _plot_timings(metrics, directory)
        _plot_confusion(metrics, directory)
        _plot_class_counts(dataset_stats, directory)


def export_cv_chart(summary: pd.DataFrame, directory: Path) -> None:
    """Show each model's mean and one sample standard deviation across folds."""
    with sns.axes_style("whitegrid"), sns.plotting_context("notebook"):
        figure, axes = plt.subplots(2, 2, figsize=(11, 5.6), layout="constrained", sharex=True)
        for axis, (metric, title), color in zip(axes.flat, SCORE_NAMES.items(), _SCORE_COLORS, strict=True):
            axis.errorbar(
                summary[f"{metric}_mean"], summary["model"], xerr=summary[f"{metric}_std"],
                fmt="o", color=color, capsize=4, linewidth=1.8,
            )
            axis.invert_yaxis()
            axis.set(xlim=(0, 1), title=title)
            axis.yaxis.grid(False)
            axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
            sns.despine(ax=axis, left=True)
        figure.supxlabel("Grouped 5-fold mean ± one standard deviation")
        _save(figure, directory, "cross_validation.png")


def _plot_scores(metrics: pd.DataFrame, directory: Path) -> None:
    figure, axis = plt.subplots(figsize=(10.5, 4.3), layout="constrained")
    scores = metrics.set_index("model")[list(SCORE_NAMES)].rename(columns=SCORE_NAMES)
    scores.plot.barh(ax=axis, width=0.76, color=_SCORE_COLORS)
    axis.invert_yaxis()
    axis.set(xlim=(0, 1), ylabel="", xlabel="Held-out test score", title="Classification scores by model")
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.yaxis.grid(False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False)
    sns.despine(ax=axis, left=True)
    _save(figure, directory, "model_scores.png")


def _plot_timings(metrics: pd.DataFrame, directory: Path) -> None:
    figure, axes = plt.subplots(ncols=2, figsize=(11, 3.4), sharey=True, layout="constrained")
    for axis, field, title in zip(
        axes, ("train_ms", "predict_ms"), ("Classifier fit", "Median test-batch prediction"), strict=True
    ):
        values = metrics[field]
        bars = axis.barh(metrics["model"], values, color=_MODEL_COLORS)
        axis.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        axis.set(xlim=(0, values.max() * 1.27), title=title, xlabel="Milliseconds")
        axis.yaxis.grid(False)
        sns.despine(ax=axis, left=True)
    axes[0].invert_yaxis()
    _save(figure, directory, "model_timings.png")


def _plot_confusion(metrics: pd.DataFrame, directory: Path) -> None:
    figure, axes = plt.subplots(ncols=len(metrics), figsize=(11, 4.0), layout="constrained")
    maximum = metrics[["tn", "fp", "fn", "tp"]].to_numpy().max()
    for axis, row in zip(axes, metrics.itertuples(index=False), strict=True):
        sns.heatmap(
            [[row.tn, row.fp], [row.fn, row.tp]],
            ax=axis,
            annot=True,
            fmt="d",
            cmap="Blues",
            vmin=0,
            vmax=maximum,
            linewidths=1,
            linecolor="white",
            cbar=False,
            square=True,
            xticklabels=DATA_LABELS,
            yticklabels=DATA_LABELS,
        )
        axis.set(title=row.model, xlabel="Predicted label", ylabel="Actual label")
        axis.tick_params(axis="both", rotation=0)
    _save(figure, directory, "confusion_matrices.png")


def _plot_class_counts(dataset_stats: dict, directory: Path) -> None:
    figure, axis = plt.subplots(figsize=(6.8, 3.8), layout="constrained")
    counts = [dataset_stats["cleaned_class_counts"][str(label)] for label in range(len(DATA_LABELS))]
    bars = axis.bar(DATA_LABELS, counts, color=["#147873", "#AA5919"], width=0.46)
    axis.bar_label(bars, fmt="{:,.0f}", padding=5)
    axis.set(ylim=(0, max(counts) * 1.18), ylabel="Email count", title="Class distribution after cleaning")
    axis.xaxis.grid(False)
    sns.despine(ax=axis)
    _save(figure, directory, "class_distribution.png")
