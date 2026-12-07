"""The poster figures of the curves: best seen and top-5% rows found, over the 6 datasets.

Each figure shows the comparison "Optimization performance" at batch size 1, as the dashboard chart
"Across datasets" (Median, IQR) does. For each method, the line is the median over
datasets of the mean over seeds, and the band is the IQR over datasets. The method
"Theoretical maximum" has a dotted line, no band, and a label at its right end.

- Best seen shows the gap to the best value, ``1 - normalized best seen``, as the
  dashboard does. A gap of 0 means that a run found the best row of the dataset.
- Top 5% shows the share of the top-5% rows found.

The y axis is linear from 0 to ``LINEAR_BELOW`` and log above it, so that a value of 0 shows.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from bo_metrics import aggregate, best_seen, top_5_percent
from bo_metrics.curve_metric import CurveMetric, compute_metric_curves, summary_to_gap
from bo_metrics.data import Benchmark, get_comparison, select, select_comparison
from bo_metrics.styles import METHOD_STYLES, THEORETICAL_MAX, THEORETICAL_MAX_LABEL, ordered_methods
from poster import style

COMPARISON_ID = "tfm_in_bo"
# The y axis is linear below this value and log above it.
LINEAR_BELOW = 1e-3
BAND_ALPHA = 0.12
# Each metric of the curve figures, with its y label.
CURVE_FIGURES = (
    (best_seen.METRIC, "1 − normalized best seen (↓)"),
    (top_5_percent.METRIC, "Top-5% rows found (↑)"),
)


def write_curve_figures(benchmark: Benchmark) -> None:
    """Write one curve figure for each metric of ``CURVE_FIGURES``."""
    comparison = get_comparison(COMPARISON_ID)
    results = select(select_comparison(benchmark.results, comparison), batch_sizes=[style.BATCH_SIZE])
    labels = {**benchmark.method_labels, THEORETICAL_MAX: THEORETICAL_MAX_LABEL}
    for metric, ylabel in CURVE_FIGURES:
        summary = across_datasets_summary(metric, results, benchmark)
        fig, ax = style.new_figure()
        _draw_curves(ax, summary, labels)
        _set_symlog_y_axis(ax)
        style.draw_grid(ax)
        ax.set_xlim(left=1, right=summary["iterations_done"].max())
        ax.set(xlabel="Iterations", ylabel=ylabel)
        style.save_figure(fig, f"{comparison.id}_{metric.name}_curves")


def across_datasets_summary(metric: CurveMetric, results: pd.DataFrame, benchmark: Benchmark) -> pd.DataFrame:
    """Return the median and the IQR over datasets of the mean over seeds, as the dashboard computes it.

    For a metric with ``show_gap`` (best seen), return the summary of the gap ``1 - value``.
    """
    curves = compute_metric_curves(metric, results, benchmark)
    summary = aggregate.summarize_across_datasets(curves, metric.normalized_column)
    return summary_to_gap(summary) if metric.show_gap else summary


def _draw_curves(ax: plt.Axes, summary: pd.DataFrame, labels: dict[str, str]) -> None:
    """Draw the line and the band of each method of ``summary`` as steps."""
    for method in ordered_methods(set(summary["method"])):
        rows = summary[summary["method"] == method].sort_values("iterations_done")
        line_style = METHOD_STYLES[method]
        if line_style.band == "fill":
            ax.fill_between(
                rows["iterations_done"],
                rows["lower"],
                rows["upper"],
                step="post",
                color=line_style.color,
                alpha=BAND_ALPHA,
                linewidth=0,
            )
        else:
            # The theoretical maximum gets a label at the right end of its line, not a band.
            ax.annotate(
                f"{labels[method].lower()} (median)",
                xy=(rows["iterations_done"].iloc[-1], rows["center"].iloc[-1]),
                xytext=(0, 1.5 * style.SCALE),
                textcoords="offset points",
                ha="right",
                va="bottom",
                color=line_style.color,
                fontsize=plt.rcParams["ytick.labelsize"],
            )
        ax.plot(
            rows["iterations_done"],
            rows["center"],
            drawstyle="steps-post",
            color=line_style.color,
            linestyle=line_style.linestyle,
            linewidth=style.LINE_WIDTH,
            # The poster has one legend for all figures, so this figure draws no legend.
            # The label lets ``ax.legend()`` draw one.
            label=labels[method],
        )


def _set_symlog_y_axis(ax: plt.Axes) -> None:
    """Make the y axis linear from 0 to ``LINEAR_BELOW`` and log from there to 1, with ticks 0, 10^k and 1."""
    ax.set_yscale("symlog", linthresh=LINEAR_BELOW, linscale=0.5)
    exponents = range(round(math.log10(LINEAR_BELOW)), 1)
    ax.yaxis.set_major_locator(FixedLocator([0, *(10.0**k for k in exponents)]))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda y, _: "0" if y == 0 else "1" if y == 1 else f"$10^{{{round(math.log10(y))}}}$")
    )
    ax.yaxis.set_minor_locator(FixedLocator([m * 10.0**k for k in exponents[:-1] for m in range(2, 10)]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(bottom=0, top=1)
