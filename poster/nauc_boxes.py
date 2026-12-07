"""The poster figures of the nAUC box plots: the initial-design and observation-noise comparisons.

Each figure is the dashboard chart "nAUC box plots" over datasets, at batch size 1 and
the last iteration (90), for one comparison and one metric. Each group on the x axis is an
initial-design size or a noise level (``Comparison.box_layout``), with one box per model:
GP-BO, TabPFN-BO and TabICL-BO. The poster does not show the box of random search.

One value of a box is the mean nAUC over the seeds of one dataset. For best seen, the box
shows 1 minus that value, as the dashboard does, so lower is better. For top 5%, it shows
the nAUC, so higher is better. The box is the IQR, the thick line is the median, and the
whiskers go to the lowest and the highest value.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

from bo_metrics import aggregate, best_seen, top_5_percent
from bo_metrics.curve_metric import NAUC_COLUMN, CurveMetric, compute_metric_curves, to_gap
from bo_metrics.data import Benchmark, BoxLayout, get_comparison, select, select_comparison
from bo_metrics.styles import METHOD_STYLES
from poster import style

COMPARISON_IDS = ("initial_design", "observation_noise")
# The models of the box layout that the poster shows.
SHOWN_MODEL_IDS = ("gp-bo", "tabpfn", "tabicl")
# Each metric of the box figures, with its y label.
BOX_FIGURES = (
    (best_seen.METRIC, "1 − nAUC of best seen (↓)"),
    (top_5_percent.METRIC, "nAUC of top-5% rows found (↑)"),
)
GROUP_WIDTH = 0.84
BOX_FILL_ALPHA = 0.3
# The y ticks that a figure labels, if they are in its range. The values of a figure can
# cover less than a power of 10, so ticks at the powers of 10 only would label one value.
TICK_CANDIDATES = (0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
# The margin above and below the values, as a share of their log range.
Y_MARGIN = 0.04


def write_box_figures(benchmark: Benchmark) -> None:
    """Write one box figure for each comparison of ``COMPARISON_IDS`` and each metric of ``BOX_FIGURES``."""
    for comparison in (get_comparison(comparison_id) for comparison_id in COMPARISON_IDS):
        results = select(select_comparison(benchmark.results, comparison), batch_sizes=[style.BATCH_SIZE])
        last_iteration = int(results["iteration"].max()) + 1
        for metric, ylabel in BOX_FIGURES:
            values = box_values(metric, results, benchmark, last_iteration)
            values = values[values.index.get_level_values("method").isin(_shown_methods(comparison.box_layout))]
            fig, ax = style.new_figure()
            _draw_boxes(ax, values, comparison.box_layout)
            _set_log_y_axis(ax, values)
            ax.set(xlabel=comparison.box_layout.axis_label, ylabel=ylabel)
            ax.set_title(f"Iteration {last_iteration}", fontsize=plt.rcParams["axes.labelsize"])
            style.save_figure(fig, f"{comparison.id}_{metric.name}_nauc_boxes")


def box_values(metric: CurveMetric, results: pd.DataFrame, benchmark: Benchmark, iteration: int) -> pd.Series:
    """Return the box values at ``iteration``: the mean nAUC over seeds, indexed by method and dataset.

    These are the values of the dashboard's box plots over datasets. For a metric with
    ``show_gap`` (best seen), return 1 minus these values.

    Raises:
        ValueError: If no run reaches ``iteration``.
    """
    curves = compute_metric_curves(metric, results, benchmark)
    means = aggregate.mean_over_seeds(curves, NAUC_COLUMN)
    at_iteration = means[means["iterations_done"] == iteration].set_index(["method", "dataset_id"])[NAUC_COLUMN]
    if at_iteration.empty:
        msg = f"No run reaches iteration {iteration}"
        raise ValueError(msg)
    return to_gap(at_iteration) if metric.show_gap else at_iteration


def _shown_methods(layout: BoxLayout) -> list[str]:
    """Return the method IDs of the boxes that the poster shows: the models of ``SHOWN_MODEL_IDS`` in each group."""
    return [
        method_ids[index]
        for _, method_ids in layout.groups
        for index, model in enumerate(layout.model_ids)
        if model in SHOWN_MODEL_IDS
    ]


def _draw_boxes(ax: plt.Axes, values: pd.Series, layout: BoxLayout) -> None:
    """Draw one box for each model of ``SHOWN_MODEL_IDS`` in each group of ``layout``."""
    models = [(index, model) for index, model in enumerate(layout.model_ids) if model in SHOWN_MODEL_IDS]
    slot_width = GROUP_WIDTH / len(models)
    for group_index, (_, method_ids) in enumerate(layout.groups):
        for slot, (model_index, model) in enumerate(models):
            color = METHOD_STYLES[model].color
            line = {"color": color, "linewidth": style.LINE_WIDTH * 0.6}
            ax.boxplot(
                values.loc[method_ids[model_index]].to_numpy(),
                positions=[group_index - GROUP_WIDTH / 2 + (slot + 0.5) * slot_width],
                widths=slot_width * 0.72,
                # The whiskers go to the lowest and the highest value, as on the dashboard.
                whis=(0, 100),
                patch_artist=True,
                showfliers=False,
                boxprops={
                    "facecolor": (*to_rgb(color), BOX_FILL_ALPHA),
                    "edgecolor": color,
                    "linewidth": line["linewidth"],
                },
                medianprops={"color": color, "linewidth": style.LINE_WIDTH},
                whiskerprops=line,
                capprops=line,
            )
    group_count = len(layout.groups)
    ax.set_xticks(range(group_count), [label for label, _ in layout.groups])
    ax.set_xlim(-0.5, group_count - 0.5)
    for boundary in range(1, group_count):
        ax.axvline(boundary - 0.5, color=style.GRID_COLOR, linewidth=style.MAJOR_GRID_WIDTH)


def _set_log_y_axis(ax: plt.Axes, values: pd.Series) -> None:
    """Make the y axis log, from just below the lowest value to just above the highest value.

    Raises:
        ValueError: If a value is 0 or less, because a log axis cannot show it.
    """
    if (values <= 0).any():
        msg = f"A log axis cannot show the box values that are 0 or less: {values[values <= 0].to_dict()}"
        raise ValueError(msg)
    margin = (values.max() / values.min()) ** Y_MARGIN
    lower, upper = values.min() / margin, values.max() * margin
    ax.set_yscale("log")
    ax.set_ylim(lower, upper)
    ax.yaxis.set_major_locator(FixedLocator([t for t in TICK_CANDIDATES if lower <= t <= upper]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_locator(LogLocator(subs=range(2, 10)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    style.draw_grid(ax, axis="y")
