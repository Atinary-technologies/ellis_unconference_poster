"""The definition of a per-iteration metric, and the computation that all metrics share.

A metric module (``best_seen``, ``top_5_percent``) computes one row for each iteration of
each run, and describes itself with a ``CurveMetric``. ``compute_metric_curves`` then adds
the method "Theoretical maximum" (if the metric has a bound) and the nAUC of each run.
The dashboard and the poster both start from these curves, so they show the same numbers.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import pandas as pd

from bo_metrics.data import RUN_KEY, Benchmark
from bo_metrics.styles import THEORETICAL_MAX

NAUC_COLUMN = "nauc"


@dataclasses.dataclass(frozen=True)
class CurveMetric:
    """What a metric computes, and how the dashboard labels it.

    Attributes:
        name: The key of the metric, for example ``"best_seen"``.
        title: The name of the metric on the dashboard, for example ``"Best seen"``.
        description: One sentence that tells what the metric is.
        compute_curves: Gives the curves of a ``select`` of the benchmark's results.
        normalized_column: The column of the curves that has the same scale on all datasets,
            from 0 to 1. The charts over datasets and the nAUC use it.
        normalized_label: The y label of the charts. If ``show_gap``, it labels the gap.
        dataset_column: The column of the curves that the per-dataset tables show.
        dataset_label: Gives the y label of the per-dataset chart of a dataset, or None to
            use ``normalized_label``.
        theoretical_max_column: The column of the curves that gives the most that a run
            can reach at each iteration, or None. ``add_theoretical_max_method`` makes the
            method "Theoretical maximum" from it, and the nAUC divides by the area under it.
        y_max: The top of the y axis of all charts, or None to fit it to the data. The y
            axis is log, so its bottom always fits the data.
        dataset_y_to_max: If True, the y axis of each per-dataset chart stops at the largest
            value of ``theoretical_max_column`` on that dataset. Thus a dataset where no run
            can reach 1 gets a taller curve.
        notes: Label and text pairs that the dashboard shows below the description. The
            first one gives the scale of ``normalized_column``.
        show_gap: If True, the charts show the gap to the best value, ``1 - normalized_column``
            (see ``to_gap``), and the box plots show ``1 - nAUC``. On a log axis, the gap
            keeps apart the curves that are near the best value. The tables show the value.
    """

    name: str
    title: str
    description: str
    compute_curves: Callable[[pd.DataFrame, Benchmark], pd.DataFrame]
    normalized_column: str
    normalized_label: str
    dataset_column: str
    dataset_label: Callable[[Benchmark, str], str] | None = None
    theoretical_max_column: str | None = None
    y_max: float | None = None
    dataset_y_to_max: bool = False
    notes: tuple[tuple[str, str], ...] = ()
    show_gap: bool = False


def compute_metric_curves(metric: CurveMetric, results: pd.DataFrame, benchmark: Benchmark) -> pd.DataFrame:
    """Return the curves of ``metric`` for ``results``, with the theoretical maximum and the nAUC.

    The method "Theoretical maximum" gets its curves first, so it also gets an nAUC.
    """
    curves = add_theoretical_max_method(metric, metric.compute_curves(results, benchmark))
    return add_nauc(curves, metric.normalized_column, metric.theoretical_max_column)


def add_theoretical_max_method(metric: CurveMetric, curves: pd.DataFrame) -> pd.DataFrame:
    """Return ``curves`` with the curves of the method "Theoretical maximum" added.

    The new method gets one run for each run of the first method, with
    ``theoretical_max_column`` as its value. That column is the same for all methods. Thus
    the new method has the same runs as the real methods, and each summary treats it like
    them. If the metric has no ``theoretical_max_column``, return ``curves`` unchanged.
    """
    if metric.theoretical_max_column is None:
        return curves
    first_method = curves[curves["method"] == curves["method"].min()]
    bound = first_method[metric.theoretical_max_column]
    theoretical_max = first_method.assign(
        method=THEORETICAL_MAX, **{metric.normalized_column: bound, metric.dataset_column: bound}
    )
    return pd.concat([curves, theoretical_max], ignore_index=True)


def add_nauc(curves: pd.DataFrame, column: str, max_column: str | None = None) -> pd.DataFrame:
    """Return ``curves`` with ``NAUC_COLUMN``, the normalized area under ``column``.

    The nAUC at iteration ``t`` of a run is the area under the step curve of ``column``,
    divided by the area under ``max_column``. Both areas go from iteration 1 to ``t``.
    ``max_column`` is the most that a run can have at each of these iterations. Without a
    ``max_column``, that most is 1 at each iteration. Then the nAUC is the mean of
    ``column`` over iterations 1 to ``t``.
    ``column`` goes from 0 to at most ``max_column``, so the nAUC goes from 0 to 1. A run
    that finds good values early gets a higher nAUC than a run that finds them late.
    """
    curves = curves.sort_values([*RUN_KEY, "iterations_done"])
    runs = curves.groupby(RUN_KEY)
    area = runs[column].cumsum()
    max_area = runs.cumcount() + 1 if max_column is None else runs[max_column].cumsum()
    return curves.assign(**{NAUC_COLUMN: area / max_area})


def to_gap(values: pd.Series) -> pd.Series:
    """Return the gap to the best value, ``1 - values``, of values on a scale from 0 to 1."""
    return 1 - values


def summary_to_gap(summary: pd.DataFrame) -> pd.DataFrame:
    """Return the summary of the gap ``1 - value``, from a summary of the value from ``aggregate``.

    The center and the two edges of the band of ``1 - value`` are 1 minus those of the
    value. The gap changes the order, so the lower edge becomes the upper edge.
    """
    return summary.assign(
        center=to_gap(summary["center"]), lower=to_gap(summary["upper"]), upper=to_gap(summary["lower"])
    )
