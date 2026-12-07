"""Top 5%: the share of a dataset's top-5% rows that a run found up to each iteration.

The top-5% rows of a dataset are its ``ceil(0.05 * row_count)`` best rows. Each row with
the same value as the last of these rows is also in the set. Thus two equal rows are
always both in the set or both out of it, and the set can be a little larger than 5%.

A run selects one row per evaluation, so it cannot find more top rows than it evaluated.
The method "Theoretical maximum" shows this bound (``max_top_share``). On a dataset with
more top rows than the budget of 90 evaluations, the bound stays below 1. Each method's
share is at most the bound on each dataset. Thus each quartile over datasets of a method
is also at most the same quartile of the bound.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from bo_metrics import curve_metric
from bo_metrics.data import ITERATION_KEY, RUN_KEY, Benchmark

METRIC_NAME = "top_5_percent"
TOP_FRACTION = 0.05
NORMALIZED_LABEL = "Share of the top-5% rows found (↑)\n(0 = none, 1 = all)"


def find_top_row_ids(values: pd.Series, goal: str, fraction: float = TOP_FRACTION) -> pd.Index:
    """Return the ``row_id`` of each row in the top ``fraction`` of a dataset.

    Args:
        values: The objective value of each row, indexed by ``row_id``.
        goal: ``"max"`` or ``"min"``.
        fraction: The share of the rows to keep, before ties.
    """
    kept_count = math.ceil(fraction * len(values))
    signed = values if goal == "max" else -values
    threshold = signed.nlargest(kept_count).iloc[-1]
    return values.index[signed >= threshold]


def compute_top_share_curves(
    results: pd.DataFrame,
    datasets: pd.DataFrame,
    objective_values: dict[str, pd.Series],
    fraction: float = TOP_FRACTION,
) -> pd.DataFrame:
    """Return the share of the top rows that each run found up to each iteration.

    The evaluations of one iteration are one batch, and a batch has no order. So the
    curve has one point per iteration, after the whole batch.

    Args:
        results: Evaluations, as ``load_benchmark`` gives them, or a ``select`` of them.
        datasets: ``datasets.csv``, indexed by ``dataset_id``.
        objective_values: ``Benchmark.objective_values``.
        fraction: The share of the rows of a dataset that ``find_top_row_ids`` keeps.

    Returns:
        One row per iteration, with the columns of ``RUN_KEY`` and:

        - ``iterations_done``: the number of iterations done, from 1 to
          ``budget / batch_size``. It is the ``iteration`` of the results plus 1.
        - ``top_found_count``: the number of top rows that the run selected up to the
          end of this iteration.
        - ``top_count``: the number of top rows in the dataset.
        - ``top_share``: ``top_found_count / top_count``, from 0 to 1.
        - ``max_top_share``: the largest ``top_share`` that any method can have here, with
          one top row per evaluation: ``min(iterations_done * batch_size, top_count) /
          top_count``.
    """
    top_row_ids = {
        dataset_id: find_top_row_ids(objective_values[dataset_id], datasets.loc[dataset_id, "goal"], fraction)
        for dataset_id in results["dataset_id"].unique()
    }
    top_keys = pd.MultiIndex.from_tuples(
        [(dataset_id, row_id) for dataset_id, row_ids in top_row_ids.items() for row_id in row_ids]
    )
    is_top = pd.MultiIndex.from_frame(results[["dataset_id", "row_id"]]).isin(top_keys)
    batch_top_count = results.assign(is_top=is_top).groupby(ITERATION_KEY, as_index=False)["is_top"].sum()

    curves = batch_top_count[RUN_KEY].assign(iterations_done=batch_top_count["iteration"] + 1)
    # groupby sorted the rows by run, then by iteration, so cumsum runs over the iterations
    # in order. The loader checks that a run never selects a row two times, so the running
    # count counts distinct top rows.
    curves["top_found_count"] = batch_top_count.groupby(RUN_KEY)["is_top"].cumsum()
    curves["top_count"] = curves["dataset_id"].map({d: len(ids) for d, ids in top_row_ids.items()})
    curves["top_share"] = curves["top_found_count"] / curves["top_count"]
    evaluation_count = curves["iterations_done"] * curves["batch_size"]
    curves["max_top_share"] = np.minimum(evaluation_count, curves["top_count"]) / curves["top_count"]
    return curves


def _count_top_rows(benchmark: Benchmark, dataset_id: str) -> int:
    goal = benchmark.datasets.loc[dataset_id, "goal"]
    return len(find_top_row_ids(benchmark.objective_values[dataset_id], goal))


METRIC = curve_metric.CurveMetric(
    name=METRIC_NAME,
    title="Top-5% rows found",
    description="The share of the dataset's top-5% rows that a run found up to each iteration.",
    notes=(
        (
            "Scale",
            "0 = none found, 1 = all found. Ties can make the set a little larger than 5%.",
        ),
        (
            "Theoretical maximum",
            "the largest share a run can reach, i.e., when each evaluation contains one top-5% row.",
        ),
    ),
    compute_curves=lambda results, benchmark: compute_top_share_curves(
        results, benchmark.datasets, benchmark.objective_values
    ),
    normalized_column="top_share",
    normalized_label=NORMALIZED_LABEL,
    dataset_column="top_share",
    dataset_label=lambda benchmark, dataset_id: (
        f"Share of the top-5% rows found (↑)\n({_count_top_rows(benchmark, dataset_id)} rows)"
    ),
    theoretical_max_column="max_top_share",
    y_max=1.0,
    dataset_y_to_max=True,
)
