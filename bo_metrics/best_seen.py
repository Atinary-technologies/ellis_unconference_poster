"""Best seen: the best objective value that a run found up to each iteration.

``normalized_best_seen`` gives this value on a scale from 0 (the worst value in the
dataset) to 1 (the best value in the dataset). Thus the datasets can be compared. The
dashboard shows the gap to the best value, ``1 - normalized_best_seen``, on a log axis.
"""

from __future__ import annotations

import pandas as pd

from bo_metrics import curve_metric
from bo_metrics.data import ITERATION_KEY, RUN_KEY

METRIC_NAME = "best_seen"


def compute_best_seen_curves(results: pd.DataFrame, datasets: pd.DataFrame) -> pd.DataFrame:
    """Return the best value seen after each iteration of each run.

    The evaluations of one iteration are one batch, and a batch has no order. So the
    curve has one point per iteration, after the whole batch.

    Args:
        results: Evaluations, as ``load_benchmark`` gives them, or a ``select`` of them.
        datasets: ``datasets.csv``, indexed by ``dataset_id``.

    Returns:
        One row per iteration, with the columns of ``RUN_KEY`` and:

        - ``iterations_done``: the number of iterations done, from 1 to
          ``budget / batch_size``. It is the ``iteration`` of the results plus 1.
        - ``best_seen``: the best value of the run up to the end of this iteration,
          in the units of the dataset. The best is the maximum or the minimum, as
          the dataset's ``goal`` says.
        - ``normalized_best_seen``: ``best_seen`` on a scale from 0 (the worst
          value in the dataset) to 1 (the best value in the dataset). Thus datasets
          with different units can be compared and averaged.
    """
    # A minimization becomes a maximization of -value, so one max serves both goals.
    sign = datasets["goal"].map({"max": 1.0, "min": -1.0})
    signed = results.assign(signed_value=results["value"] * results["dataset_id"].map(sign))
    batch_best = signed.groupby(ITERATION_KEY, as_index=False)["signed_value"].max()
    # groupby sorted the rows by run, then by iteration, so cummax runs over the iterations in order.
    signed_best_seen = batch_best.groupby(RUN_KEY)["signed_value"].cummax()

    curves = batch_best[RUN_KEY].assign(iterations_done=batch_best["iteration"] + 1)
    curves["best_seen"] = signed_best_seen * curves["dataset_id"].map(sign)
    best = curves["dataset_id"].map(datasets["best_value"])
    worst = curves["dataset_id"].map(datasets["worst_value"])
    curves["normalized_best_seen"] = (curves["best_seen"] - worst) / (best - worst)
    return curves


METRIC = curve_metric.CurveMetric(
    name=METRIC_NAME,
    title="Best seen",
    description="The best objective value that a run found up to each iteration.",
    notes=(),
    compute_curves=lambda results, benchmark: compute_best_seen_curves(results, benchmark.datasets),
    normalized_column="normalized_best_seen",
    normalized_label="1 − normalized best seen (↓)\n(0 = best, 1 = worst in dataset)",
    dataset_column="best_seen",
    show_gap=True,
)
