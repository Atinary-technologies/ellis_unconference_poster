"""Summarize a per-run curve over seeds or over datasets.

A curve is a table with one row per iteration of each run: the columns of
``RUN_KEY``, ``iterations_done``, and one or more value columns. Each function below
returns one row per method, batch size and ``iterations_done``, with these columns:

- ``center``: the line of the chart. A median, or for the bootstrap, a mean.
- ``lower`` and ``upper``: the edges of the band. The 25th and 75th percentiles (the
  interquartile range, IQR), or for the bootstrap, the edges of its interval.
- ``value_count``: the number of values that the row summarizes. For the bootstrap,
  the number of seeds of each dataset.

The percentiles use linear interpolation between the two nearest values, the default
of pandas and numpy. For example, the 25th percentile of 7 values is halfway between
the 2nd and the 3rd smallest.

The median and the IQR do not assume a normal distribution, and one bad seed or one
hard dataset moves them little. The IQR always stays between the smallest and the largest
value, so it stays on the scale of the value. A mean ± std band can go past these values.

A summary over datasets or over seeds is fair only if each method has the same runs.
So each function first calls ``check_same_runs``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from bo_metrics.data import RUN_KEY

GROUP = ["method", "batch_size", "iterations_done"]
BOOTSTRAP_RESAMPLE_COUNT = 2000
BOOTSTRAP_CONFIDENCE = 0.95
# A fixed seed of the random generator, so the same results always give the same figures.
BOOTSTRAP_RANDOM_SEED = 0


def check_same_runs(curves: pd.DataFrame) -> None:
    """Raise ValueError if, at one batch size, the methods do not have the same runs.

    The methods have the same runs if each method has a run on each dataset with each seed
    of that dataset. All these runs must also have the same iterations. Then the summaries of
    all methods use the same runs, and seed ``s`` of one method compares with seed ``s`` of
    another. Each summary over datasets also uses all datasets at each iteration.
    """
    iterations_per_run = curves.groupby(RUN_KEY)["iterations_done"].agg(lambda iterations: tuple(sorted(iterations)))
    for batch_size, batch_size_iterations in iterations_per_run.groupby("batch_size"):
        if batch_size_iterations.nunique() > 1:
            first_run = batch_size_iterations.index[0]
            other_run = batch_size_iterations.index[batch_size_iterations != batch_size_iterations.iloc[0]][0]
            msg = (
                f"At batch size {batch_size}, the runs do not all have the same iterations, for example "
                f"{first_run} and {other_run}."
            )
            raise ValueError(msg)
    runs = curves[RUN_KEY].drop_duplicates()
    for batch_size, batch_size_runs in runs.groupby("batch_size"):
        methods = sorted(batch_size_runs["method"].unique())
        expected = pd.MultiIndex.from_tuples(
            [
                (method, dataset_id, seed)
                for dataset_id, dataset_runs in batch_size_runs.groupby("dataset_id")
                for seed in sorted(dataset_runs["seed"].unique())
                for method in methods
            ],
            names=["method", "dataset_id", "seed"],
        )
        missing = expected.difference(pd.MultiIndex.from_frame(batch_size_runs[["method", "dataset_id", "seed"]]))
        if len(missing):
            msg = (
                f"At batch size {batch_size}, {len(missing)} (method, dataset, seed) runs are "
                f"missing, for example {missing[0]}. The summaries need each method to have the "
                "same runs. Select the methods, datasets or batch sizes that are complete."
            )
            raise ValueError(msg)


def summarize_across_seeds(curves: pd.DataFrame, value_column: str) -> pd.DataFrame:
    """Summarize ``value_column`` over the seeds of each method on each dataset.

    Returns one row per method, dataset, batch size and ``iterations_done``.
    """
    check_same_runs(curves)
    return _summarize(curves, value_column, by=["dataset_id", *GROUP])


def mean_over_seeds(curves: pd.DataFrame, value_column: str) -> pd.DataFrame:
    """Give the mean of ``value_column`` over the seeds of each method on each dataset.

    Returns one row per method, dataset, batch size and ``iterations_done``, with
    ``value_column``. ``summarize_across_datasets`` summarizes these means, and the nAUC
    box plots over datasets show them.
    """
    check_same_runs(curves)
    return curves.groupby(["dataset_id", *GROUP], as_index=False)[value_column].mean()


def summarize_across_datasets(curves: pd.DataFrame, value_column: str) -> pd.DataFrame:
    """Summarize ``value_column`` over datasets, after a mean over the seeds of each dataset.

    Each dataset counts one time, so the spread shows how the datasets differ. Use a
    value that has the same scale on all datasets, for example a normalized one.
    """
    return _summarize(mean_over_seeds(curves, value_column), value_column, by=GROUP)


def interquartile_range(values: np.ndarray, axis: int) -> np.ndarray:
    """Return the width of the IQR of ``values`` along ``axis``: the 75th minus the 25th percentile."""
    lower, upper = np.quantile(values, [0.25, 0.75], axis=axis)
    return upper - lower


def seed_iqr(curves: pd.DataFrame, value_column: str) -> pd.DataFrame:
    """Give the width of the IQR of ``value_column`` over the seeds of each method on each dataset.

    It measures how consistent a method is over seeds: 0 when the 25th and the 75th
    percentile are equal. It does not depend on the number of seeds, unlike the width of
    an interval of the mean.

    Returns one row per method, dataset, batch size and ``iterations_done``, with
    ``center`` (the width) and ``value_count`` (the number of seeds). There is no band.
    """
    check_same_runs(curves)
    values = curves.groupby(["dataset_id", *GROUP])[value_column]
    return pd.DataFrame(
        {
            "center": values.quantile(0.75, interpolation="linear") - values.quantile(0.25, interpolation="linear"),
            "value_count": values.size(),
        }
    ).reset_index()


def summarize_seed_iqr_across_datasets(curves: pd.DataFrame, value_column: str) -> pd.DataFrame:
    """Summarize ``seed_iqr`` over datasets: its median and IQR over datasets.

    Each dataset counts one time, as in ``summarize_across_datasets``.
    """
    widths = seed_iqr(curves, value_column)
    return _summarize(widths.rename(columns={"center": value_column}), value_column, by=GROUP)


def bootstrap_mean_over_datasets(
    curves: pd.DataFrame,
    value_column: str,
    resample_count: int = BOOTSTRAP_RESAMPLE_COUNT,
    confidence: float = BOOTSTRAP_CONFIDENCE,
    random_seed: int = BOOTSTRAP_RANDOM_SEED,
    seed_statistic: Callable[[np.ndarray, int], np.ndarray] = np.mean,
) -> pd.DataFrame:
    """Give the mean over datasets of ``value_column``, and a bootstrap interval of it.

    The mean over datasets is the mean of the dataset means over seeds, so each dataset
    counts one time. The interval shows how much this mean changes with other runs of
    the same datasets. It is a stratified percentile bootstrap:

    1. In each dataset, select as many seeds as it has, at random and with replacement.
    2. Compute the mean over datasets of the selected runs.
    3. Do steps 1 and 2 ``resample_count`` times. ``lower`` and ``upper`` are the
       percentiles that hold the middle ``confidence`` share of these means.

    Step 1 selects seeds in each dataset separately, so the seed numbers have no effect.
    Seed ``s`` of one dataset has no relation with seed ``s`` of another. Each resample
    selects the same seeds for all methods and all iterations. Thus the methods are
    compared on the same runs, and a method that is always below another method stays
    below it in each resample.

    ``seed_statistic(values, axis)`` replaces the mean over the seeds of each dataset, in
    the center and in step 2. For example, ``interquartile_range`` gives the mean over
    datasets of ``seed_iqr``, and an interval of it.
    """
    check_same_runs(curves)
    rng = np.random.default_rng(random_seed)
    tail = (1 - confidence) / 2
    parts = []
    for batch_size, batch_size_curves in curves.groupby("batch_size"):
        dataset_ids = sorted(batch_size_curves["dataset_id"].unique())
        seeds_by_dataset = {
            dataset_id: sorted(dataset_curves["seed"].unique())
            for dataset_id, dataset_curves in batch_size_curves.groupby("dataset_id")
        }
        iterations = sorted(batch_size_curves["iterations_done"].unique())
        # Draw the resamples one time, so that all methods use the same seeds.
        seed_picks_by_dataset = {
            dataset_id: rng.integers(
                0, len(seeds_by_dataset[dataset_id]), size=(resample_count, len(seeds_by_dataset[dataset_id]))
            )
            for dataset_id in dataset_ids
        }
        for method, method_curves in batch_size_curves.groupby("method"):
            # One row per run, one column per iteration, so a resample selects whole curves.
            table = method_curves.pivot_table(
                index=["dataset_id", "seed"], columns="iterations_done", values=value_column
            )
            runs_by_dataset = {
                dataset_id: table.loc[dataset_id]
                .reindex(index=seeds_by_dataset[dataset_id], columns=iterations)
                .to_numpy()
                for dataset_id in dataset_ids
            }
            resampled_means = np.mean(
                [
                    seed_statistic(runs_by_dataset[dataset_id][seed_picks_by_dataset[dataset_id]], axis=1)
                    for dataset_id in dataset_ids
                ],
                axis=0,
            )
            center = np.mean(
                [seed_statistic(runs_by_dataset[dataset_id], axis=0) for dataset_id in dataset_ids], axis=0
            )
            parts.append(
                pd.DataFrame(
                    {
                        "method": method,
                        "batch_size": batch_size,
                        "iterations_done": iterations,
                        "center": center,
                        "lower": np.quantile(resampled_means, tail, axis=0),
                        "upper": np.quantile(resampled_means, 1 - tail, axis=0),
                        "value_count": min(len(seeds) for seeds in seeds_by_dataset.values()),
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


def _summarize(table: pd.DataFrame, value_column: str, by: list[str]) -> pd.DataFrame:
    values = table.groupby(by)[value_column]
    return pd.DataFrame(
        {
            "center": values.median(),
            "lower": values.quantile(0.25, interpolation="linear"),
            "upper": values.quantile(0.75, interpolation="linear"),
            "value_count": values.size(),
        }
    ).reset_index()
