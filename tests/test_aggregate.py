from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from bo_metrics import aggregate

# Dataset "up" has seeds 0 and 1 with 0.0 and 1.0, so its mean is 0.5. Dataset "down" has
# 1.0 two times, so its mean is 1.0.
TWO_DATASET_CURVES = pd.DataFrame(
    {
        "method": "gp-bo",
        "batch_size": 1,
        "iterations_done": 1,
        "dataset_id": ["up", "up", "down", "down"],
        "seed": [0, 1, 0, 1],
        "score": [0.0, 1.0, 1.0, 1.0],
    }
)
# "up" has a spread over its 4 seeds, and all the seeds of "down" have the same score.
FOUR_SEED_CURVES = pd.DataFrame(
    {
        "method": "gp-bo",
        "batch_size": 1,
        "iterations_done": 1,
        "dataset_id": ["up"] * 4 + ["down"] * 4,
        "seed": [0, 1, 2, 3] * 2,
        "score": [0.0, 0.2, 0.6, 1.0, 0.5, 0.5, 0.5, 0.5],
    }
)
ALL_SUMMARIES = [
    aggregate.summarize_across_seeds,
    aggregate.summarize_across_datasets,
    aggregate.bootstrap_mean_over_datasets,
]


def test_the_mean_over_seeds_gives_one_value_per_dataset() -> None:
    means = aggregate.mean_over_seeds(TWO_DATASET_CURVES, "score").set_index("dataset_id")
    assert means["score"].to_dict() == {"down": 1.0, "up": 0.5}


def test_summary_across_datasets_counts_each_dataset_one_time() -> None:
    # The median of the two dataset means is 0.75: seed 1 of "up" counts only through
    # the mean of its dataset.
    summary = aggregate.summarize_across_datasets(TWO_DATASET_CURVES, "score")

    assert summary["center"].tolist() == [0.75]
    assert summary["value_count"].tolist() == [2]
    # The IQR of two values goes from a quarter to three quarters of the way between them.
    assert summary[["lower", "upper"]].iloc[0].tolist() == pytest.approx([0.625, 0.875])


def test_bootstrap_gives_the_mean_over_datasets_and_its_interval() -> None:
    # The mean of the dataset means is 0.75. A resample of "up" selects two of its seeds,
    # so its mean is 0, 0.5 or 1, and the mean over datasets is 0.5, 0.75 or 1. Each of 0.5
    # and 1 has a chance of 1/4, so the 95% interval goes from 0.5 to 1.
    summary = aggregate.bootstrap_mean_over_datasets(TWO_DATASET_CURVES, "score")

    assert summary[["center", "lower", "upper", "value_count"]].iloc[0].tolist() == [0.75, 0.5, 1.0, 2]


def test_bootstrap_keeps_a_method_below_a_method_that_is_always_higher() -> None:
    # Each resample selects the same seeds for all methods, so "random", which is below
    # "gp-bo" on each run, stays below it at each edge of the interval.
    rng = np.random.default_rng(1)
    gp = TWO_DATASET_CURVES.assign(score=rng.random(4))
    curves = pd.concat([gp, gp.assign(method="random", score=gp["score"] - 0.01)])
    summary = aggregate.bootstrap_mean_over_datasets(curves, "score").set_index("method")

    for column in ["center", "lower", "upper"]:
        assert summary.loc["random", column] < summary.loc["gp-bo", column]


@pytest.mark.parametrize("summarize", ALL_SUMMARIES)
def test_summaries_stop_when_a_method_misses_a_run(summarize: Callable[[pd.DataFrame, str], pd.DataFrame]) -> None:
    # "random" has no run on "down" with seed 1, so its means would use other runs.
    curves = pd.DataFrame(
        {
            "method": ["gp-bo"] * 4 + ["random"] * 3,
            "batch_size": 1,
            "iterations_done": 1,
            "dataset_id": ["up", "up", "down", "down", "up", "up", "down"],
            "seed": [0, 1, 0, 1, 0, 1, 0],
            "score": 1.0,
        }
    )
    with pytest.raises(ValueError, match="runs are missing"):
        summarize(curves, "score")


@pytest.mark.parametrize("summarize", ALL_SUMMARIES)
def test_summaries_stop_when_the_runs_have_different_iterations(
    summarize: Callable[[pd.DataFrame, str], pd.DataFrame],
) -> None:
    # The runs on "down" stop after iteration 1, so a summary over datasets at iteration 2
    # would use one dataset only.
    curves = TWO_DATASET_CURVES.assign(iterations_done=1)
    longer = TWO_DATASET_CURVES[TWO_DATASET_CURVES["dataset_id"] == "up"].assign(iterations_done=2)
    with pytest.raises(ValueError, match="same iterations"):
        summarize(pd.concat([curves, longer]), "score")


def test_seed_iqr_is_the_width_of_the_iqr_over_the_seeds_of_each_dataset() -> None:
    widths = aggregate.seed_iqr(FOUR_SEED_CURVES, "score").set_index("dataset_id")
    # With linear interpolation, the 25th percentile of "up" is 0.15 and the 75th is 0.7.
    assert widths.loc["up", "center"] == pytest.approx(0.55)
    assert widths.loc["down", "center"] == 0.0
    assert widths["value_count"].tolist() == [4, 4]
    assert "lower" not in widths


def test_seed_iqr_across_datasets_is_its_median_and_iqr_over_datasets() -> None:
    summary = aggregate.summarize_seed_iqr_across_datasets(FOUR_SEED_CURVES, "score")
    # Two widths, 0 and 0.55: the IQR goes from a quarter to three quarters of the way between them.
    assert summary[["center", "lower", "upper"]].iloc[0].tolist() == pytest.approx([0.275, 0.1375, 0.4125])
    assert summary["value_count"].tolist() == [2]


def test_bootstrap_of_the_seed_iqr_gives_its_mean_over_datasets() -> None:
    summary = aggregate.bootstrap_mean_over_datasets(
        FOUR_SEED_CURVES, "score", seed_statistic=aggregate.interquartile_range
    ).iloc[0]
    assert summary["center"] == pytest.approx(0.275)
    # "down" has a width of 0 in each resample, and a width of "up" is at most 1, the range of its scores.
    assert 0.0 <= summary["lower"] <= summary["center"] <= summary["upper"] <= 0.5
