import pandas as pd
import pytest

from bo_metrics import aggregate, top_5_percent
from bo_metrics.data import Benchmark
from tests.conftest import curve_values, make_runs

DATASETS = pd.DataFrame(
    {"goal": ["max", "min"]},
    index=pd.Index(["up", "down"], name="dataset_id"),
)
# 40 rows each, so the top 5% is 2 rows. Rows 0 and 1 are the best two.
OBJECTIVE_VALUES = {
    "up": pd.Series([100.0, 90.0, *range(38)]).rename_axis("row_id"),
    "down": pd.Series([-100.0, -90.0, *range(38)]).rename_axis("row_id"),
}


def compute_curves(runs: dict) -> pd.DataFrame:
    return top_5_percent.compute_top_share_curves(make_runs(runs, "row_id"), DATASETS, OBJECTIVE_VALUES)


@pytest.mark.parametrize(
    ("values", "goal", "expected_row_ids"),
    [
        (OBJECTIVE_VALUES["up"], "max", [0, 1]),
        (OBJECTIVE_VALUES["down"], "min", [0, 1]),
        # The top 5% of 40 rows is 2 rows, but rows 0, 1 and 2 tie, so all three are in.
        (pd.Series([5.0, 5.0, 5.0, *range(-37, 0)]), "max", [0, 1, 2]),
    ],
)
def test_top_rows_follow_the_goal_and_keep_ties(values: pd.Series, goal: str, expected_row_ids: list[int]) -> None:
    assert list(top_5_percent.find_top_row_ids(values, goal)) == expected_row_ids


def test_a_batch_is_one_point() -> None:
    # Batch size 3: row 0 is in the first batch and row 1 in the second.
    curves = compute_curves({("gp-bo", "up", 3, 0): [5, 0, 6, 1, 7, 8]})
    assert curve_values(curves, "top_share") == [0.5, 1.0]


def test_share_counts_the_top_rows_found_in_each_run() -> None:
    curves = compute_curves(
        {
            ("gp-bo", "up", 1, 0): [5, 1, 6, 0],
            ("gp-bo", "down", 1, 0): [0, 5, 6, 7],
            ("random", "up", 1, 0): [5, 6, 7, 8],
        }
    )

    assert curve_values(curves, "top_share", method="gp-bo", dataset_id="up") == [0.0, 0.5, 0.5, 1.0]
    assert curve_values(curves, "top_share", method="gp-bo", dataset_id="down") == [0.5, 0.5, 0.5, 0.5]
    assert curve_values(curves, "top_share", method="random") == [0.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("batch_size", "row_ids", "expected"),
    [
        # "up" has two top rows. One evaluation can find one of them, two can find both.
        (1, [5, 6, 7, 8], [0.5, 1.0, 1.0, 1.0]),
        (3, [5, 6, 7, 8, 9, 10], [1.0, 1.0]),
    ],
)
def test_max_share_counts_one_top_row_per_evaluation(
    batch_size: int, row_ids: list[int], expected: list[float]
) -> None:
    curves = compute_curves({("gp-bo", "up", batch_size, 0): row_ids})
    assert curve_values(curves, "max_top_share") == expected


def test_real_share_stays_between_0_and_the_theoretical_maximum(benchmark: Benchmark) -> None:
    curves = top_5_percent.compute_top_share_curves(benchmark.results, benchmark.datasets, benchmark.objective_values)
    assert curves["top_share"].between(0, 1).all()
    assert (curves["top_share"] <= curves["max_top_share"]).all()


def test_across_datasets_each_quartile_stays_at_or_below_the_theoretical_maximum(benchmark: Benchmark) -> None:
    # Each method's dataset mean is at most its dataset's maximum, so each sorted value,
    # and each quartile, is at most the maximum's sorted value and quartile.
    results = benchmark.results[benchmark.results["results_name"] == "full_coverage_seeded"]
    curves = top_5_percent.compute_top_share_curves(results, benchmark.datasets, benchmark.objective_values)
    shares = aggregate.summarize_across_datasets(curves, "top_share")
    maxima = aggregate.summarize_across_datasets(curves, "max_top_share")
    merged = shares.merge(maxima, on=aggregate.GROUP, suffixes=("", "_max"))
    for quartile in ["center", "lower", "upper"]:
        assert (merged[quartile] <= merged[f"{quartile}_max"] + 1e-12).all()
