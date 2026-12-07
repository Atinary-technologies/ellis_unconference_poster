import pandas as pd
import pytest

from bo_metrics import best_seen
from bo_metrics.data import Benchmark
from tests.conftest import curve_values, make_runs

DATASETS = pd.DataFrame(
    {
        "goal": ["max", "min"],
        "best_value": [10.0, 0.0],
        "worst_value": [0.0, 20.0],
    },
    index=pd.Index(["up", "down"], name="dataset_id"),
)


def test_best_seen_follows_the_goal_of_each_dataset() -> None:
    results = make_runs(
        {
            ("gp-bo", "up", 1, 0): [2.0, 1.0, 5.0, 4.0],
            ("gp-bo", "down", 1, 0): [15.0, 18.0, 5.0, 10.0],
        },
        "value",
    )
    curves = best_seen.compute_best_seen_curves(results, DATASETS)

    assert curve_values(curves, "best_seen", dataset_id="up") == [2.0, 2.0, 5.0, 5.0]
    assert curve_values(curves, "best_seen", dataset_id="down") == [15.0, 15.0, 5.0, 5.0]
    assert curve_values(curves, "normalized_best_seen", dataset_id="up") == [0.2, 0.2, 0.5, 0.5]
    assert curve_values(curves, "normalized_best_seen", dataset_id="down") == [0.25, 0.25, 0.75, 0.75]


@pytest.mark.parametrize(
    "values",
    [
        [1.0, 9.0, 2.0, 3.0, 4.0, 5.0],
        [9.0, 2.0, 1.0, 5.0, 3.0, 4.0],
    ],
)
def test_a_batch_is_one_point_whatever_the_order_of_its_evaluations(values: list[float]) -> None:
    # Batch size 3: two iterations of three evaluations, in two orders.
    curves = best_seen.compute_best_seen_curves(make_runs({("gp-bo", "up", 3, 0): values}, "value"), DATASETS)
    assert curve_values(curves, "iterations_done", dataset_id="up") == [1, 2]
    assert curve_values(curves, "best_seen", dataset_id="up") == [9.0, 9.0]


def test_best_seen_keeps_runs_apart() -> None:
    results = make_runs(
        {
            ("gp-bo", "up", 1, 0): [9.0, 1.0],
            ("gp-bo", "up", 1, 1): [1.0, 2.0],
            ("random", "up", 1, 0): [3.0, 1.0],
        },
        "value",
    )
    curves = best_seen.compute_best_seen_curves(results, DATASETS)

    assert curve_values(curves, "best_seen", method="gp-bo", seed=1) == [1.0, 2.0]
    assert curve_values(curves, "best_seen", method="random", seed=0) == [3.0, 3.0]


def test_real_best_seen_stays_between_worst_and_best(benchmark: Benchmark) -> None:
    curves = best_seen.compute_best_seen_curves(benchmark.results, benchmark.datasets)
    assert curves["normalized_best_seen"].between(0, 1).all()
