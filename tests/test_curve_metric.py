import pandas as pd
import pytest

from bo_metrics import best_seen, curve_metric, top_5_percent
from bo_metrics.data import Benchmark
from bo_metrics.styles import THEORETICAL_MAX
from tests.conftest import curve_values, make_runs

DATASETS = pd.DataFrame(
    {"goal": ["max"], "best_value": [10.0], "worst_value": [0.0]},
    index=pd.Index(["up"], name="dataset_id"),
)


def test_nauc_is_the_running_mean_of_the_normalized_curve() -> None:
    curves = best_seen.compute_best_seen_curves(
        make_runs({("gp-bo", "up", 1, 0): [2.0, 0.0, 6.0, 10.0]}, "value"), DATASETS
    )
    curves = curve_metric.add_nauc(curves, "normalized_best_seen")
    # Normalized best seen: 0.2, 0.2, 0.6, 1.0.
    assert curve_values(curves, "nauc") == pytest.approx([0.2, 0.2, 1.0 / 3, 0.5])


def test_nauc_restarts_for_each_run() -> None:
    curves = best_seen.compute_best_seen_curves(
        make_runs(
            {
                ("gp-bo", "up", 1, 0): [10.0, 10.0],
                ("gp-bo", "up", 1, 1): [0.0, 10.0],
                ("random", "up", 1, 0): [0.0, 0.0],
            },
            "value",
        ),
        DATASETS,
    )
    curves = curve_metric.add_nauc(curves, "normalized_best_seen")
    assert curve_values(curves, "nauc", method="gp-bo", seed=0) == [1.0, 1.0]
    assert curve_values(curves, "nauc", method="gp-bo", seed=1) == [0.0, 0.5]
    assert curve_values(curves, "nauc", method="random") == [0.0, 0.0]


def test_nauc_divides_by_the_area_under_the_theoretical_maximum() -> None:
    # 40 rows, so the top 5% is rows 0 and 1, and the bound is 1/2, 1, 1 for batch size 1.
    values = {"up": pd.Series(range(40, 0, -1), dtype=float)}
    datasets = pd.DataFrame({"goal": ["max"]}, index=pd.Index(["up"], name="dataset_id"))
    curves = top_5_percent.compute_top_share_curves(
        make_runs({("gp-bo", "up", 1, 0): [5, 0, 1], ("oracle", "up", 1, 0): [0, 1, 2]}, "row_id"), datasets, values
    )
    metric = top_5_percent.METRIC
    curves = curve_metric.add_nauc(
        curve_metric.add_theoretical_max_method(metric, curves), metric.normalized_column, metric.theoretical_max_column
    )
    # gp-bo shares: 0, 1/2, 1. Areas: 0, 1/2, 3/2 over the bound's areas 1/2, 3/2, 5/2.
    assert curve_values(curves, "nauc", method="gp-bo") == pytest.approx([0.0, 1.0 / 3, 0.6])
    assert curve_values(curves, "nauc", method="oracle") == pytest.approx([1.0, 1.0, 1.0])
    assert curve_values(curves, "nauc", method=THEORETICAL_MAX) == pytest.approx([1.0, 1.0, 1.0])


def test_metric_curves_have_the_theoretical_maximum_and_the_nauc(benchmark: Benchmark) -> None:
    results = benchmark.results[
        (benchmark.results["dataset_id"] == "olympus_suzuki") & (benchmark.results["results_name"] == "initial_design")
    ]
    curves = curve_metric.compute_metric_curves(top_5_percent.METRIC, results, benchmark)

    assert THEORETICAL_MAX in set(curves["method"])
    assert curves[curve_metric.NAUC_COLUMN].between(0, 1).all()
    # The theoretical maximum is always at the bound, so its nAUC is 1.
    assert (curves.loc[curves["method"] == THEORETICAL_MAX, curve_metric.NAUC_COLUMN] == 1).all()
