import dataclasses

import pandas as pd
import pytest

from bo_metrics import dashboard
from bo_metrics.data import Benchmark, load_benchmark, select


def make_runs(runs: dict[tuple[str, str, int, int], list], column: str) -> pd.DataFrame:
    """Return evaluations for runs keyed by (method, dataset_id, batch_size, seed).

    Each run gets its list in ``column``, one evaluation per item, ``batch_size`` items
    per iteration. The rows are shuffled, so a metric cannot rely on their order.
    """
    rows = [
        {
            "method": m,
            "dataset_id": d,
            "batch_size": b,
            "seed": s,
            "iteration": i // b,
            "batch": i % b,
            "evaluation": i + 1,
            column: item,
        }
        for (m, d, b, s), items in runs.items()
        for i, item in enumerate(items)
    ]
    return pd.DataFrame(rows).sample(frac=1, random_state=0)


def curve_values(curves: pd.DataFrame, column: str, **key) -> list:
    """Return ``column`` of the curve rows that match ``key``, in iteration order."""
    mask = pd.Series(True, index=curves.index)
    for key_column, value in key.items():
        mask &= curves[key_column] == value
    return curves[mask].sort_values("iterations_done")[column].tolist()


@pytest.fixture(scope="session")
def benchmark() -> Benchmark:
    return load_benchmark()


# Two datasets with different numbers of top-5% rows: 14 on olympus_suzuki, 198 on dreher_doyle.
SMALL_DATASET_IDS = ["olympus_suzuki", "dreher_doyle"]


@pytest.fixture(scope="session")
def small_benchmark(benchmark: Benchmark) -> Benchmark:
    """Return the benchmark with the runs on ``SMALL_DATASET_IDS`` only, so the dashboard tests run fast."""
    return dataclasses.replace(benchmark, results=select(benchmark.results, dataset_ids=SMALL_DATASET_IDS))


@pytest.fixture(scope="session")
def small_dashboard(small_benchmark: Benchmark) -> dict:
    """Return the dashboard data of ``small_benchmark``."""
    return dashboard.build_dashboard_data(small_benchmark)


def metric_entry(dashboard_data: dict, metric_id: str) -> dict:
    """Return the entry of the metric ``<comparison id>/<metric key>`` in the dashboard data."""
    return next(metric for metric in dashboard_data["metrics"] if metric["id"] == metric_id)


def panel_entry(metric: dict, view: str, batch_size: int = 1, dataset_id: str | None = None) -> dict:
    """Return the panel of ``metric`` for ``view``, ``batch_size`` and ``dataset_id``."""
    return next(
        panel
        for panel in metric["panels"]
        if panel["view"] == view and panel["batchSize"] == batch_size and panel["dataset"] == dataset_id
    )
