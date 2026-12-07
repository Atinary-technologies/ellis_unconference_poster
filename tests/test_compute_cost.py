import pathlib

import pandas as pd
import pytest

from bo_metrics import compute_cost
from bo_metrics.data import DATA_DIR


@pytest.fixture(scope="module")
def compute_cost_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    return compute_cost.load_compute_cost()


def test_the_summary_has_one_row_per_method_device_and_dataset(
    compute_cost_tables: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    iterations, runs = compute_cost_tables
    row_counts = pd.read_csv(DATA_DIR / "datasets" / "datasets.csv", index_col="dataset_id")["row_count"]
    summary = compute_cost.summarize_per_dataset(iterations, runs, row_counts)

    assert not summary.duplicated(["method", "device", "dataset_id"]).any()
    assert set(summary["method"]) == set(compute_cost.METHODS)
    # The GPU runs of TabPFN-BO are faster than its CPU runs on each dataset.
    tabpfn = summary[summary["method"] == "tabpfn"].pivot(index="dataset_id", columns="device", values="wall_time_s")
    assert (tabpfn["cuda"] < tabpfn["cpu"]).all()


@pytest.mark.parametrize("malloc", [compute_cost.LATENCY_MALLOC, compute_cost.MEMORY_MALLOC])
def test_the_iteration_traces_leave_out_gp_bo_on_the_gpu(
    compute_cost_tables: tuple[pd.DataFrame, pd.DataFrame], malloc: str
) -> None:
    iterations, _ = compute_cost_tables
    traces = compute_cost.iteration_traces(iterations, compute_cost.ITERATIONS_DATASET, malloc)

    pairs = set(zip(traces["method"], traces["device"], strict=True))
    assert ("gp-bo", "cuda") not in pairs
    assert ("gp-bo", "cpu") in pairs
    assert (traces["phase"] == "model_guided").all()
    assert traces["iterations_done"].min() >= 1


def test_main_writes_the_figures_and_the_summary(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compute_cost, "OUTPUT_DIR", tmp_path / "compute_cost")
    compute_cost.main()

    names = sorted(path.name for path in (tmp_path / "compute_cost").iterdir())
    figures = ["compute_cost", f"iterations_{compute_cost.ITERATIONS_DATASET}"]
    expected = ["summary.csv", *(f"{figure}.{file_format}" for figure in figures for file_format in ("png", "svg"))]
    assert names == sorted(expected)
