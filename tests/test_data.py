import pathlib
import shutil
from collections.abc import Callable

import pandas as pd
import pytest

from bo_metrics.data import (
    COMPARISONS,
    DATA_DIR,
    RUN_KEY,
    Benchmark,
    get_comparison,
    load_benchmark,
    select,
    select_comparison,
)
from tests.conftest import make_runs


def test_select_keeps_only_the_given_values_and_rejects_unknown_ones() -> None:
    results = make_runs(
        {
            ("gp-bo", "up", 1, 0): [1.0],
            ("gp-bo", "up", 3, 0): [1.0],
            ("random", "down", 1, 0): [1.0],
        },
        "value",
    )

    kept = select(results, batch_sizes=[1], methods=["gp-bo"])
    assert kept[["method", "batch_size"]].drop_duplicates().to_numpy().tolist() == [["gp-bo", 1]]
    with pytest.raises(ValueError, match="dataset_id"):
        select(results, dataset_ids=["typo"])


def test_the_loader_reads_the_real_results(benchmark: Benchmark) -> None:
    run_lengths = benchmark.results.groupby([*RUN_KEY, "results_name"]).size()
    budgets = run_lengths.index.get_level_values("results_name").map(benchmark.budget_by_results)
    assert (run_lengths.to_numpy() == budgets.to_numpy()).all()


def _repeat_a_row(results: pd.DataFrame) -> pd.DataFrame:
    """Make the second evaluation of a run select the row of its first one."""
    run = results[RUN_KEY].iloc[0]
    run_rows = results.index[(results[RUN_KEY] == run).all(axis=1)]
    first, second = results.loc[run_rows].sort_values("evaluation").index[:2]
    results = results.copy()
    results.loc[second, ["row_id", "value"]] = results.loc[first, ["row_id", "value"]].to_numpy()
    return results


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        (lambda r: pd.concat([r, r.iloc[[0]]]), "same key"),
        (lambda r: r.assign(value=r["value"].where(r.index != 0, -1.0)), "not the value of their row"),
        (lambda r: r.iloc[1:], "do not have evaluations"),
        (lambda r: r.assign(iteration=r["iteration"].where(r.index != 0, 999)), "iteration \\* batch_size"),
        (_repeat_a_row, "already selected"),
    ],
)
def test_the_loader_stops_on_bad_results(
    tmp_path: pathlib.Path, corrupt: Callable[[pd.DataFrame], pd.DataFrame], message: str
) -> None:
    data_dir = tmp_path / "data"
    shutil.copytree(DATA_DIR, data_dir)
    path = data_dir / "results" / "full_coverage_seeded.parquet"
    corrupt(pd.read_parquet(path)).to_parquet(path, index=False)

    with pytest.raises(ValueError, match=message):
        load_benchmark(data_dir)


def test_the_loader_stops_on_a_dataset_with_one_value(tmp_path: pathlib.Path) -> None:
    data_dir = tmp_path / "data"
    shutil.copytree(DATA_DIR, data_dir)
    objective = (
        pd.read_csv(data_dir / "datasets" / "datasets.csv").set_index("dataset_id").loc["olympus_suzuki", "objective"]
    )
    path = data_dir / "datasets" / "olympus_suzuki.parquet"
    pd.read_parquet(path).assign(**{objective: 1.0}).to_parquet(path, index=False)

    with pytest.raises(ValueError, match="one objective value only"):
        load_benchmark(data_dir)


def test_the_noise_comparison_takes_four_methods_at_batch_size_1_on_the_seeds_of_the_noise_runs(
    benchmark: Benchmark,
) -> None:
    # full_coverage_seeded also has batch size 3, four other TFMs and more seeds than
    # observation_noise. The TFM-in-BO tab keeps all of them. The noise tab keeps the
    # seeds of the noise runs, so every method has the same runs.
    noise = select_comparison(benchmark.results, get_comparison("observation_noise"))
    without_noise = noise[noise["results_name"] == "full_coverage_seeded"]
    with_noise = noise[noise["results_name"] == "observation_noise"]
    assert sorted(without_noise["method"].unique()) == ["gp-bo", "random", "tabicl", "tabpfn"]
    assert set(noise["batch_size"]) == {1}
    assert set(without_noise["seed"]) == set(with_noise["seed"])

    tfm_in_bo = select_comparison(benchmark.results, get_comparison("tfm_in_bo"))
    assert {"tabfm", "kumo"} <= set(tfm_in_bo["method"]) and set(tfm_in_bo["batch_size"]) == {1, 3}
    all_seeds = benchmark.results.loc[benchmark.results["results_name"] == "full_coverage_seeded", "seed"]
    assert set(tfm_in_bo["seed"]) == set(all_seeds)


def test_each_box_of_a_layout_is_a_method_of_its_comparison(benchmark: Benchmark) -> None:
    for comparison in COMPARISONS:
        if comparison.box_layout is None:
            continue
        methods = set(select_comparison(benchmark.results, comparison)["method"])
        for _, method_ids in comparison.box_layout.groups:
            assert len(method_ids) == len(comparison.box_layout.model_ids)
            assert set(method_ids) <= methods


def test_an_unknown_comparison_id_names_the_known_ones() -> None:
    with pytest.raises(KeyError, match="tfm_in_bo"):
        get_comparison("typo")
