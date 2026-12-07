"""Read the results and the datasets, check them, and select a part of them.

``data/README.md`` defines the files and the checks that ``load_benchmark`` does.
"""

from __future__ import annotations

import dataclasses
import pathlib
import warnings
from collections.abc import Iterable

import numpy as np
import pandas as pd
import yaml

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "data"

RUN_KEY = ["method", "dataset_id", "batch_size", "seed"]
EVALUATION_KEY = [*RUN_KEY, "evaluation"]
ITERATION_KEY = [*RUN_KEY, "iteration"]
NON_PARAMETER_COLUMNS = {"row_id", "replicate_count"}


@dataclasses.dataclass(frozen=True)
class BoxLayout:
    """How the nAUC box plots of a comparison arrange the methods.

    The x axis has one group for each initial-design size or noise level. Each group has one
    box for each model, in the order of ``model_ids``.

    Attributes:
        axis_label: The title of the x axis.
        model_ids: The model of each box in a group, as a method ID, for example ``"gp-bo"``.
            The legend uses the label of this method.
        groups: For each group, its label and the method ID of each model in it.
    """

    axis_label: str
    model_ids: tuple[str, ...]
    groups: tuple[tuple[str, tuple[str, ...]], ...]


@dataclasses.dataclass(frozen=True)
class Comparison:
    """Results files whose methods are compared together, on one tab of the dashboard.

    Attributes:
        id: The key of the comparison, for example ``"initial_design"``.
        title: The label of its tab on the dashboard.
        results_names: Its results files. Their methods must have the same runs on
            each dataset, as the summaries compare them seed by seed.
        methods: The methods it keeps from its results files, or None for all. Thus a
            comparison can take a few methods of a results file that another comparison uses.
        batch_sizes: The batch sizes it keeps from its results files, or None for all.
        seeds_from: The results file whose seeds it keeps, or None for all seeds. A file
            can have more seeds than another file. This field keeps the runs of both files
            on the same seeds, so that every method has the same runs.
        box_layout: The layout of the nAUC box plots, or None for no box plots. The box
            values make the page larger, so only the comparisons that need them have them.
    """

    id: str
    title: str
    results_names: tuple[str, ...]
    methods: tuple[str, ...] | None = None
    batch_sizes: tuple[int, ...] | None = None
    seeds_from: str | None = None
    box_layout: BoxLayout | None = None


# The models of the initial-design and observation-noise comparisons, in the order of the boxes.
SWEEP_MODELS = ("random", "gp-bo", "tabpfn", "tabicl")
# The number of samples per searched parameter (D) in the initial design, as in the method IDs,
# for example ``gp-bo-init-2xd``.
INITIAL_DESIGN_SIZES = (1, 2, 3, 4)
# The noise levels, as in the method IDs, for example ``gp-bo-noise-0.25``. A level is the
# standard deviation of the noise, as a share of the standard deviation of the objective.
NOISE_LEVELS = ("0.1", "0.25", "0.5", "1.0")


def initial_design_method(model: str, size: int) -> str:
    """Return the method ID of ``model`` with an initial design of ``size`` × D. Random search has no design."""
    return "random-init-design" if model == "random" else f"{model}-init-{size}xd"


def noise_method(model: str, level: str | None) -> str:
    """Return the method ID of ``model`` at the noise ``level``, or without noise if ``level`` is None."""
    return model if level is None else f"{model}-noise-{level}"


INITIAL_DESIGN_BOXES = BoxLayout(
    "Initial design size",
    SWEEP_MODELS,
    tuple(
        (f"{size}×D", tuple(initial_design_method(model, size) for model in SWEEP_MODELS))
        for size in INITIAL_DESIGN_SIZES
    ),
)
NOISE_BOXES = BoxLayout(
    "Observation noise (standard deviation)",
    SWEEP_MODELS,
    tuple(
        (label, tuple(noise_method(model, level) for model in SWEEP_MODELS))
        for label, level in [("No noise", None), *((f"{float(level):g}σ", level) for level in NOISE_LEVELS)]
    ),
)

# In the order of the tabs.
COMPARISONS = (
    Comparison("tfm_in_bo", "Optimization performance", ("full_coverage_seeded",)),
    Comparison("initial_design", "Initial data size", ("initial_design",), box_layout=INITIAL_DESIGN_BOXES),
    # Its runs without noise are the batch-size-1 runs of four methods of full_coverage_seeded,
    # on the seeds of observation_noise.
    Comparison(
        "observation_noise",
        "Observation noise",
        ("full_coverage_seeded", "observation_noise"),
        methods=tuple(method for _, methods in NOISE_BOXES.groups for method in methods),
        batch_sizes=(1,),
        seeds_from="observation_noise",
        box_layout=NOISE_BOXES,
    ),
)


@dataclasses.dataclass(frozen=True)
class Benchmark:
    """All results files together, with what the metrics need to read them.

    Attributes:
        results: One row per evaluation, from all results files in the manifest, with
            the column ``results_name``: the results file of the row.
        datasets: ``datasets.csv``, indexed by ``dataset_id``.
        method_labels: The plot label of each method ID, in manifest order.
        budget_by_results: The number of evaluations in each run of each results file.
        objective_values: For each dataset ID, the objective value of each row,
            indexed by ``row_id``.
        dataset_tables: For each dataset ID, its dataset file, as it is.
    """

    results: pd.DataFrame
    datasets: pd.DataFrame
    method_labels: dict[str, str]
    budget_by_results: dict[str, int]
    objective_values: dict[str, pd.Series]
    dataset_tables: dict[str, pd.DataFrame]


def load_benchmark(data_dir: pathlib.Path = DATA_DIR) -> Benchmark:
    """Read every results file in the manifest and check it against its datasets.

    Raises:
        ValueError: If a check in ``data/README.md`` fails.
    """
    manifest = yaml.safe_load((data_dir / "results" / "manifest.yaml").read_text())
    datasets = pd.read_csv(data_dir / "datasets" / "datasets.csv").set_index("dataset_id")
    entries = manifest["results"]
    _check_results_files_listed(data_dir / "results", entries)

    budget_by_results = {entry["name"]: entry["budget"] for entry in entries}

    results = pd.concat(
        [
            pd.read_parquet(data_dir / "results" / f"{entry['name']}.parquet").assign(results_name=entry["name"])
            for entry in entries
        ],
        ignore_index=True,
    )
    _check_methods_listed(results, manifest["methods"])
    _check_unique_keys(results)
    _check_evaluations_complete(results, budget_by_results)
    _check_iterations_match_evaluations(results)
    _check_no_repeated_rows(results)
    objective_values = {}
    dataset_tables = {}
    for dataset_id, dataset_row in datasets.iterrows():
        dataset = pd.read_parquet(data_dir / "datasets" / f"{dataset_id}.parquet")
        dataset_results = results[results["dataset_id"] == dataset_id]
        largest_budget = max(
            (budget_by_results[name] for name in dataset_results["results_name"].unique()),
            default=0,
        )
        _check_dataset(dataset_id, dataset, dataset_row, largest_budget)
        dataset_tables[dataset_id] = dataset
        objective_values[dataset_id] = dataset.set_index("row_id")[dataset_row["objective"]]
        _check_values_match_dataset(dataset_results, dataset, dataset_row["objective"])
    unknown = set(results["dataset_id"]) - set(datasets.index)
    if unknown:
        msg = f"The results use datasets that datasets.csv does not list: {sorted(unknown)}"
        raise ValueError(msg)
    _warn_if_initial_designs_differ(results)

    return Benchmark(
        results=results.sort_values(EVALUATION_KEY, ignore_index=True),
        datasets=datasets,
        method_labels=dict(manifest["methods"]),
        budget_by_results=budget_by_results,
        objective_values=objective_values,
        dataset_tables=dataset_tables,
    )


def select(
    results: pd.DataFrame,
    *,
    batch_sizes: Iterable[int] | None = None,
    dataset_ids: Iterable[str] | None = None,
    methods: Iterable[str] | None = None,
    results_names: Iterable[str] | None = None,
    seeds: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Return the rows of ``results`` that match all given filters.

    A filter that is None keeps every value. For example,
    ``select(results, batch_sizes=[1], dataset_ids=["olympus_suzuki"])`` keeps the
    batch-size-1 runs on olympus_suzuki of all methods.

    Raises:
        ValueError: If a filter names a value that ``results`` does not contain,
            so a typing error does not give an empty plot.
    """
    mask = pd.Series(True, index=results.index)
    for column, wanted in [
        ("batch_size", batch_sizes),
        ("dataset_id", dataset_ids),
        ("method", methods),
        ("results_name", results_names),
        ("seed", seeds),
    ]:
        if wanted is None:
            continue
        wanted = list(wanted)
        missing = set(wanted) - set(results[column])
        if missing:
            msg = f"No results have {column} {sorted(missing)}"
            raise ValueError(msg)
        mask &= results[column].isin(wanted)
    return results[mask]


def get_comparison(comparison_id: str) -> Comparison:
    """Return the comparison of ``COMPARISONS`` with the ID ``comparison_id``.

    Raises:
        KeyError: If no comparison has this ID.
    """
    for comparison in COMPARISONS:
        if comparison.id == comparison_id:
            return comparison
    msg = f"No comparison has the ID {comparison_id!r}. The IDs are {[c.id for c in COMPARISONS]}."
    raise KeyError(msg)


def select_comparison(results: pd.DataFrame, comparison: Comparison) -> pd.DataFrame:
    """Return the rows of ``results`` that belong to ``comparison``: its results files,
    methods, batch sizes and seeds.

    Raises:
        ValueError: If ``results`` lacks a results file, method or batch size of the comparison.
    """
    seeds = (
        None
        if comparison.seeds_from is None
        else results.loc[results["results_name"] == comparison.seeds_from, "seed"].unique()
    )
    return select(
        results,
        results_names=comparison.results_names,
        methods=comparison.methods,
        batch_sizes=comparison.batch_sizes,
        seeds=seeds,
    )


def _check_results_files_listed(results_dir: pathlib.Path, entries: list[dict]) -> None:
    listed = {entry["name"] for entry in entries}
    on_disk = {path.stem for path in results_dir.glob("*.parquet")}
    if on_disk - listed:
        msg = f"manifest.yaml does not list these results files: {sorted(on_disk - listed)}"
        raise ValueError(msg)
    if listed - on_disk:
        msg = f"manifest.yaml lists results files that do not exist: {sorted(listed - on_disk)}"
        raise ValueError(msg)


def _check_methods_listed(results: pd.DataFrame, method_labels: dict[str, str]) -> None:
    unknown = set(results["method"]) - set(method_labels)
    if unknown:
        msg = f"manifest.yaml has no label for the methods {sorted(unknown)}"
        raise ValueError(msg)


def _check_unique_keys(results: pd.DataFrame) -> None:
    duplicated = results.duplicated(EVALUATION_KEY, keep=False)
    if duplicated.any():
        example = results.loc[duplicated, EVALUATION_KEY].iloc[0].to_dict()
        msg = f"{duplicated.sum()} evaluations have the same key, for example {example}"
        raise ValueError(msg)


def _check_evaluations_complete(results: pd.DataFrame, budget_by_results: dict[str, int]) -> None:
    per_run = results.groupby([*RUN_KEY, "results_name"])["evaluation"].agg(["count", "min", "max"])
    budget = per_run.index.get_level_values("results_name").map(budget_by_results)
    incomplete = per_run[(per_run["count"] != budget) | (per_run["min"] != 1) | (per_run["max"] != budget)]
    if not incomplete.empty:
        example = dict(zip([*RUN_KEY, "results_name"], incomplete.index[0], strict=True))
        msg = (
            f"{len(incomplete)} runs do not have evaluations 1 to the budget of their "
            f"results file, for example {example}"
        )
        raise ValueError(msg)


def _check_iterations_match_evaluations(results: pd.DataFrame) -> None:
    expected = results["iteration"] * results["batch_size"] + results["batch"] + 1
    wrong = expected != results["evaluation"]
    if wrong.any():
        msg = f"{wrong.sum()} evaluations have an evaluation that is not iteration * batch_size + batch + 1"
        raise ValueError(msg)


def _check_no_repeated_rows(results: pd.DataFrame) -> None:
    repeated = results.duplicated([*RUN_KEY, "row_id"])
    if repeated.any():
        example = results.loc[repeated, [*RUN_KEY, "row_id"]].iloc[0].to_dict()
        msg = f"{repeated.sum()} evaluations select a row that their run already selected, for example {example}"
        raise ValueError(msg)


def parameter_columns(dataset: pd.DataFrame, objective: str) -> list[str]:
    """Return the parameter columns of a dataset file: all columns but the objective,
    ``row_id`` and ``replicate_count``."""
    return [c for c in dataset.columns if c not in NON_PARAMETER_COLUMNS | {objective}]


def _check_dataset(dataset_id: str, dataset: pd.DataFrame, dataset_row: pd.Series, budget: int) -> None:
    objective = dataset_row["objective"]
    parameters = parameter_columns(dataset, objective)
    values = dataset[objective]
    if dataset.duplicated(parameters).any():
        msg = f"{dataset_id} has a condition two times"
        raise ValueError(msg)
    if values.isna().any():
        msg = f"{dataset_id} has a NaN objective value"
        raise ValueError(msg)
    if len(dataset) < budget:
        msg = f"{dataset_id} has {len(dataset)} rows, fewer than the budget {budget}"
        raise ValueError(msg)
    if values.max() == values.min():
        msg = f"{dataset_id} has one objective value only, so its best seen cannot be normalized"
        raise ValueError(msg)
    best, worst = (values.max(), values.min()) if dataset_row["goal"] == "max" else (values.min(), values.max())
    if (
        len(dataset) != dataset_row["row_count"]
        or best != dataset_row["best_value"]
        or worst != dataset_row["worst_value"]
    ):
        msg = f"row_count, best_value or worst_value of {dataset_id} in datasets.csv is not correct"
        raise ValueError(msg)


def _check_values_match_dataset(results: pd.DataFrame, dataset: pd.DataFrame, objective: str) -> None:
    if results.empty:
        return
    objective_by_row = dataset.set_index("row_id")[objective]
    unknown_rows = ~results["row_id"].isin(objective_by_row.index)
    if unknown_rows.any():
        msg = f"{unknown_rows.sum()} evaluations select a row_id that is not in the dataset"
        raise ValueError(msg)
    expected = objective_by_row.loc[results["row_id"]].to_numpy()
    different = ~np.isclose(results["value"].to_numpy(), expected, rtol=1e-9, atol=0)
    if different.any():
        msg = f"{different.sum()} evaluations have a value that is not the value of their row"
        raise ValueError(msg)


def _warn_if_initial_designs_differ(results: pd.DataFrame) -> None:
    first_iteration = results[results["iteration"] == 0]
    designs = first_iteration.groupby(RUN_KEY)["row_id"].agg(lambda rows: tuple(sorted(rows)))
    distinct = designs.groupby(["dataset_id", "batch_size", "seed"]).nunique()
    if (distinct > 1).any():
        warnings.warn(
            f"{(distinct > 1).sum()} (dataset, batch size, seed) groups have a different "
            "iteration 0 for different methods",
            stacklevel=3,
        )
