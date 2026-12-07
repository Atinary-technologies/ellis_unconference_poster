"""The compute cost of one BO iteration: time and memory of GP-BO, TabICL-BO and TabPFN-BO.

    uv run python -m bo_metrics.compute_cost

This module reads ``data/compute_cost/``. It writes these files to ``figures/compute_cost/``:

- ``compute_cost.png`` and ``.svg``: one panel per measure, one point per dataset.
- ``iterations_minot_ir_borylation.png`` and ``.svg``: the latency and the memory of each model-guided
  iteration on one dataset.
- ``summary.csv``: the numbers of the first figure.

Each run was alone on the machine. It used 4 CPU threads, or 4 CPU threads and one NVIDIA
A30 GPU. ``data/README.md`` describes the runs.
"""

from __future__ import annotations

import pathlib
import shutil

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from bo_metrics.data import DATA_DIR
from bo_metrics.styles import METHOD_STYLES

mpl.use("Agg")

COMPUTE_COST_DIR = DATA_DIR / "compute_cost"
OUTPUT_DIR = pathlib.Path(__file__).resolve().parents[1] / "figures" / "compute_cost"
FILE_FORMATS = ("png", "svg")
PNG_DPI = 300
ITERATION_LABEL = "Iterations"
METHODS = ("gp-bo", "tabicl", "tabpfn")
METHOD_MARKERS = {"gp-bo": "o", "tabicl": "s", "tabpfn": "^"}
METHOD_LABELS = {"gp-bo": "GP", "tabicl": "TabICL", "tabpfn": "TabPFN"}
DEVICES = ("cpu", "cuda")
DEVICE_LABELS = {"cpu": "CPU", "cuda": "GPU"}
DEVICE_LINESTYLES = {"cpu": "-", "cuda": "--"}
# The runs with glibc's default malloc give the latency. The runs with "trim" (glibc returns
# freed memory to the OS) give the memory that a model needs: with the default, glibc keeps
# the freed forward-pass memory of the TFMs on CPU, and their RSS grows at each iteration.
LATENCY_MALLOC = "default"
MEMORY_MALLOC = "trim"
# The dataset of the per-iteration figure.
ITERATIONS_DATASET = "minot_ir_borylation"
# The (method, device) pairs that the per-iteration figure leaves out. GP-BO on the GPU is
# slower and needs more memory than on the CPU. README.md gives the numbers.
ITERATIONS_EXCLUDED = (("gp-bo", "cuda"),)

# Each panel: the summary column, the title, the y label, the y scale.
PANELS = (
    ("wall_time_s", "Wall time per iteration", "Seconds (median over iterations)", "log"),
    ("cpu_time_s", "CPU time per iteration (4 threads)", "CPU seconds (median over iterations)", "log"),
    ("peak_rss_gib", "Peak RAM of the run (default malloc)", "GiB", "linear"),
    ("gpu_peak_gib", "Peak GPU memory of the run", "GiB", "log"),
)


def load_compute_cost(data_dir: pathlib.Path = COMPUTE_COST_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the iterations (``compute_cost.parquet``) and the runs (``runs.csv``)."""
    return pd.read_parquet(data_dir / "compute_cost.parquet"), pd.read_csv(data_dir / "runs.csv")


def summarize_per_dataset(iterations: pd.DataFrame, runs: pd.DataFrame, row_counts: pd.Series) -> pd.DataFrame:
    """Return one row per method, device and dataset, from the runs with the default malloc.

    The row has the median wall time and CPU time of the model-guided iterations, and the
    peak memory of the run in GiB (MiB / 1024). The initial design selects random rows with no model, so
    the median leaves out its iterations.
    """
    key = ["method", "device", "dataset_id"]
    iterations = iterations[iterations["malloc"] == LATENCY_MALLOC]
    runs = runs[runs["malloc"] == LATENCY_MALLOC]
    guided = iterations[iterations["phase"] == "model_guided"]
    per_iteration = guided.groupby(key)[["wall_time_s", "cpu_time_s"]].median()
    memory = runs.groupby(key)[["peak_rss_mb", "gpu_peak_mb"]].max() / 1024
    memory.columns = ["peak_rss_gib", "gpu_peak_gib"]
    summary = per_iteration.join(memory).reset_index()
    summary["row_count"] = summary["dataset_id"].map(row_counts)
    return summary.sort_values([*key[:2], "row_count"], key=_sort_key, ignore_index=True)


def _sort_key(column: pd.Series) -> pd.Series:
    """Sort methods and devices in their legend order, and datasets by size."""
    order = {name: i for i, name in enumerate((*METHODS, *DEVICES))}
    return column.map(order) if column.name in ("method", "device") else column


def plot_compute_cost(summary: pd.DataFrame, path: pathlib.Path) -> None:
    """Draw one panel per entry of ``PANELS`` and save the figure at ``path`` (no extension)."""
    datasets = summary.drop_duplicates("dataset_id").sort_values("row_count")
    position = {dataset_id: i for i, dataset_id in enumerate(datasets["dataset_id"])}
    tick_labels = [f"{d}\n{n:,} rows" for d, n in zip(datasets["dataset_id"], datasets["row_count"], strict=True)]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), constrained_layout=True)
    for ax, (column, title, ylabel, yscale) in zip(axes.flat, PANELS, strict=True):
        for (method, device), group in summary.groupby(["method", "device"], sort=False):
            group = group.dropna(subset=[column])
            if group.empty:
                continue
            style = METHOD_STYLES[method]
            x = group["dataset_id"].map(position)
            ax.plot(
                x,
                group[column],
                color=style.color,
                marker=METHOD_MARKERS[method],
                linestyle=_linestyle(group, device, position),
                markerfacecolor=style.color if device == "cpu" else "white",
                markersize=6,
            )
        if yscale == "log":
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        else:
            ax.set_ylim(bottom=0)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(position)), tick_labels, rotation=35, ha="right", fontsize=8)
    fig.legend(handles=_legend_handles(summary, position), loc="outside upper center", ncols=6)
    save_figure(fig, path)


def _linestyle(group: pd.DataFrame, device: str, position: dict[str, int]) -> str:
    """Return the line style of a method on a device.

    Return ``"none"`` if a dataset between two datasets of the method has no run. A line
    over this gap would look like a measured value.
    """
    x = group["dataset_id"].map(position)
    return DEVICE_LINESTYLES[device] if len(group) == x.max() - x.min() + 1 else "none"


def _legend_handles(summary: pd.DataFrame, position: dict[str, int]) -> list[Line2D]:
    """Return one legend entry per method and device in ``summary``."""
    handles = []
    for (method, device), group in summary.groupby(["method", "device"], sort=False):
        style = METHOD_STYLES[method]
        handles.append(
            Line2D(
                [],
                [],
                color=style.color,
                marker=METHOD_MARKERS[method],
                linestyle=_linestyle(group, device, position),
                markerfacecolor=style.color if device == "cpu" else "white",
                label=f"{METHOD_LABELS[method]}, {DEVICE_LABELS[device]}",
            )
        )
    return handles


def iteration_traces(iterations: pd.DataFrame, dataset_id: str, malloc: str) -> pd.DataFrame:
    """Return the model-guided iterations of each method and device on ``dataset_id``.

    The iterations come from the runs with the malloc setting ``malloc``. The function
    adds two columns:

    - ``iterations_done``: the iteration, from 1.
    - ``memory_gib``: the peak memory of the iteration. It is the highest RAM in use during
      the iteration. On the GPU, it also includes the most GPU memory that torch allocated
      in the iteration.

    The pairs of ``ITERATIONS_EXCLUDED`` are left out.
    """
    method_device = pd.Series(
        list(zip(iterations["method"], iterations["device"], strict=True)), index=iterations.index
    )
    runs = iterations[
        (iterations["dataset_id"] == dataset_id)
        & (iterations["malloc"] == malloc)
        & (iterations["phase"] == "model_guided")
        & ~method_device.isin(ITERATIONS_EXCLUDED)
    ].copy()
    runs["iterations_done"] = runs["iteration"] + 1
    if runs["rss_iter_peak_mb"].isna().any():
        msg = f"a run on {dataset_id} has no per-iteration RSS: run it again"
        raise ValueError(msg)
    runs["memory_gib"] = (runs["rss_iter_peak_mb"] + runs["gpu_peak_mb"].fillna(0)) / 1024
    return runs.sort_values(["method", "device", "iteration"], key=_sort_key, ignore_index=True)


def plot_iterations(
    latency_traces: pd.DataFrame, memory_traces: pd.DataFrame, dataset_id: str, row_count: int, path: pathlib.Path
) -> None:
    """Draw latency and memory against iterations for one dataset, and save at ``path``."""
    fig, (latency, memory) = plt.subplots(1, 2, figsize=(8, 3.4), constrained_layout=True)
    for ax, traces, column in ((latency, latency_traces, "wall_time_s"), (memory, memory_traces, "memory_gib")):
        for (method, device), run in traces.groupby(["method", "device"], sort=False):
            style = METHOD_STYLES[method]
            ax.plot(
                run["iterations_done"],
                run[column],
                color=style.color,
                linestyle=DEVICE_LINESTYLES[device],
                linewidth=1.4,
                label=f"{METHOD_LABELS[method]}, {DEVICE_LABELS[device]}",
            )
    latency.set_yscale("log")
    latency.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    latency.set_title("Latency")
    latency.set_ylabel("Seconds per iteration")
    memory.set_ylim(bottom=0)
    memory.set_title("Peak memory per iteration")
    memory.set_ylabel("GiB (RAM, + GPU memory on GPU)")
    for ax in (latency, memory):
        ax.set_xlabel(ITERATION_LABEL)
    fig.legend(*latency.get_legend_handles_labels(), loc="outside lower center", ncols=5, fontsize=8)
    fig.suptitle(f"{dataset_id} ({row_count:,} rows), 4 CPU threads or 1 A30 GPU", fontsize=10)
    save_figure(fig, path)


def save_figure(fig: plt.Figure, path: pathlib.Path) -> None:
    """Save ``fig`` as ``path.png`` and ``path.svg``, then close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for file_format in FILE_FORMATS:
        fig.savefig(path.with_name(f"{path.name}.{file_format}"), dpi=PNG_DPI)
    plt.close(fig)


def make_empty_dir(directory: pathlib.Path) -> pathlib.Path:
    """Delete ``directory`` and all its contents, then make it again, empty. Return ``directory``.

    Thus the directory holds no figure of an older build.
    """
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    return directory


def main() -> None:
    """Write the two figures and ``summary.csv`` to ``OUTPUT_DIR``."""
    iterations, runs = load_compute_cost()
    row_counts = pd.read_csv(DATA_DIR / "datasets" / "datasets.csv", index_col="dataset_id")["row_count"]
    summary = summarize_per_dataset(iterations, runs, row_counts)
    output_dir = make_empty_dir(OUTPUT_DIR)
    summary.to_csv(output_dir / "summary.csv", index=False, float_format="%.4g")
    plot_compute_cost(summary, output_dir / "compute_cost")
    plot_iterations(
        iteration_traces(iterations, ITERATIONS_DATASET, LATENCY_MALLOC),
        iteration_traces(iterations, ITERATIONS_DATASET, MEMORY_MALLOC),
        ITERATIONS_DATASET,
        row_counts[ITERATIONS_DATASET],
        output_dir / f"iterations_{ITERATIONS_DATASET}",
    )
    print(f"Written the figures to {output_dir}")


if __name__ == "__main__":
    main()
