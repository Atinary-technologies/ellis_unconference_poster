"""Build the dashboard: one HTML page that shows all metrics of all comparisons.

    uv run python -m bo_metrics                          # writes site/index.html
    uv run python -m bo_metrics --output other/index.html

For each comparison (``data.COMPARISONS``, one tab of the page) and each metric
(``METRICS``), this module computes the curves of the runs and summarizes them in three
views, for each batch size. It then writes the summaries as JSON into the
template ``dashboard.html``. The page needs no server and no internet connection: without
one, it shows the system font in place of the Montserrat web font.

Python computes the values of the page, also the gap to the best value of a metric with
``show_gap``. The page only draws them, with one exception: for a box plot, the page
computes the quartiles of the box values that Python gives.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import re

import pandas as pd
from tqdm import tqdm

from bo_metrics import aggregate, best_seen, top_5_percent
from bo_metrics.curve_metric import NAUC_COLUMN, CurveMetric, compute_metric_curves, summary_to_gap, to_gap
from bo_metrics.data import (
    COMPARISONS,
    RUN_KEY,
    Benchmark,
    Comparison,
    load_benchmark,
    parameter_columns,
    select_comparison,
)
from bo_metrics.styles import BASELINE, METHOD_STYLES, THEORETICAL_MAX, THEORETICAL_MAX_LABEL, ordered_methods

# The metrics, in the order of the metric buttons on each tab.
METRICS = (best_seen.METRIC, top_5_percent.METRIC)
DEFAULT_OUTPUT = pathlib.Path(__file__).resolve().parents[1] / "site" / "index.html"
TEMPLATE = pathlib.Path(__file__).with_name("dashboard.html")
DATA_PLACEHOLDER = "/*__DATA__*/null"
SIGNIFICANT_DIGITS = 6
# The box values are only for box plots, so fewer digits keep the page smaller.
BOX_VALUE_SIGNIFICANT_DIGITS = 4
# The column of ``Panel.box_values``: the nAUC, or 1 - nAUC for a metric with ``show_gap``.
BOX_VALUE_COLUMN = "box_value"


@dataclasses.dataclass(frozen=True)
class Panel:
    """One chart of the dashboard: the summary of a metric for one view, batch size and dataset.

    Attributes:
        view: ``"across_datasets"`` (median and IQR over datasets), ``"bootstrap"`` (mean
            over datasets, bootstrap interval) or ``"per_dataset"`` (median and IQR over seeds).
        batch_size: The batch size of the runs in the summary.
        dataset_id: The dataset of the summary, or None when the summary covers all datasets.
        title: The title of the chart, for screen readers.
        ylabel: The label of the y axis.
        summary: One row per method and iteration, with the columns that ``aggregate`` gives.
            The tables show it.
        plot_summary: The summary that the chart draws, if it is not ``summary``: the
            summary of the gap to the best value, for a metric with ``show_gap``.
        nauc_summary: The same summary of the nAUC of the runs, for the tables.
        nauc_seed_iqr: The width of the IQR of the nAUC over seeds, summarized like
            ``summary``, for the tables. Per dataset, it has no band.
        center: What the line is: ``"median"`` or ``"mean"``.
        interval: What the band is, for example ``"IQR"``.
        initial_design_ends: The x of each dotted vertical line that ends an initial
            design, one for each design size. Empty for no line.
        y_max: The top of the y axis, or None to fit it to the data.
        box_values: The values of the nAUC box plots, or None. One row per method,
            ``box_value_key`` and ``iterations_done``, with ``BOX_VALUE_COLUMN``: the nAUC,
            or ``1 - nAUC`` for a metric with ``show_gap``.
        box_value_key: The column that gives one value of a box: ``"seed"`` in a
            per-dataset chart, ``"dataset_id"`` in the chart across datasets.
    """

    view: str
    batch_size: int
    dataset_id: str | None
    title: str
    ylabel: str
    summary: pd.DataFrame
    nauc_summary: pd.DataFrame
    nauc_seed_iqr: pd.DataFrame
    plot_summary: pd.DataFrame | None = None
    center: str = "median"
    interval: str = "IQR"
    initial_design_ends: tuple[int, ...] = ()
    y_max: float | None = None
    box_values: pd.DataFrame | None = None
    box_value_key: str | None = None


def main(argv: list[str] | None = None) -> None:
    """Read the command line, then write the dashboard."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT,
        help=f"The HTML file to write. Default: {DEFAULT_OUTPUT.relative_to(DEFAULT_OUTPUT.parents[1])}.",
    )
    args = parser.parse_args(argv)
    path = write_dashboard(build_dashboard_data(load_benchmark(), progress=True), args.output)
    print(f"Written the dashboard to {path}")


def build_dashboard_data(
    benchmark: Benchmark,
    comparisons: tuple[Comparison, ...] = COMPARISONS,
    metrics: tuple[CurveMetric, ...] = METRICS,
    progress: bool = False,
) -> dict:
    """Return the data of the page: the panels of each metric of each comparison.

    ``benchmark.results`` can be a part of the results, for example the runs on two
    datasets. Each comparison then shows that part only. The part must contain each
    results file, method and batch size of each comparison in ``comparisons``. If it does
    not, ``select_comparison`` raises a ValueError.

    If ``progress`` is True, a progress bar on stderr shows each comparison and metric
    that is done.
    """
    metric_entries = []
    method_ids = set()
    dataset_ids = set()
    progress_bar = tqdm(total=len(comparisons) * len(metrics), unit="step", disable=not progress)
    for comparison in comparisons:
        results = select_comparison(benchmark.results, comparison)
        for metric in metrics:
            progress_bar.set_description(f"{comparison.id} / {metric.name}")
            panels = make_panels(metric, comparison, results, benchmark)
            methods = ordered_methods({m for panel in panels for m in panel.summary["method"]})
            method_ids.update(methods)
            dataset_ids.update(panel.dataset_id for panel in panels if panel.dataset_id is not None)
            metric_entries.append(_metric_entry(metric, comparison, methods, panels, benchmark.method_labels))
            progress_bar.update()
    progress_bar.close()
    labels = {**benchmark.method_labels, THEORETICAL_MAX: THEORETICAL_MAX_LABEL}
    return {
        "metrics": metric_entries,
        "methods": [_method_entry(method, labels[method]) for method in ordered_methods(method_ids)],
        "datasets": {dataset_id: dataset_info(benchmark, dataset_id) for dataset_id in sorted(dataset_ids)},
        "bootstrapResamples": aggregate.BOOTSTRAP_RESAMPLE_COUNT,
    }


def write_dashboard(data: dict, path: pathlib.Path) -> pathlib.Path:
    """Write ``data`` into the template and save the page as ``path``. Return ``path``."""
    # Escape "</", so that no value in the data can close the <script> element early.
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE.read_text().replace(DATA_PLACEHOLDER, payload))
    return path


def make_panels(
    metric: CurveMetric, comparison: Comparison, results: pd.DataFrame, benchmark: Benchmark
) -> list[Panel]:
    """Return the charts of ``metric`` for ``results``: each view, for each batch size.

    ``results`` are the evaluations of one comparison. If the comparison has a
    ``box_layout``, the panels across datasets and per dataset also get the box values.
    """
    curves = compute_metric_curves(metric, results, benchmark)
    # A chart of the gap has no fixed top: the top of the value is the bottom of the gap.
    y_max = None if metric.show_gap else metric.y_max
    panels = []
    for batch_size, batch_size_curves in curves.groupby("batch_size"):
        dataset_ids = sorted(batch_size_curves["dataset_id"].unique())
        if len(dataset_ids) > 1:
            summary = aggregate.summarize_across_datasets(batch_size_curves, metric.normalized_column)
            panels.append(
                Panel(
                    view="across_datasets",
                    batch_size=batch_size,
                    dataset_id=None,
                    title=f"{metric.title} over {len(dataset_ids)} datasets, batch size {batch_size}",
                    ylabel=metric.normalized_label,
                    summary=summary,
                    plot_summary=_plot_summary(metric, summary),
                    nauc_summary=aggregate.summarize_across_datasets(batch_size_curves, NAUC_COLUMN),
                    nauc_seed_iqr=aggregate.summarize_seed_iqr_across_datasets(batch_size_curves, NAUC_COLUMN),
                    y_max=y_max,
                    **_box_values(
                        metric, comparison, aggregate.mean_over_seeds(batch_size_curves, NAUC_COLUMN), "dataset_id"
                    ),
                )
            )
        confidence = f"{aggregate.BOOTSTRAP_CONFIDENCE:.0%}"
        summary = aggregate.bootstrap_mean_over_datasets(batch_size_curves, metric.normalized_column)
        panels.append(
            Panel(
                view="bootstrap",
                batch_size=batch_size,
                dataset_id=None,
                title=f"{metric.title}, mean over {len(dataset_ids)} datasets, batch size {batch_size}",
                ylabel=metric.normalized_label,
                summary=summary,
                plot_summary=_plot_summary(metric, summary),
                nauc_summary=aggregate.bootstrap_mean_over_datasets(batch_size_curves, NAUC_COLUMN),
                nauc_seed_iqr=aggregate.bootstrap_mean_over_datasets(
                    batch_size_curves, NAUC_COLUMN, seed_statistic=aggregate.interquartile_range
                ),
                center="mean",
                interval=f"{confidence} interval",
                y_max=y_max,
            )
        )
        per_dataset = aggregate.summarize_across_seeds(batch_size_curves, metric.dataset_column)
        # The gap of the value in the units of the dataset is the gap of the shared value.
        per_dataset_plot = _plot_summary(
            metric, aggregate.summarize_across_seeds(batch_size_curves, metric.normalized_column)
        )
        per_dataset_nauc = aggregate.summarize_across_seeds(batch_size_curves, NAUC_COLUMN)
        per_dataset_seed_iqr = aggregate.seed_iqr(batch_size_curves, NAUC_COLUMN)
        for dataset_id in dataset_ids:
            dataset_curves = batch_size_curves[batch_size_curves["dataset_id"] == dataset_id]
            panels.append(
                Panel(
                    view="per_dataset",
                    batch_size=batch_size,
                    dataset_id=dataset_id,
                    title=f"{dataset_id}, batch size {batch_size}",
                    ylabel=metric.normalized_label
                    if metric.dataset_label is None
                    else metric.dataset_label(benchmark, dataset_id),
                    summary=_rows_of_dataset(per_dataset, dataset_id),
                    plot_summary=None if per_dataset_plot is None else _rows_of_dataset(per_dataset_plot, dataset_id),
                    nauc_summary=_rows_of_dataset(per_dataset_nauc, dataset_id),
                    nauc_seed_iqr=_rows_of_dataset(per_dataset_seed_iqr, dataset_id),
                    initial_design_ends=initial_design_ends(results, dataset_id, batch_size),
                    y_max=dataset_y_max(metric, dataset_curves),
                    **_box_values(metric, comparison, dataset_curves, "seed"),
                )
            )
    return panels


def initial_design_ends(results: pd.DataFrame, dataset_id: str, batch_size: int) -> tuple[int, ...]:
    """Return each number of initial-design iterations that the runs of ``results`` have.

    A run's initial design ends at its last iteration of the phase ``initial_design``, plus
    1. The runs of one comparison can have different design sizes, for example 1×D to 4×D.
    Thus the tuple has one value for each size, from the smallest. Without an initial
    design, the tuple is empty.
    """
    design = results[
        (results["dataset_id"] == dataset_id)
        & (results["batch_size"] == batch_size)
        & (results["phase"] == "initial_design")
    ]
    design_ends = design.groupby(RUN_KEY)["iteration"].max() + 1
    return tuple(sorted(int(end) for end in design_ends.unique()))


def dataset_y_max(metric: CurveMetric, dataset_curves: pd.DataFrame) -> float | None:
    """Return the top of the y axis of the per-dataset chart of ``dataset_curves``, the curves of one dataset."""
    if metric.show_gap or metric.y_max is None:
        return None
    if not metric.dataset_y_to_max or metric.theoretical_max_column is None:
        return metric.y_max
    return min(metric.y_max, float(dataset_curves[metric.theoretical_max_column].max()))


def dataset_info(benchmark: Benchmark, dataset_id: str) -> dict:
    """Return what the page shows under "Dataset info" for a dataset.

    Returns:
        ``fields``: a list of ``{"label", "text", "href"}``, with the columns of
        ``datasets.csv`` and the number of measurements of each row. ``href`` is a link,
        or None. ``parameters``: a list of ``{"name", "kind", "values"}``, one for each
        parameter column of the dataset file. ``dimension``: the number of parameters.
    """
    dataset_row = benchmark.datasets.loc[dataset_id]
    table = benchmark.dataset_tables[dataset_id]
    goal = {"max": "maximize", "min": "minimize"}[dataset_row["goal"]]
    doi = re.search(r"doi (\S+?)\)", str(dataset_row["reference"]))
    script = dataset_row["preprocessing_script"]
    fields = [
        ("Objective", f"{dataset_row['objective']} ({goal})", None),
        ("Rows (conditions)", f"{dataset_row['row_count']:,}", None),
        ("Best value", f"{dataset_row['best_value']:.4g}", None),
        ("Worst value", f"{dataset_row['worst_value']:.4g}", None),
        ("Measurements per row", _measurement_count(table["replicate_count"]), None),
        ("Replicates", dataset_row["replicates"], None),
        ("Reference", dataset_row["reference"], f"https://doi.org/{doi.group(1)}" if doi else None),
        ("Source data", dataset_row["data_url"], dataset_row["data_url"]),
        ("License", dataset_row["license"], None),
        (
            "Preprocessing",
            f"preprocessing/{script}" if isinstance(script, str) and script else "None",
            None,
        ),
    ]
    parameters = [_parameter_entry(table[column]) for column in parameter_columns(table, dataset_row["objective"])]
    return {
        "fields": [{"label": label, "text": str(text), "href": href} for label, text, href in fields],
        "parameters": parameters,
        "dimension": len(parameters),
    }


def _box_values(metric: CurveMetric, comparison: Comparison, values: pd.DataFrame, key: str) -> dict:
    """Return the ``Panel`` fields of the nAUC box plots, if the comparison has box plots.

    ``values`` has one row per method, ``key`` and ``iterations_done``, with the nAUC. The
    theoretical maximum gets no box.
    """
    if comparison.box_layout is None:
        return {}
    boxes = values[values["method"] != THEORETICAL_MAX]
    nauc = boxes[NAUC_COLUMN]
    boxes = boxes[["method", key, "iterations_done"]].assign(
        **{BOX_VALUE_COLUMN: to_gap(nauc) if metric.show_gap else nauc}
    )
    return {"box_values": boxes, "box_value_key": key}


def _plot_summary(metric: CurveMetric, summary: pd.DataFrame) -> pd.DataFrame | None:
    """Return the summary of the gap, if ``metric`` shows the gap. ``summary`` is a summary of ``normalized_column``."""
    return summary_to_gap(summary) if metric.show_gap else None


def _rows_of_dataset(table: pd.DataFrame, dataset_id: str) -> pd.DataFrame:
    return table[table["dataset_id"] == dataset_id]


def _measurement_count(counts: pd.Series) -> str:
    counts = counts.dropna()
    if counts.empty:
        return "Not given by the source"
    low, high = int(counts.min()), int(counts.max())
    return str(low) if low == high else f"{low} to {high}"


def _parameter_entry(values: pd.Series) -> dict:
    count = values.nunique()
    if pd.api.types.is_numeric_dtype(values):
        return {
            "name": values.name,
            "kind": "numeric",
            "values": f"{count} values, {values.min():.4g} to {values.max():.4g}",
        }
    return {"name": values.name, "kind": "categorical", "values": f"{count} values"}


def _metric_entry(
    metric: CurveMetric,
    comparison: Comparison,
    methods: list[str],
    panels: list[Panel],
    method_labels: dict[str, str],
) -> dict:
    layout = comparison.box_layout
    return {
        "id": f"{comparison.id}/{metric.name}",
        "key": metric.name,
        "comparison": comparison.id,
        "comparisonTitle": comparison.title,
        "boxLayout": None
        if layout is None
        else {
            "axisLabel": layout.axis_label,
            "modelLabels": [method_labels[model] for model in layout.model_ids],
            "groups": [{"label": label, "methodIds": list(method_ids)} for label, method_ids in layout.groups],
        },
        "title": metric.title,
        "description": metric.description,
        "notes": [{"label": label, "text": text} for label, text in metric.notes],
        "showGap": metric.show_gap,
        "methodIds": methods,
        "panels": [_panel_entry(panel) for panel in panels],
    }


def _method_entry(method: str, label: str) -> dict:
    style = METHOD_STYLES[method]
    return {
        "id": method,
        "label": label,
        "color": style.color,
        "darkColor": style.dark_color,
        "line": {"-": "solid", "--": "dashed", ":": "dotted"}[style.linestyle],
        "band": style.band,
        "baseline": method == BASELINE,
        "bound": method == THEORETICAL_MAX,
    }


def _panel_entry(panel: Panel) -> dict:
    series = {}
    for method, rows in panel.summary.groupby("method"):
        rows = rows.sort_values("iterations_done")
        series[method] = {
            "x": rows["iterations_done"].tolist(),
            "center": _round_to_significant_digits(rows["center"]),
            "lower": _round_to_significant_digits(rows["lower"]),
            "upper": _round_to_significant_digits(rows["upper"]),
            "valueCount": int(rows["value_count"].min()),
        }
    if panel.plot_summary is not None:
        for method, rows in panel.plot_summary.groupby("method"):
            rows = rows.sort_values("iterations_done")
            series[method]["plot"] = {
                column: _round_to_significant_digits(rows[column]) for column in ("center", "lower", "upper")
            }
    for method, rows in panel.nauc_summary.groupby("method"):
        rows = rows.sort_values("iterations_done")
        series[method]["nauc"] = {
            "center": _round_to_significant_digits(rows["center"]),
            "lower": _round_to_significant_digits(rows["lower"]),
            "upper": _round_to_significant_digits(rows["upper"]),
        }
    for method, rows in panel.nauc_seed_iqr.groupby("method"):
        rows = rows.sort_values("iterations_done")
        series[method]["naucSeedIqr"] = {"center": _round_to_significant_digits(rows["center"])} | (
            {"lower": _round_to_significant_digits(rows["lower"]), "upper": _round_to_significant_digits(rows["upper"])}
            if "lower" in rows
            else {}
        )
    if panel.box_values is not None:
        for method, rows in panel.box_values.groupby("method"):
            # One list for each seed or dataset, with one value for each x of the series.
            table = rows.pivot(index=panel.box_value_key, columns="iterations_done", values=BOX_VALUE_COLUMN)
            table = table.reindex(columns=series[method]["x"])
            series[method]["boxValues"] = [
                _round_to_significant_digits(values, BOX_VALUE_SIGNIFICANT_DIGITS) for _, values in table.iterrows()
            ]
    return {
        "view": panel.view,
        "batchSize": int(panel.batch_size),
        "dataset": panel.dataset_id,
        "title": panel.title,
        "ylabel": panel.ylabel,
        "center": panel.center,
        "interval": panel.interval,
        "initialDesignEnds": list(panel.initial_design_ends),
        "yMax": None if panel.y_max is None else float(panel.y_max),
        "series": series,
    }


def _round_to_significant_digits(values: pd.Series, digits: int = SIGNIFICANT_DIGITS) -> list[float]:
    """Return ``values`` as a list, each rounded to ``digits`` significant digits.

    Fewer digits keep the page small, so it loads fast.
    """
    return [0.0 if v == 0 else round(v, digits - 1 - math.floor(math.log10(abs(v)))) for v in values.astype(float)]
