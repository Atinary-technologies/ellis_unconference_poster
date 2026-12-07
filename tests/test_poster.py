import pathlib

import matplotlib.pyplot as plt
import pytest

from bo_metrics import best_seen, top_5_percent
from bo_metrics.curve_metric import CurveMetric
from bo_metrics.data import Benchmark, get_comparison, select, select_comparison
from poster import curves, nauc_boxes, style
from tests.conftest import metric_entry, panel_entry


def test_the_poster_curves_are_the_dashboard_summary(small_dashboard: dict, small_benchmark: Benchmark) -> None:
    results = select(
        select_comparison(small_benchmark.results, get_comparison("tfm_in_bo")), batch_sizes=[style.BATCH_SIZE]
    )
    summary = curves.across_datasets_summary(best_seen.METRIC, results, small_benchmark)
    poster_gp = summary[summary["method"] == "gp-bo"].sort_values("iterations_done")
    shown = panel_entry(metric_entry(small_dashboard, "tfm_in_bo/best_seen"), "across_datasets")["series"]["gp-bo"]

    # The poster and the dashboard chart both show the gap 1 - value.
    for column in ("center", "lower", "upper"):
        assert poster_gp[column].tolist() == pytest.approx(shown["plot"][column], rel=1e-5, abs=1e-9)


@pytest.mark.parametrize("metric", [best_seen.METRIC, top_5_percent.METRIC])
def test_the_poster_boxes_are_the_dashboard_box_values(
    small_dashboard: dict, small_benchmark: Benchmark, metric: CurveMetric
) -> None:
    results = select(
        select_comparison(small_benchmark.results, get_comparison("observation_noise")),
        batch_sizes=[style.BATCH_SIZE],
    )
    values = nauc_boxes.box_values(metric, results, small_benchmark, iteration=90)
    shown = panel_entry(metric_entry(small_dashboard, f"observation_noise/{metric.name}"), "across_datasets")
    dashboard_values = [d[-1] for d in shown["series"]["tabpfn-noise-0.5"]["boxValues"]]

    poster_values = values.loc["tabpfn-noise-0.5"].sort_index().tolist()
    assert poster_values == pytest.approx(dashboard_values, rel=1e-3)


def test_the_poster_writes_each_figure_as_png_and_svg(
    small_benchmark: Benchmark, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(style, "FIGURES_DIR", tmp_path)
    with plt.rc_context(style.POSTER_RC_PARAMS):
        curves.write_curve_figures(small_benchmark)
        nauc_boxes.write_box_figures(small_benchmark)

    names = sorted(path.name for path in tmp_path.iterdir())
    stems = [
        "initial_design_best_seen_nauc_boxes",
        "initial_design_top_5_percent_nauc_boxes",
        "observation_noise_best_seen_nauc_boxes",
        "observation_noise_top_5_percent_nauc_boxes",
        "tfm_in_bo_best_seen_curves",
        "tfm_in_bo_top_5_percent_curves",
    ]
    assert names == sorted(f"{stem}.{file_format}" for stem in stems for file_format in ("png", "svg"))
