import json
import pathlib

import numpy as np
import pytest

from bo_metrics import aggregate, best_seen, dashboard, top_5_percent
from bo_metrics.curve_metric import NAUC_COLUMN, compute_metric_curves
from bo_metrics.data import Benchmark, get_comparison, select, select_comparison
from bo_metrics.styles import THEORETICAL_MAX
from tests.conftest import SMALL_DATASET_IDS, metric_entry, panel_entry


def test_each_comparison_has_its_own_tab_with_each_metric(small_dashboard: dict) -> None:
    assert [m["id"] for m in small_dashboard["metrics"]] == [
        "tfm_in_bo/best_seen",
        "tfm_in_bo/top_5_percent",
        "initial_design/best_seen",
        "initial_design/top_5_percent",
        "observation_noise/best_seen",
        "observation_noise/top_5_percent",
    ]
    # The methods of a tab never share a chart with the methods of another tab.
    tfm, design, noise = (
        set(metric_entry(small_dashboard, f"{c}/best_seen")["methodIds"])
        for c in [
            "tfm_in_bo",
            "initial_design",
            "observation_noise",
        ]
    )
    assert "gp-bo" in tfm and "gp-bo-init-1xd" not in tfm and "gp-bo-noise-0.1" not in tfm
    assert "gp-bo-init-1xd" in design and "gp-bo" not in design
    assert {"gp-bo", "gp-bo-noise-0.1"} <= noise and "tabfm" not in noise


def test_the_page_lists_the_methods_in_legend_order(small_dashboard: dict) -> None:
    assert [m["id"] for m in small_dashboard["methods"]][:4] == [THEORETICAL_MAX, "gp-bo", "random", "tabicl"]
    # Best seen has no theoretical maximum, so its charts do not offer one.
    assert THEORETICAL_MAX not in metric_entry(small_dashboard, "tfm_in_bo/best_seen")["methodIds"]
    assert metric_entry(small_dashboard, "tfm_in_bo/top_5_percent")["methodIds"][0] == THEORETICAL_MAX


def test_the_panels_hold_the_python_summaries(small_dashboard: dict, small_benchmark: Benchmark) -> None:
    metric = metric_entry(small_dashboard, "tfm_in_bo/best_seen")
    shown = panel_entry(metric, "across_datasets")["series"]["gp-bo"]

    results = select(small_benchmark.results, batch_sizes=[1], results_names=["full_coverage_seeded"])
    curves = best_seen.compute_best_seen_curves(results, small_benchmark.datasets)
    expected = aggregate.summarize_across_datasets(curves, "normalized_best_seen")
    gp = expected[expected["method"] == "gp-bo"].sort_values("iterations_done")
    assert shown["x"] == gp["iterations_done"].tolist()
    np.testing.assert_allclose(shown["center"], gp["center"], rtol=1e-5)


def test_the_theoretical_maximum_is_a_method_of_each_chart(small_dashboard: dict) -> None:
    metric = metric_entry(small_dashboard, "tfm_in_bo/top_5_percent")
    across = panel_entry(metric, "across_datasets")
    bootstrap = panel_entry(metric, "bootstrap")
    dreher = panel_entry(metric, "per_dataset", dataset_id="dreher_doyle")
    olympus = panel_entry(metric, "per_dataset", dataset_id="olympus_suzuki")

    # A per-dataset chart stops at the theoretical maximum of its last iteration: 90
    # evaluations can find 90 of the 198 top rows of dreher_doyle, and all 14 of olympus_suzuki.
    assert [p["yMax"] for p in [across, bootstrap, dreher, olympus]] == [1.0, 1.0, 90 / 198, 1.0]
    bound = THEORETICAL_MAX
    assert olympus["series"][bound]["center"][12:14] == pytest.approx([13 / 14, 1.0], rel=1e-5)
    assert dreher["series"][bound]["center"][-1] == pytest.approx(90 / 198, rel=1e-5)
    # Two datasets: the median and the mean of their maxima are the same.
    assert across["series"][bound]["center"][-1] == pytest.approx((1 + 90 / 198) / 2, rel=1e-5)
    # The maximum is the same for all seeds, so its bootstrap interval has no width.
    last = [bootstrap["series"][bound][k][-1] for k in ["lower", "center", "upper"]]
    assert last == pytest.approx([(1 + 90 / 198) / 2] * 3, rel=1e-5)
    # Across datasets, its IQR covers the middle half of the way between the two maxima.
    assert [across["series"][bound]["lower"][-1], across["series"][bound]["upper"][-1]] == pytest.approx(
        [90 / 198 + (1 - 90 / 198) / 4, 1 - (1 - 90 / 198) / 4], rel=1e-5
    )


def test_the_tables_get_the_seed_iqr_of_the_nauc(small_dashboard: dict) -> None:
    for panel in metric_entry(small_dashboard, "tfm_in_bo/best_seen")["panels"]:
        for series in panel["series"].values():
            spread = series["naucSeedIqr"]
            assert len(spread["center"]) == len(series["x"])
            # Per dataset, the seed IQR is one value. Over datasets, it has a band, like the view.
            assert ("lower" in spread) == (panel["view"] != "per_dataset")


def test_only_the_comparisons_with_a_box_layout_get_box_values(small_dashboard: dict) -> None:
    for metric in small_dashboard["metrics"]:
        has_boxes = metric["comparison"] != "tfm_in_bo"
        assert (metric["boxLayout"] is not None) == has_boxes
        for panel in metric["panels"]:
            for method, series in panel["series"].items():
                expect_boxes = has_boxes and panel["view"] != "bootstrap" and method != THEORETICAL_MAX
                assert ("boxValues" in series) == expect_boxes


def test_the_box_values_are_the_nauc_of_each_seed_and_the_mean_over_seeds_of_each_dataset(
    small_dashboard: dict, small_benchmark: Benchmark
) -> None:
    metric = metric_entry(small_dashboard, "initial_design/top_5_percent")
    results = select_comparison(small_benchmark.results, get_comparison("initial_design"))
    curves = compute_metric_curves(top_5_percent.METRIC, results, small_benchmark)
    gp_last = curves[(curves["method"] == "gp-bo-init-2xd") & (curves["iterations_done"] == 90)]

    per_seed = panel_entry(metric, "per_dataset", dataset_id="olympus_suzuki")["series"]["gp-bo-init-2xd"]
    olympus = gp_last[gp_last["dataset_id"] == "olympus_suzuki"].sort_values("seed")
    assert len(per_seed["boxValues"]) == 20
    assert [seed[-1] for seed in per_seed["boxValues"]] == pytest.approx(olympus[NAUC_COLUMN].tolist(), rel=1e-3)

    per_dataset = panel_entry(metric, "across_datasets")["series"]["gp-bo-init-2xd"]
    dataset_means = gp_last.groupby("dataset_id")[NAUC_COLUMN].mean()
    assert len(per_dataset["boxValues"]) == len(SMALL_DATASET_IDS)
    assert [d[-1] for d in per_dataset["boxValues"]] == pytest.approx(dataset_means.sort_index().tolist(), rel=1e-3)


def test_the_box_layout_gives_the_labels_and_the_method_of_each_box(small_dashboard: dict) -> None:
    layout = metric_entry(small_dashboard, "observation_noise/top_5_percent")["boxLayout"]
    assert layout["modelLabels"] == ["Random search", "GP-BO", "TabPFN-BO", "TabICL-BO"]
    assert [group["label"] for group in layout["groups"]] == ["No noise", "0.1σ", "0.25σ", "0.5σ", "1σ"]
    assert layout["groups"][2]["methodIds"] == [
        "random-noise-0.25",
        "gp-bo-noise-0.25",
        "tabpfn-noise-0.25",
        "tabicl-noise-0.25",
    ]


def test_best_seen_charts_show_the_gap_and_its_tables_show_the_value(
    small_dashboard: dict, small_benchmark: Benchmark
) -> None:
    metric = metric_entry(small_dashboard, "initial_design/best_seen")
    results = select_comparison(small_benchmark.results, get_comparison("initial_design"))
    curves = compute_metric_curves(best_seen.METRIC, results, small_benchmark)
    olympus = curves[(curves["dataset_id"] == "olympus_suzuki") & (curves["method"] == "gp-bo-init-2xd")]
    last = olympus[olympus["iterations_done"] == 90]

    series = panel_entry(metric, "per_dataset", dataset_id="olympus_suzuki")["series"]["gp-bo-init-2xd"]
    # The table gives the median best seen in the units of the dataset. The chart gives the
    # median gap, and the gap turns the quartiles around.
    assert series["center"][-1] == pytest.approx(last["best_seen"].median(), rel=1e-5)
    gap = 1 - last["normalized_best_seen"]
    assert series["plot"]["center"][-1] == pytest.approx(gap.median(), rel=1e-5, abs=1e-9)
    assert series["plot"]["upper"][-1] == pytest.approx(gap.quantile(0.75), rel=1e-5, abs=1e-9)
    assert series["boxValues"][0][-1] == pytest.approx(1 - last.sort_values("seed")[NAUC_COLUMN].iloc[0], rel=1e-3)
    assert all(p["ylabel"].startswith("1 − normalized best seen") for p in metric["panels"])
    assert metric["showGap"]

    top_5 = metric_entry(small_dashboard, "initial_design/top_5_percent")
    assert not top_5["showGap"]
    assert all("plot" not in s for p in top_5["panels"] for s in p["series"].values())


@pytest.mark.parametrize(
    ("results_name", "dataset_id", "batch_size", "expected"),
    [
        ("full_coverage_seeded", "olympus_suzuki", 1, (4,)),
        ("full_coverage_seeded", "minot_ir_borylation", 3, (1,)),
        ("initial_design", "olympus_suzuki", 1, (4, 8, 12, 16)),
    ],
)
def test_each_initial_design_size_of_a_comparison_gets_its_own_line(
    benchmark: Benchmark, results_name: str, dataset_id: str, batch_size: int, expected: tuple[int, ...]
) -> None:
    # olympus_suzuki has 4 parameters: the TFM-in-BO runs start with 4 conditions, and the
    # initial-design runs with 1×D to 4×D.
    results = select(benchmark.results, results_names=[results_name])
    assert dashboard.initial_design_ends(results, dataset_id, batch_size) == expected


def test_dataset_info_gives_the_csv_fields_and_the_parameters(benchmark: Benchmark) -> None:
    info = dashboard.dataset_info(benchmark, "olympus_suzuki")
    fields = {f["label"]: f for f in info["fields"]}

    assert fields["Objective"]["text"] == "yield (maximize)"
    assert fields["Rows (conditions)"]["text"] == "247"
    assert fields["Reference"]["href"] == "https://doi.org/10.1088/2632-2153/abedc8"
    assert fields["Preprocessing"]["text"] == "preprocessing/build_olympus_suzuki.py"
    assert info["parameters"][0] == {"name": "temperature", "kind": "numeric", "values": "4 values, 75 to 90"}
    assert [p["name"] for p in info["parameters"]] == ["temperature", "pd_mol", "arbpin", "k3po4"]


def test_the_page_holds_the_data(tmp_path: pathlib.Path, small_dashboard: dict) -> None:
    path = dashboard.write_dashboard(small_dashboard, tmp_path / "site" / "index.html")
    html = path.read_text()

    assert dashboard.DATA_PLACEHOLDER not in html
    assert json.loads(html.split("const DATA = ", 1)[1].split(";\n", 1)[0]) == small_dashboard


def test_a_part_of_the_results_gives_a_page_of_that_part(small_benchmark: Benchmark) -> None:
    data = dashboard.build_dashboard_data(
        small_benchmark, comparisons=(get_comparison("tfm_in_bo"),), metrics=(top_5_percent.METRIC,)
    )
    assert [m["id"] for m in data["metrics"]] == ["tfm_in_bo/top_5_percent"]
    assert sorted(data["datasets"]) == sorted(SMALL_DATASET_IDS)
