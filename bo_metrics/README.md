# `bo_metrics`: metrics, summaries and dashboard

This package reads the files in `data/` (see `data/README.md`). It computes the metrics of
each run, summarizes them, and writes the dashboard. It reads no other source.

| Module | What it does |
|---|---|
| `data.py` | Loads and checks the results and the datasets. Defines the comparisons (`COMPARISONS`), their box-plot layouts, and the filters (`select`). |
| `best_seen.py` | The metric "Best seen". |
| `top_5_percent.py` | The metric "Top-5% rows found", and its theoretical maximum. |
| `curve_metric.py` | The definition of a metric (`CurveMetric`), the theoretical maximum and the nAUC. |
| `aggregate.py` | The summaries over seeds and over datasets, and the bootstrap. |
| `styles.py` | The color, line style and legend order of each method. |
| `dashboard.py`, `dashboard.html` | The dashboard: the charts of each view, and the page that shows them. |
| `compute_cost.py` | The figures of the time and memory of one BO iteration, from `data/compute_cost/`. The dashboard does not use it. |

The poster figures (`poster/`) use the same functions as the dashboard: they get the
curves from `curve_metric.compute_metric_curves` and the summaries from `aggregate`. Thus
the poster and the dashboard show the same numbers.

## Build the dashboard

```bash
uv run python -m bo_metrics                            # site/index.html
uv run python -m bo_metrics --output other/index.html
```

In Python, `select` keeps a part of the results:

```python
from bo_metrics.data import load_benchmark, select
from bo_metrics.best_seen import compute_best_seen_curves

benchmark = load_benchmark()
results = select(benchmark.results, batch_sizes=[3], dataset_ids=["olympus_suzuki"])
curves = compute_best_seen_curves(results, benchmark.datasets)
```

## Iterations and batches

An iteration selects one batch: one evaluation at batch size 1, three evaluations at batch
size 3. The evaluations of a batch have no order. Thus a metric takes the whole batch at
once and gives one value after it. The x axis goes from 1 to 90 iterations at batch size 1,
and from 1 to 30 iterations at batch size 3. In the results, `iteration` starts at 0. In
the curves, `iterations_done` starts at 1.

## Metrics

Each metric has a value from 0 to 1 that has the same scale on all datasets. The charts
over datasets and the nAUC use this value.

- **Best seen** (`best_seen.py`): the best objective value that a run found up to each
  iteration. `normalized_best_seen` gives it from 0 (the worst value in the dataset) to 1
  (the best value). The per-dataset tables use the units of the dataset.
- **Top-5% rows found** (`top_5_percent.py`): the share of the dataset's top-5% rows that a
  run found up to each iteration. A run finds at most one top row per evaluation. The
  method "Theoretical maximum" shows this bound. On `dreher_doyle`, `minot_ir_borylation`
  and `perera_suzuki`, the top 5% has more rows than the budget of 90 evaluations. Thus
  the bound stays below 1 on these datasets.

The docstring of each module gives the full definition, with the rule for ties.

## Summaries

Each chart summarizes the runs of each method in one of three views
(`dashboard.make_panels`):

| View | Line | Band |
|---|---|---|
| Per dataset | Median over seeds | Interquartile range (IQR) over seeds |
| Across datasets | Median over datasets of the mean over seeds | IQR over datasets |
| Bootstrap | Mean over datasets of the mean over seeds | 95% stratified bootstrap interval |

The bootstrap draws the seeds of each dataset with replacement, 2,000 times. It uses the
same seeds for all methods and iterations. Thus it shows how much the mean can change with
other runs of the same datasets. The "Across datasets" band shows how much the datasets
differ. A fixed random seed gives the same interval at each build. `aggregate.py` gives
the details.

Before each summary, `aggregate.check_same_runs` checks that each method has a run on each
dataset with each seed, and that all runs have the same iterations. If a check fails, the
summary stops with an error. Otherwise, the methods would not be compared on the same runs.

## Normalized area under the curve (nAUC)

The value at one iteration does not show how fast a run got there. The nAUC shows it. At
iteration `t`, the nAUC is the area under the curve from iteration 1 to `t`, divided by
the area under the theoretical maximum (`curve_metric.add_nauc`). It goes from 0 to 1.

- Best seen: a run can find the best value at iteration 1, so the maximum is 1 at each
  iteration. The nAUC is the mean of `normalized_best_seen` over iterations 1 to `t`.
- Top 5%: the maximum is the theoretical maximum, i.e. the top-5% share one can reach within that BO budget.

Each view summarizes the nAUC in the same way as the value. The dashboard tables also give
the **seed IQR of the nAUC**: the width of the IQR of the nAUC over the seeds of one
dataset (`aggregate.seed_iqr`). A smaller value means that the seeds agree more. A method
can be consistently poor, so read the seed IQR together with the nAUC.

## Box plots

On the "Initial data size" and "Observation noise" tabs, the dashboard can show the nAUC as
box plots. `Comparison.box_layout` in `data.py` gives the groups of the x axis (the design
sizes or the noise levels) and the method of each box. One value of a box is:

- per dataset: the nAUC of one seed.
- across datasets: the mean nAUC over the seeds of one dataset (`aggregate.mean_over_seeds`).

For best seen, a box value is 1 minus this nAUC. Python gives these values. The page
computes only the quartiles that it draws.

## Dashboard

The page `site/index.html` has one tab for each comparison. On each tab, you select the
metric, the batch size, the methods and the iteration. The tables give the value and the
nAUC of each method at the selected iteration. Click a column header to sort a table. The
page address keeps the selection, so a copied link opens the same charts.

The charts have a log y axis. The charts of best seen show the gap to the best value,
`1 − normalized best seen` (`curve_metric.summary_to_gap`), so the curves near the best
value stay apart. Python computes the gap. The tables give the value itself.
