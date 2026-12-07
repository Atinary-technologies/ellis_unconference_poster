# Data contract: TFM vs. GP results

This folder holds the results of Bayesian optimization (BO) runs on experimental chemistry datasets. The runs compare GP-BO, random search and BO with pretrained tabular foundation models (TFMs) as surrogates.

This document defines the files, their columns and their rules. The metric code reads only these files.

## Files

```
data/
  datasets/
    datasets.csv            # One row for each dataset: objective, source, license
    <dataset_id>.parquet    # The dataset that the runs optimized, one row for each condition
  results/
    manifest.yaml           # The settings of each results file
    methods.csv             # One row for each method: surrogate, model, how it selects
    <results_name>.parquet  # One row for each evaluation
  compute_cost/
    compute_cost.parquet    # One row for each iteration of a compute-cost run
    runs.csv                # One row for each compute-cost run: totals for the whole process
preprocessing/              # The scripts that make each dataset from its published source
```

## `datasets/datasets.csv`

One row for each dataset. The key is `dataset_id`.

| Column | Type | Meaning |
|---|---|---|
| `dataset_id` | string | The dataset ID, for example `dreher_doyle`. |
| `objective` | string | The name of the column that the runs optimize. |
| `goal` | string | `max` or `min`. |
| `row_count` | int | The number of rows (conditions) in the dataset. |
| `best_value` | float | The best objective value in the dataset (the maximum for `max`, the minimum for `min`). |
| `worst_value` | float | The worst objective value in the dataset. |
| `replicates` | string | How the dataset gives one value to a condition that the source measured more than one time. See the rules below. |
| `reference` | string | The publication of the data, with its DOI. |
| `data_url` | string | The place where the source data is published. |
| `license` | string | The license of the source data. |
| `preprocessing_script` | string | The script in `preprocessing/` that makes the dataset from the source. Each dataset has one. |

## `datasets/<dataset_id>.parquet`

The dataset that the runs optimized. One row for each condition.

| Column | Type | Meaning |
|---|---|---|
| `row_id` | int | The position of the row in the file, from 0. The results refer to a row with this ID. |
| One column for each parameter | string or float | The parameter values of the condition, for example the SMILES of the ligand. |
| The objective column | float | The objective value of the condition. Its name is in `datasets.csv`. |
| `replicate_count` | int or null | The number of measurements that the objective value comes from. Null when the source does not give it. |

### Rules for datasets

1. **One row for each condition.** No two rows have the same parameter values.
2. **The objective value is never NaN.**
3. **Replicates become their median.** When the source measured a condition more than one time, the row holds the median of the measurements, and `replicate_count` holds their number. With two measurements, the median is equal to the mean. The script in `preprocessing/` calculates the median.
4. **Some sources publish one value for each condition only.** Then the dataset keeps the value of the source, and `replicates` in `datasets.csv` says how the source made it. For example, the Perera Suzuki-Miyaura screen keeps the one value per condition that EDBO publishes.
5. **Each dataset has at least as many rows as the budget**, so no run stops before the end of its budget.

## `results/<results_name>.parquet`

The results files, all with a budget of 90 evaluations:

| File | Methods | Batch sizes | Seeds |
|---|---|---|---|
| `full_coverage_seeded` | GP-BO, random search and the six TFMs (`gp-bo`, `random`, `tabicl`, `tabpfn`, `tabfm`, `mitra`, `kumo`, `limix`) | 1, 3 | 50 |
| `initial_design` | GP-BO, TabICL-BO and TabPFN-BO with initial designs of 1 to 4 samples per searched parameter (`<model>-init-<k>xd`), and random search (`random-init-design`) | 1 | the first 20 |
| `observation_noise` | GP-BO, TabICL-BO, TabPFN-BO and random search with observation noise (`<model>-noise-<level>`) | 1 | the first 20 |

In `initial_design`, the designs are nested: the first k × D conditions of the 4 × D design are the k × D design. At batch size 1, each run of `full_coverage_seeded` starts from D conditions. Its initial design phase has `max(2, D)` conditions, and D is 3 or more on all six datasets. D counts each parameter column of the dataset, also a column that another column sets. In `ni_suzuki_monophosphines`, each boronic acid has one aryl chloride only, so `chloride_smiles` adds no information. D is 3 on this dataset, but it has 2 independent parameters. Thus the 1×D runs and the random-search runs of `initial_design` are copies of runs of `full_coverage_seeded`, on the same seeds. Only their method IDs are different.

In `observation_noise`, the level is the standard deviation of the noise (see rule 5 below). It is a multiple of the standard deviation of the dataset's objective. Random search does not use the observations. Thus it selects the same rows at each noise level and without
noise. The runs without noise are in `full_coverage_seeded`. The comparison `observation_noise` in `bo_metrics/data.py` takes them on the seeds of this file.

One row for each evaluation. The key is `(method, dataset_id, batch_size, seed, evaluation)`. Each key occurs one time only.

| Column | Type | Meaning |
|---|---|---|
| `method` | string | The method, for example `gp-bo` or `tabicl`. `manifest.yaml` gives the label of each method. |
| `dataset_id` | string | The dataset. It is a key of `datasets.csv`. |
| `batch_size` | int | The number of conditions that the method selects in each iteration. |
| `seed` | int | The random seed of the run. |
| `iteration` | int | The iteration, from 0. |
| `batch` | int | The position of the evaluation in its iteration, from 0 to `batch_size - 1`. |
| `evaluation` | int | The number of evaluations in the run up to and including this one, from 1. It is `iteration * batch_size + batch + 1`. Use it as the x axis to compare batch sizes. |
| `phase` | string or null | `initial_design` or `model_guided_optimization`. Null for random search, which has no model. |
| `row_id` | int | The dataset row that the method selected. |
| `value` | float | The objective value of that row, in the units of the dataset. |
| `compute_time_s` | float | The time in seconds that the method used to select the whole batch. All rows of one iteration have the same value. |
| `observed_value` | float | Optional. The noisy value of the row that the method saw and fitted its surrogate on. Only in the results of runs with observation noise. See the rules below. |

### Rules for results

1. **Each run has exactly `budget` evaluations.** `manifest.yaml` gives the budget.
2. **A run never selects the same dataset row two times.**
3. **All methods use the same seeds.** On the same dataset, with the same batch size and the same seed, all methods select the same rows in iteration 0. Thus a comparison of two methods can compare seed with seed.
4. **The results files do not contain failed runs.** A run that failed before its first iteration has no rows. `manifest.yaml` lists it under `failed_runs`.
5. **`observed_value` is the true value plus noise, clipped at 0.** It is `max(0, value + noise)`. The noise is Gaussian, with a standard deviation of the method's noise level times the standard deviation of the dataset's objective, over the dataset rows. `value` stays the true value of the row, as in every results file. On the same dataset and seed, all methods and noise levels get the same standard normal draw on the same row, scaled by the level. Results of runs without noise have no `observed_value`.

## `results/methods.csv`

One row for each method. The key is `method_id`. `manifest.yaml` gives the label of each method. The rows of `<model>-init-<k>xd` and `<model>-noise-<level>` are copies of the row of their model. The method ID gives the size of the initial design or the noise level. Each column is text. An empty cell means that the field does not apply to the method.

| Column | Meaning |
|---|---|
| `method_id` | The method ID, for example `gp-bo`. It is a key of `methods` in `manifest.yaml`. |
| `surrogate` | The kind of surrogate model, or `None`. |
| `model` | The model and its version. |
| `training` | How the surrogate learns from the observations. |
| `uncertainty` | Where the predicted standard deviation comes from. |
| `ensemble_members` | The number of ensemble members. Empty for a method with no ensemble. |
| `parameters` | How the surrogate reads the parameters. |
| `selection` | How the method selects the next conditions. |

## `results/manifest.yaml`

One entry for each results file. This example is shorter than the real file:

```yaml
schema_version: 1
methods:                                   # Method ID: label in the plots
  gp-bo: GP-BO
  random: Random search
  tabicl: TabICL-BO
  tabpfn: TabPFN-BO
results:
  - name: full_coverage_seeded             # The file name, without .parquet
    budget: 90                             # Evaluations in each run
    batch_sizes: [1, 3]
    seeds: [0, 90, 180]                    # The seeds of the runs
    failed_runs: []                        # Runs with no rows, for example
                                           # {method: tabicl, dataset_id: dreher_doyle, batch_size: 1, seed: 90}
```

### Rules for results files

1. **A results file never changes after it is added.** To correct a results file, add a new file with a new name and remove the old entry from the manifest.
2. **Two results files must not contain the same run.** Thus the metrics count each run one time only. The loader stops with an error if two rows have the same key (check 1 below).

## Checks from the loader

The loader does these checks each time it reads the data. It stops with an error if a check
fails.

1. Each key occurs one time only, in all results files together.
2. In each run, `evaluation` goes from 1 to `budget` with no gap.
3. Each `row_id` of a run is in its dataset, and the `value` of the evaluation is equal to
   the objective value of the row. The comparison uses a relative tolerance of 1e-9,
   because two copies of a float can be different in the last digits.
4. `best_value`, `worst_value` and `row_count` in `datasets.csv` agree with the dataset
   file.
5. Each dataset has no duplicate condition, no NaN objective value and at least `budget`
   rows.
6. Each method and each results file has an entry in `manifest.yaml`.
7. `evaluation` is `iteration * batch_size + batch + 1` in each row, so the rows of one
   iteration are one batch.
8. No run selects the same `row_id` two times (rule 2 for results).
9. Each dataset has more than one objective value, so its best seen can be normalized.

Rule 3 for results has a warning, not an error. The loader gives a warning and continues
if two methods have a different iteration 0 for the same dataset, batch size and seed.

## `compute_cost/`

The time and memory of GP-BO, TabICL-BO and TabPFN-BO, measured in separate runs. The
results files cannot give these numbers: their TFM runs shared one GPU and the model
servers, so their `compute_time_s` is mostly the wait for a model. The loader does not
read this folder, and its rules do not apply to it. `bo_metrics.compute_cost` reads it.

The runs repeat the batch-size-1 runs of `full_coverage_seeded` (90 evaluations, the same
initial design) on all six datasets, with seed 0. Each run was one process, alone on the
machine (AMD EPYC 9354, 4 CPU threads), on one of two devices:

- `cpu`: the GP, the TFM and the acquisition run on the CPU.
- `cuda`: the GP, the TFM and the acquisition run on one NVIDIA A30 GPU, called in the run
  process, not through a model server.

Each run used one of two settings of glibc's memory allocator (`malloc`):

- `default`: glibc's defaults. All six datasets have these runs, and they give the times.
  With these defaults, glibc keeps the memory that the TFM forward passes free on the
  CPU, so the RSS of a TFM run on `cpu` grows at each iteration (by about 43 MiB on
  `minot_ir_borylation`). This memory is not in use by the model.
- `trim`: `MALLOC_MMAP_THRESHOLD_=131072` and `MALLOC_TRIM_THRESHOLD_=131072`, so glibc
  returns freed memory to the operating system. Only `minot_ir_borylation` has these runs.
  Their RSS is the memory that the model needs. Their times are not representative: the
  returns make the TFM runs on `cpu` slower (TabICL 1.3×, TabPFN 2.1×).

On `minot_ir_borylation`, the `default` runs were run again to add `rss_mb` and
`rss_iter_peak_mb`: `peak_rss_mb` is the peak since the process started, so it hides the
peak of one iteration. GP-BO on `cuda` has three `default` runs: `olympus_suzuki` and
`minot_ir_borylation` with seed 0, and `shields_direct_arylation` with seed 90. On all
three, the GP is slower on the GPU than on the CPU. All other runs have seed 0.

`compute_cost.parquet`:

| Column | Type | Meaning |
|---|---|---|
| `method` | string | `gp-bo`, `tabicl` or `tabpfn` |
| `device` | string | `cpu` or `cuda` |
| `malloc` | string | `default` or `trim`: the setting of glibc's allocator (see above) |
| `dataset_id` | string | The dataset |
| `seed` | int | The seed of the run |
| `iteration` | int | From 0 to 89 |
| `phase` | string | `initial_design` (random rows, no model) or `model_guided` |
| `wall_time_s` | float | Clock time of the selection of the batch: model fit or forward pass, and acquisition |
| `cpu_time_s` | float | CPU time of the same step, summed over all threads of the process |
| `peak_rss_mb` | float | The most RAM that the process used, from its start to the end of this iteration (MiB) |
| `gpu_peak_mb` | float | The most GPU memory that torch allocated in this iteration (MiB). Empty on `cpu` |
| `rss_mb` | float | The RAM in use at the end of this iteration (MiB). Only on `minot_ir_borylation`, else empty |
| `rss_iter_peak_mb` | float | The highest RAM in use during this iteration, read every 5 ms (MiB). Only on `minot_ir_borylation`, else empty |

`runs.csv` has one row per run, with `method`, `device`, `malloc`, `dataset_id`, `seed`
and `threads`. Its `wall_time_s`, `cpu_time_s` and `peak_rss_mb` are for the whole process,
as GNU `time` measured them: they include Python start-up, the dataset download and the
model load. Its `gpu_peak_mb` is the largest value of the run in `compute_cost.parquet`.

The code that made these runs is not in this repository, as for the results files.
