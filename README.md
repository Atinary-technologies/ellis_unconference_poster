<p align="center">
  <a href="https://www.atinary.com"><img src="assets/atinary_logo.png" alt="Atinary Technologies" height="96"></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://ellis.eu"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ellis_logo_dark.png">
    <img src="assets/ellis_logo.png" alt="ELLIS" height="96">
  </picture></a>
</p>

# Can Tabular Foundation Models Replace Gaussian Processes in Bayesian Reaction Optimization?

Poster presented at the ELLIS UnConference, Paris, on 8 December 2026.
Interactive dashboard: https://atinary-technologies.github.io/ellis_unconference_poster/

<p>
  <a href="https://atinary-technologies.github.io/ellis_unconference_poster/"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/dashboard_dark.png">
    <img src="assets/dashboard_light.png" alt="The dashboard: best-seen curves of the 8 methods over the 6 datasets, with a table of the values at iteration 90">
  </picture></a>
</p>

This repository holds the raw results of a benchmark. The benchmark compares pretrained tabular foundation models (TFMs) with a Gaussian process (GP) as the surrogate model of Bayesian optimization (BO) on experimental chemistry datasets. The repository also holds the code that computes the metrics, builds the interactive dashboard and draws the poster figures.

**It does not include the code that ran the BO loops.**

## Setup

Each run optimizes one dataset. During a run, the optimizer can only propose conditions that the dataset measured and it reads the measured value as the outcome (pool-based BO). The runs differ only in the surrogate model, which we are comparing here.

| Method | Surrogate |
|---|---|
| GP-BO | Mixed-space GP (Hamming kernel on categorical parameters, Matérn on numerical ones), refitted at each iteration |
| Random search | None: uniform draws from the unexplored conditions |
| TabICL-BO | TabICL 2.2.0 (INRIA) |
| TabPFN-BO | TabPFN 3.5 (Prior Labs, `tabpfn` 9.0.0) |
| TabFM-BO | TabFM v1.0.0 (Google) |
| Mitra-BO | Mitra-v2 (Amazon), zero-shot through AutoGluon 1.5.0 |
| Kumo-BO | Kumo Tabular, large (NVIDIA) |
| LimiX-BO | LimiX-16M (Stable AI) |

- **Datasets:** 6 published reaction-optimization datasets. `data/datasets/datasets.csv` gives the reference, the source and the license of each dataset.
- **Budget:** 90 evaluations per run, at batch size 1 (90 iterations) and at batch size 3 (30 iterations). 50 seeds per method, dataset and batch size: 4,800 runs.
- **Initial design:** `max(2, number of parameters)` conditions drawn at random, rounded up to a full batch. For one dataset, batch size and seed, all methods start from the same conditions. Thus the methods can be compared seed by seed.
- **Acquisition:** q-log noisy expected improvement over all unexplored conditions.
- **TFM surrogates** are off-the-shelf models. Observations are passed in context. Their posterior is an independent Gaussian for each condition. `data/results/methods.csv` gives the details of each method.

Two more experiments comparing GP-BO, TabICL-BO, TabPFN-BO and random search, at batch size 1, over 20 seeds:
- **Initial data size:** 1 to 4 samples per searched parameter (1×D to 4×D).
- **Observation noise:** the surrogates see the measured value plus Gaussian noise. The standard deviation of the noise is 0.1, 0.25, 0.5 or 1 times the standard deviation of the dataset's objective.

`data/README.md` describes each results file, each column and the checks of the loader.

### Limits of reproducibility

- The BO loop ran on CPU. The TFM forward passes ran on one NVIDIA A30 GPU, and used common model servers. Thus, the `compute_time_s` column of the results also includes the wait for a shared model -> do not use it to compare time or compute cost. **The figures of time and memory use separate runs, made only for this measure (see [Compute cost](#compute-cost)).**
- Each TFM library got the seed of the run. Before each model-guided iteration, the BO loop seeded the global random generator of torch from the seed of the run and the number of observations. The GP fit and the acquisition use this generator.

## Layout

```
data/                the datasets, the results and the compute-cost runs (see data/README.md)
bo_metrics/          the loader, the metrics and the dashboard (see bo_metrics/README.md)
poster/              the code of the poster figures, and the figures (see poster/README.md)
preprocessing/       one script per dataset, which makes its file from the published source
tests/               the tests of bo_metrics and poster
assets/              the logos and the dashboard screenshots of this README, in light and dark versions
.github/workflows/   the workflow that publishes the dashboard on GitHub Pages
```

## Build the dashboard and the poster figures

Install [uv](https://docs.astral.sh/uv/) (Python 3.12 or newer). Then, in the repository:

```bash
uv sync
uv run python -m bo_metrics     # the dashboard: site/index.html
uv run python -m poster         # the poster figures: poster/figures/
```

Open `site/index.html` in a browser. The page needs no server and no internet connection.
It has one tab for each comparison:

| Tab | Methods |
|---|---|
| Optimization performance | All 8 methods, at batch sizes 1 and 3 |
| Initial data size | GP-BO, TabICL-BO and TabPFN-BO with 1×D to 4×D, and random search |
| Observation noise | GP-BO, TabICL-BO, TabPFN-BO and random search at each noise level, and without noise |

On each tab, you can select the metric, the batch size, the methods and the iteration. You can also see the charts per dataset and the details of each dataset. On the last two tabs, the nAUC can also show as box plots. The two metrics are:

- **Best seen** (`bo_metrics/best_seen.py`): the best objective value seen so far.
- **Top-5% rows found** (`bo_metrics/top_5_percent.py`): the share of the dataset's top-5% rows found so far.

`bo_metrics/README.md` tells how the curves are summarized: the median and the IQR, the bootstrap interval, and the normalized area under the curve (nAUC).

At each push to `main`, the workflow `.github/workflows/dashboard.yml` runs the tests, builds the dashboard and publishes it on GitHub Pages.

## Compute cost

```bash
uv run python -m bo_metrics.compute_cost     # figures/compute_cost/
```

This module reads `data/compute_cost/`: the time and memory of one BO iteration of GP-BO,
TabICL-BO and TabPFN-BO, on CPU and on GPU. The dashboard does not show these measures.

The runs were made only for this measure. `data/README.md` describes them.

- They repeat the batch-size-1 runs of the six datasets, with a single seed 0. `data/README.md` lists the exceptions.
- Each run was one process, alone on the machine (AMD EPYC 9354, 4 CPU threads). It used either the CPU or one A30 GPU, with no shared model server.
- For time constraint reasons, we ran only one seed per dataset for this figure. We believe the current figure's result is representative of the typical behavior.

**The files.** The module writes two figures, as PNG and SVG, and `summary.csv`.

- `compute_cost`: one panel per measure, with one point per dataset.
  - The wall time and the CPU time per iteration: the median over the model-guided iterations of the run.
  - The peak RAM and the peak GPU memory of the run.
  - A solid line with filled markers is the CPU. A dashed line with open markers is the GPU.
- `iterations_minot_ir_borylation`: the latency and the peak memory of each model-guided iteration on one dataset.
  - On the GPU, the memory is the highest RAM in use during the iteration, plus the GPU memory that torch allocated in it.
  - The figure shows GP-BO on the CPU only. On the GPU, GP-BO is slower and needs more memory: 2.4 s and 1.8 GiB per iteration, against 1.1 s and 1.04 GiB on the CPU.
- `summary.csv`: the numbers of the `compute_cost` figure.

**The memory allocator.** glibc can keep freed memory, so two settings give two measures.

- The times and `compute_cost` use glibc's default allocator. With it, the peak RAM of a TFM on the CPU includes freed memory that glibc keeps. Thus it is more than the model needs.
- The memory of `iterations_minot_ir_borylation` comes from runs where glibc returns freed memory to the operating system. Thus it is the memory that each model needs.

## Rebuild a dataset

Each dataset has a script in `preprocessing/`. Each script downloads its source at a fixed version, checks its hash, and writes its file again in `data/datasets/`:

```bash
uv run preprocessing/build_shields_direct_arylation.py
```

## Check the code

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Authors and contact

This repository is the work of Atinary Technologies. For questions, contact the authors:

- Rayan Daod Nathoo: rdaod@atinary.com
- Samuel Belko: sbelko@atinary.com
- Mahrokh Boroujeni: mboroujeni@atinary.com

## License

- The code is under the MIT license (see `LICENSE`). The copyright holder is Atinary Technologies.
- The datasets keep the licenses of their sources. `data/datasets/datasets.csv` lists them.
