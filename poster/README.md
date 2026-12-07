# Poster figures

This folder holds the code of the poster figures, and the figures in `figures/`. To make
the figures again, run this command in the repository:

```bash
uv run python -m poster
```

The command writes each figure as PNG and SVG, with a transparent background. Each figure
has the size of its place on the poster (see `style.py`). The figures show the runs at
batch size 1.

| Figure | Module | What it shows |
|---|---|---|
| `tfm_in_bo_best_seen_curves` | `curves.py` | Best seen, as the gap to the best value, for all 8 methods |
| `tfm_in_bo_top_5_percent_curves` | `curves.py` | Top-5% rows found, for all 8 methods and the theoretical maximum |
| `initial_design_best_seen_nauc_boxes` | `nauc_boxes.py` | 1 − nAUC of best seen at iteration 90, for each initial-design size |
| `initial_design_top_5_percent_nauc_boxes` | `nauc_boxes.py` | nAUC of top-5% rows found at iteration 90, for each initial-design size |
| `observation_noise_best_seen_nauc_boxes` | `nauc_boxes.py` | 1 − nAUC of best seen at iteration 90, for each noise level |
| `observation_noise_top_5_percent_nauc_boxes` | `nauc_boxes.py` | nAUC of top-5% rows found at iteration 90, for each noise level |

Each figure shows the values of a dashboard chart:

- A curve figure is the chart "Across datasets" (Median, IQR) of the "Optimization performance" tab.
- A box figure is the chart "nAUC box plots" over datasets of its tab, at iteration 90,
  without the box of random search.

The poster code computes these values with the functions of `bo_metrics`. The tests in
`tests/test_poster.py` check that the poster values and the dashboard values agree.
