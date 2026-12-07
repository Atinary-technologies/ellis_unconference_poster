"""Write all figures of the poster to ``poster/figures/``: ``uv run python -m poster``."""

import matplotlib.pyplot as plt

from bo_metrics.data import load_benchmark
from poster import curves, nauc_boxes, style

if __name__ == "__main__":
    benchmark = load_benchmark()
    with plt.rc_context(style.POSTER_RC_PARAMS):
        curves.write_curve_figures(benchmark)
        nauc_boxes.write_box_figures(benchmark)
