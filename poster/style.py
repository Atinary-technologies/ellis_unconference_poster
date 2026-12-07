"""The look of the poster figures, and the function that saves them.

Each figure goes into its place on the poster at 100%, and has square axes. The sizes
below (fonts, lines, ticks) are the sizes of the design at ``DESIGN_WIDTH_PT``. ``SCALE``
makes them smaller, so that the saved figure has the size of its place. Thus a vector
editor that does not scale stroke widths shows the line widths of the design.
"""

from __future__ import annotations

import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.use("Agg")

FIGURES_DIR = pathlib.Path(__file__).resolve().parent / "figures"
# The poster shows the runs at batch size 1.
BATCH_SIZE = 1

# The sizes are in points (1/72 inch). DESIGN_WIDTH_PT is the width of a figure in the
# design of the poster. POSTER_WIDTH_PT and POSTER_HEIGHT_PT are the size of the place of a
# figure on the printed poster.
DESIGN_WIDTH_PT = 512.39952
POSTER_WIDTH_PT = 141.316
POSTER_HEIGHT_PT = 134.036
SCALE = POSTER_WIDTH_PT / DESIGN_WIDTH_PT
FIGURE_SIZE_IN = (POSTER_WIDTH_PT / 72, POSTER_HEIGHT_PT / 72)
# The PNG keeps the pixel size of the design at 300 dpi.
PNG_DPI = 300 / SCALE
LINE_WIDTH = 2.6 * SCALE
MAJOR_GRID_WIDTH = 0.8 * SCALE
MINOR_GRID_WIDTH = 0.4 * SCALE
GRID_COLOR = "#cccccc"

DESIGN_SIZES = {
    "font.size": 15,
    "axes.labelsize": 16,
    "legend.fontsize": 13,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "axes.linewidth": 1.2,
    "axes.labelpad": 4.0,
    "lines.linewidth": 1.6,
    "grid.linewidth": 0.8,
    "figure.constrained_layout.w_pad": 0.04167,
    "figure.constrained_layout.h_pad": 0.04167,
    **{f"{axis}tick.major.size": 3.5 for axis in "xy"},
    **{f"{axis}tick.minor.size": 2.0 for axis in "xy"},
    **{f"{axis}tick.major.width": 0.8 for axis in "xy"},
    **{f"{axis}tick.minor.width": 0.6 for axis in "xy"},
    **{f"{axis}tick.major.pad": 3.5 for axis in "xy"},
    **{f"{axis}tick.minor.pad": 3.4 for axis in "xy"},
}
POSTER_RC_PARAMS = {
    **{key: size * SCALE for key, size in DESIGN_SIZES.items()},
    "grid.color": GRID_COLOR,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    # Save the text as outlines, so the figures do not need the fonts of the poster tool.
    "svg.fonttype": "path",
    # Give the same element IDs at each build, so that a new build of the same figure is the same file.
    "svg.hashsalt": "poster",
    "pdf.fonttype": 42,
}


def new_figure() -> tuple[plt.Figure, plt.Axes]:
    """Return a figure with the size of its place on the poster, and its square axes."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_IN, layout="constrained")
    ax.set_box_aspect(1)
    return fig, ax


def draw_grid(ax: plt.Axes, axis: str = "both") -> None:
    """Draw the major and the minor grid lines of ``axis`` (``"y"`` or ``"both"``)."""
    ax.grid(True, axis=axis, which="major", linewidth=MAJOR_GRID_WIDTH)
    ax.grid(True, axis=axis, which="minor", linewidth=MINOR_GRID_WIDTH, alpha=0.5)


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save ``fig`` as ``FIGURES_DIR/<name>.png`` and ``.svg``, with a transparent background, then close it."""
    FIGURES_DIR.mkdir(exist_ok=True)
    for file_format in ("png", "svg"):
        path = FIGURES_DIR / f"{name}.{file_format}"
        # Write no date into the file, so that a new build of the same figure is the same file.
        fig.savefig(path, dpi=PNG_DPI, transparent=True, metadata={"Date": None})
        print(f"Written {path}")
    plt.close(fig)
