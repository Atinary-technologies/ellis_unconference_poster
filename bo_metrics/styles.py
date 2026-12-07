"""The color, line style and legend order of each method, for the dashboard and the poster.

The six TFMs use the Okabe-Ito palette (Okabe and Ito, 2008), without its yellow, which is
too light on white. This palette stays distinct for the usual types of color blindness.
The two reference methods have no hue: GP-BO is black, and random search is grey and
dashed. In the initial-design and observation-noise comparisons, each method keeps the
color of its model. A larger design or noise level gets a lighter tint of that color.
"""

from __future__ import annotations

import dataclasses

from bo_metrics.data import INITIAL_DESIGN_SIZES, NOISE_LEVELS, initial_design_method, noise_method

# The method that no run made: the most that a run can reach, for a metric with such a
# bound. bo_metrics.curve_metric adds its curves.
THEORETICAL_MAX = "theoretical-max"
THEORETICAL_MAX_LABEL = "Theoretical maximum"
# The method that the dashboard tables highlight, as the reference for the other methods.
BASELINE = "gp-bo"

WHITE = "#FFFFFF"
# The background of the dashboard charts in the dark theme. A tint of a dark-theme color
# goes toward it, as a tint of a light-theme color goes toward white.
DARK_BACKGROUND = "#00143C"
# The share of the background that a tint mixes into the color of a model: one share for
# each initial-design size (k samples per parameter, k×D), and one for each noise level.
INITIAL_DESIGN_TINTS = dict(zip(INITIAL_DESIGN_SIZES, (0.0, 0.3, 0.5, 0.7), strict=True))
NOISE_TINTS = dict(zip(NOISE_LEVELS, (0.2, 0.35, 0.5, 0.7), strict=True))


@dataclasses.dataclass(frozen=True)
class LineStyle:
    """How the charts draw a method.

    Attributes:
        color: The color of the line and of the band, as ``"#RRGGBB"``.
        linestyle: The line style in matplotlib notation: ``"-"``, ``"--"`` or ``":"``.
        band: ``"fill"`` to fill the band, or ``"edges"`` to draw only its two edges.
        dark_color: The color in the dark theme of the dashboard, or None to keep ``color``.
            Only the methods without a hue need it: black or grey does not show on a dark page.
    """

    color: str
    linestyle: str = "-"
    band: str = "fill"
    dark_color: str | None = None


def mix_colors(color: str, other: str, other_share: float) -> str:
    """Return ``color`` mixed with ``other_share`` of ``other``: 0 gives ``color``, 1 gives ``other``."""
    pairs = ((int(color[i : i + 2], 16), int(other[i : i + 2], 16)) for i in (1, 3, 5))
    return "#" + "".join(f"{round(c + other_share * (o - c)):02X}" for c, o in pairs)


def _tinted_styles(style: LineStyle, share_by_method: dict[str, float]) -> dict[str, LineStyle]:
    """Return a copy of ``style`` for each method ID, with its colors tinted by the share of the method."""
    return {
        method: dataclasses.replace(
            style,
            color=mix_colors(style.color, WHITE, share),
            dark_color=None if style.dark_color is None else mix_colors(style.dark_color, DARK_BACKGROUND, share),
        )
        for method, share in share_by_method.items()
    }


def _initial_design_styles(model: str, style: LineStyle) -> dict[str, LineStyle]:
    """Return the style of ``model`` with each initial-design size, for example ``gp-bo-init-2xd``."""
    return _tinted_styles(style, {initial_design_method(model, k): s for k, s in INITIAL_DESIGN_TINTS.items()})


def _noise_styles(model: str, style: LineStyle) -> dict[str, LineStyle]:
    """Return the style of ``model`` at each noise level, for example ``gp-bo-noise-0.5``."""
    return _tinted_styles(style, {noise_method(model, level): s for level, s in NOISE_TINTS.items()})


GP_STYLE = LineStyle("#000000", dark_color="#F2F3F5")
RANDOM_STYLE = LineStyle("#666666", "--", dark_color="#A3A9B3")
TABICL_STYLE = LineStyle("#0072B2")
TABPFN_STYLE = LineStyle("#009E73")

# The keys are in legend order: the bound, the two references, the TFMs, then the methods of
# the initial-design and observation-noise comparisons.
METHOD_STYLES = {
    THEORETICAL_MAX: LineStyle("#999999", ":", band="edges", dark_color="#8A919C"),
    "gp-bo": GP_STYLE,
    "random": RANDOM_STYLE,
    "tabicl": TABICL_STYLE,
    "tabpfn": TABPFN_STYLE,
    "tabfm": LineStyle("#E69F00"),
    "mitra": LineStyle("#56B4E9"),
    "kumo": LineStyle("#CC79A7"),
    "limix": LineStyle("#D55E00"),
    **_initial_design_styles("gp-bo", GP_STYLE),
    initial_design_method("random", INITIAL_DESIGN_SIZES[0]): RANDOM_STYLE,
    **_initial_design_styles("tabicl", TABICL_STYLE),
    **_initial_design_styles("tabpfn", TABPFN_STYLE),
    **_noise_styles("gp-bo", GP_STYLE),
    **_noise_styles("random", RANDOM_STYLE),
    **_noise_styles("tabicl", TABICL_STYLE),
    **_noise_styles("tabpfn", TABPFN_STYLE),
}


def ordered_methods(methods: set[str] | list[str]) -> list[str]:
    """Return ``methods`` in legend order.

    Raises:
        KeyError: If a method has no style in ``METHOD_STYLES``.
    """
    unknown = set(methods) - set(METHOD_STYLES)
    if unknown:
        msg = f"Add a style for {sorted(unknown)} to METHOD_STYLES"
        raise KeyError(msg)
    return [method for method in METHOD_STYLES if method in set(methods)]
