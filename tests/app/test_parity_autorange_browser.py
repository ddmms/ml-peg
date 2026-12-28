"""Verify the parity-line autorange asset against Plotly rendered in Chromium."""

from __future__ import annotations

import json
from pathlib import Path

import plotly.graph_objects as go
import pytest

from ml_peg.app.utils.plot_helpers import add_parity_line, parity_limits

ASSET = (
    Path(__file__).resolve().parents[2]
    / "ml_peg/app/data/ui/utils/parity_line_autorange.js"
)

# Index of the y=x guide, added after the two model traces
GUIDE = 2


def build_figure() -> go.Figure:
    """
    Build a two-model parity figure with the guide and clip the asset expects.

    Returns
    -------
    go.Figure
        Figure with `model_a` spanning a tenth of `model_b`'s range.
    """
    fig = go.Figure(
        [
            go.Scatter(name="model_a", x=[0.0, 10.0], y=[0.0, 10.0], mode="markers"),
            go.Scatter(name="model_b", x=[0.0, 100.0], y=[0.0, 100.0], mode="markers"),
        ]
    )
    add_parity_line(fig)
    return fig


def render(page, fig: go.Figure) -> None:
    """
    Draw `fig` in the page and bind the asset to it.

    Parameters
    ----------
    page
        Playwright page fixture.
    fig
        Figure to render.
    """
    page.set_content('<div id="plot"></div>')
    from plotly.offline import get_plotlyjs

    page.add_script_tag(content=get_plotlyjs())
    page.evaluate(
        '(fig) => Plotly.newPlot("plot", fig.data, fig.layout)',
        json.loads(fig.to_json()),
    )
    page.add_script_tag(path=str(ASSET))
    # The asset binds on first pointer contact rather than up front
    page.evaluate(
        '() => document.getElementById("plot")'
        '.dispatchEvent(new PointerEvent("pointerover", {bubbles: true}))'
    )


def hide_model_b(page, expected: list[float]) -> None:
    """
    Hide `model_b` with the legend and wait for the guide to be rescaled.

    Parameters
    ----------
    page
        Playwright page fixture.
    expected
        Limits the guide is expected to span once rescaled.
    """
    page.evaluate('() => Plotly.restyle("plot", {visible: ["legendonly"]}, [1])')
    page.wait_for_function(
        """([expected, guide]) => {
            const x = document.getElementById("plot").data[guide].x;
            return Math.abs(x[0] - expected[0]) < 1e-9
                && Math.abs(x[1] - expected[1]) < 1e-9;
        }""",
        arg=[expected, GUIDE],
    )


def axis_range(page, axis: str) -> list[float]:
    """
    Get the range Plotly has resolved for an axis.

    Parameters
    ----------
    page
        Playwright page fixture.
    axis
        Axis name below ``_fullLayout``, such as ``"xaxis"``.

    Returns
    -------
    list[float]
        Resolved axis range.
    """
    return page.evaluate(
        '(axis) => document.getElementById("plot")._fullLayout[axis].range.slice()',
        axis,
    )


def test_hiding_a_model_moves_the_guide_and_the_clip(page):
    """Both ends and the autorange clip follow the models left visible."""
    render(page, build_figure())

    # Padding has to agree with the Python helper, or the ends move on every
    # toggle and the asset's no-op early return never fires
    expected = parity_limits(
        go.Figure([go.Scatter(x=[0.0, 10.0], y=[0.0, 10.0], mode="markers")])
    )
    assert expected == [-0.5, 10.5]

    hide_model_b(page, expected)

    # Without the clip moving too, Plotly would autorange past the guide's ends
    # by a pixel-sized margin and the guide would stop short of the corners
    for axis in ("xaxis", "yaxis"):
        assert axis_range(page, axis) == expected


def test_hiding_a_model_keeps_a_zoom(page):
    """A toggle rescales the guide without discarding the user's zoom."""
    render(page, build_figure())
    page.evaluate(
        '() => Plotly.relayout("plot", {"xaxis.range": [0, 5], "yaxis.range": [0, 5]})'
    )

    hide_model_b(page, [-0.5, 10.5])

    # The clip the toggle writes bounds autoranging only, so a zoomed axis must
    # keep the range it was given rather than snapping back to the data
    for axis in ("xaxis", "yaxis"):
        assert axis_range(page, axis) == [0, 5]


def test_single_valued_plot_leaves_the_guide_alone(page):
    """A degenerate span pads as the Python helper does, so nothing moves."""
    fig = go.Figure(
        [
            go.Scatter(name="model_a", x=[4.0, 4.0], y=[4.0, 4.0], mode="markers"),
            go.Scatter(name="model_b", x=[4.0, 4.0], y=[4.0, 4.0], mode="markers"),
        ]
    )
    lims = add_parity_line(fig)
    assert lims == [3.8, 4.2]
    render(page, fig)

    page.evaluate('() => Plotly.restyle("plot", {visible: ["legendonly"]}, [1])')
    # The remaining model spans the same single value, so the guide must not move
    page.wait_for_timeout(200)
    assert (
        page.evaluate(
            '(guide) => document.getElementById("plot").data[guide].x.slice()', GUIDE
        )
        == lims
    )


def test_hiding_a_model_keeps_error_bars_visible(page):
    """Error bars of the models left visible stay inside the guide and the clip."""
    fig = go.Figure(
        [
            go.Scatter(
                name="model_a",
                x=[0.0, 10.0],
                y=[0.0, 10.0],
                error_y={"array": [1.0, 2.0]},
                mode="markers",
            ),
            go.Scatter(name="model_b", x=[0.0, 100.0], y=[0.0, 100.0], mode="markers"),
        ]
    )
    add_parity_line(fig)
    render(page, fig)

    # Must agree with the Python helper, which includes the error bar ends
    expected = parity_limits(go.Figure([fig.data[0]]))
    # Error bar ends at -1 and 12, padded by 5 % of the span
    assert expected == pytest.approx([-1.65, 12.65])

    hide_model_b(page, expected)
    for axis in ("xaxis", "yaxis"):
        assert axis_range(page, axis) == expected
