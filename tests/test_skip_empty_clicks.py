"""Test that scatter callbacks can ignore an empty click."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

from dash.exceptions import PreventUpdate
import pytest

from ml_peg.app.utils import build_callbacks


@pytest.fixture
def callbacks(monkeypatch) -> list:
    """
    Capture registered callbacks instead of registering them with Dash.

    Parameters
    ----------
    monkeypatch
        Pytest fixture to patch the Dash helpers.

    Returns
    -------
    list
        Callback functions, in the order they were registered.
    """
    captured = []

    def register(*args, **kwargs):
        def capture(func):
            captured.append(func)
            return func

        return capture

    monkeypatch.setattr(build_callbacks, "callback", register)
    for name in (
        "_register_point_highlight",
        "register_plot_download_callbacks",
        "register_plot_settings_callbacks",
    ):
        monkeypatch.setattr(build_callbacks, name, Mock())
    return captured


@pytest.mark.parametrize("skip", [False, True])
def test_plot_from_scatter_files_empty_click(callbacks, tmp_path: Path, skip: bool):
    """An empty click shows the hint, or leaves the plot as it is if skipped."""
    build_callbacks.plot_from_scatter_files(
        "scatter", "plot", tmp_path, skip_empty_clicks=skip
    )
    if skip:
        with pytest.raises(PreventUpdate):
            callbacks[0](None)
    else:
        assert callbacks[0](None).children == build_callbacks.POINT_HINT


@pytest.mark.parametrize("skip", [False, True])
def test_struct_from_scatter_empty_click(callbacks, skip: bool):
    """An empty click clears the structure, or leaves it as it is if skipped."""
    build_callbacks.struct_from_scatter(
        "scatter", "struct", {"box": "box.xyz"}, skip_empty_clicks=skip
    )
    if skip:
        with pytest.raises(PreventUpdate):
            callbacks[0](None)
    else:
        assert callbacks[0](None).children is None
