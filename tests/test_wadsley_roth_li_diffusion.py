"""Tests for the Wadsley-Roth Li diffusion benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml_peg.analysis.nebs.wadsley_roth_li_diffusion import (
    analyse_wadsley_roth_li_diffusion as analysis,
)
from ml_peg.app.nebs.wadsley_roth_li_diffusion import (
    app_wadsley_roth_li_diffusion as app,
)


def test_barriers_and_reaction_energy() -> None:
    """Barriers are measured from each end of the band to its highest image."""
    # Start = -1854.281, highest = -1853.454, end = -1854.281
    energies = np.array(
        [
            -1854.281,
            -1854.100,
            -1853.692,
            -1853.454,
            -1853.591,
            -1853.894,
            -1854.190,
            -1854.281,
        ]
    )

    result = analysis.get_quantities(energies)

    assert np.isclose(result["forward"], 0.827)
    assert np.isclose(result["reverse"], 0.827)
    assert np.isclose(result["reaction_energy"], 0)


def test_clicked_point_selects_image() -> None:
    """The point's number along the hop gives the matching image number."""
    hop = {"n_images": 9}

    assert app.get_geometry({"pointNumber": 0}, hop)["image_index"] == 0
    assert app.get_geometry({"pointNumber": 4}, hop)["image_index"] == 4
    assert app.get_geometry({"pointNumber": 8}, hop)["image_index"] == 8


def test_no_hop_selected() -> None:
    """No structures are shown before a hop is selected."""
    assert app.get_geometry({"pointNumber": 4}, None) is None


@pytest.mark.parametrize("content", ["{}", '{"models": {}}', '{"models": {'])
def test_unreadable_plot_data(
    content: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Incomplete or invalid plot data gives a warning, rather than stopping the app."""
    path = tmp_path / "interactive.json"
    path.write_text(content, encoding="utf8")
    monkeypatch.setattr(app, "SCATTER_PATH", path)

    # The app itself is not needed, as registration stops before using it
    with pytest.warns(UserWarning, match="Skipping unreadable"):
        app.WadsleyRothLiDiffusionApp.register_callbacks(None)
