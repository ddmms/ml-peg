"""Tests for the Ca2+ in water benchmark analysis."""

from __future__ import annotations

import json
from pathlib import Path

from ase import Atoms
from ase.io import write
import numpy as np
import pytest

from ml_peg.analysis.aqueous_solutions.ca_water import analyse_ca_water as analysis
from ml_peg.analysis.utils.timeseries import TimeSeriesEstimate, bootstrap_metric

BOX = 12.0  # Å


def shell_frames(n_frames: int, n_shell: int = 6) -> list[Atoms]:
    """
    Build frames of a Ca ion with a shell of O atoms about 2.4 Å away.

    Parameters
    ----------
    n_frames
        Number of frames.
    n_shell
        Number of O atoms in the shell.

    Returns
    -------
    list[Atoms]
        Periodic frames with Ca at the box centre, plus one distant O and one H.
    """
    rng = np.random.default_rng(0)
    centre = np.full(3, BOX / 2)
    frames = []
    for _ in range(n_frames):
        directions = rng.normal(size=(n_shell, 3))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        shell = centre + rng.normal(2.4, 0.05, n_shell)[:, None] * directions
        positions = [centre, *shell, [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]]
        symbols = "Ca" + "O" * (n_shell + 1) + "H"
        frames.append(Atoms(symbols, positions=positions, cell=[BOX] * 3, pbc=True))
    return frames


def test_ca_o_distances_use_minimum_image():
    """An O atom across the periodic boundary is found close to Ca."""
    atoms = Atoms(
        "CaO", positions=[[0.5, 6, 6], [11.5, 6, 6]], cell=[BOX] * 3, pbc=True
    )
    distances = analysis.ca_o_distances([atoms])
    assert distances.shape == (1, 1)
    assert distances[0, 0] == pytest.approx(1.0)


def test_running_cn_counts_the_shell():
    """The running coordination number reaches the shell size past the shell."""
    frames = shell_frames(20)
    distances = analysis.ca_o_distances(frames)
    r, g_r, running_cn = analysis.ca_o_rdf_and_running_cn(distances, BOX**3, BOX / 2)
    assert r[np.argmax(g_r)] == pytest.approx(2.4, abs=0.05)
    assert running_cn[np.searchsorted(r, 2.0)] == 0
    assert running_cn[np.searchsorted(r, 3.0)] == pytest.approx(6)


def test_first_minimum_finds_the_dip_after_the_peak():
    """The first minimum is the dip after the first peak, not the global minimum."""
    r = np.arange(0.01, 6.0, analysis.CN_BIN_WIDTH)
    g_r = (
        1
        + 4 * np.exp(-(((r - 2.4) / 0.15) ** 2))
        - 0.6 * np.exp(-(((r - 3.2) / 0.3) ** 2))
    )
    assert analysis.first_minimum(r, g_r) == pytest.approx(3.2, abs=0.05)


def test_analyse_trajectory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A complete trajectory gives the shell's coordination number and both RDFs."""
    monkeypatch.setattr(analysis, "RUN_STEPS", 10 * analysis.TRAJ_EVERY)
    traj = tmp_path / "md-traj.extxyz"
    write(traj, shell_frames(10))

    with pytest.warns(RuntimeWarning):  # too few frames for a reliable uncertainty
        result = analysis.analyse_trajectory(traj, label="test")

    assert result["cn"].mean == pytest.approx(6.0)
    assert 2.4 < result["r_cut"] < 2.4 + analysis.MIN_SEARCH_RANGE
    assert set(result["rdfs"]) == {"Ca-O", "Ca-H"}


def test_analyse_trajectory_rejects_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A trajectory shorter than the production run is rejected."""
    monkeypatch.setattr(analysis, "RUN_STEPS", 10 * analysis.TRAJ_EVERY)
    traj = tmp_path / "md-traj.extxyz"
    write(traj, shell_frames(5))
    with pytest.raises(ValueError, match="Incomplete trajectory"):
        analysis.analyse_trajectory(traj, label="test")


def test_outdated_reference_is_rejected():
    """Reference JSON is read back only if it has the current version."""
    with pytest.warns(RuntimeWarning):  # too few frames for a reliable uncertainty
        result = analysis.analyse_frames(shell_frames(10), label="test")
    data = json.loads(json.dumps(analysis.reference_to_json(result)))
    assert analysis.reference_from_json(data)["cn"] == result["cn"]

    data["version"] = analysis.REFERENCE_VERSION - 1
    with pytest.raises(ValueError, match="reference version"):
        analysis.reference_from_json(data)
    del data["version"]  # as written before versions were added
    with pytest.raises(ValueError, match="reference version None"):
        analysis.reference_from_json(data)


@pytest.mark.parametrize(
    "data", [[], {"version": analysis.REFERENCE_VERSION, "rdfs": []}]
)
def test_malformed_reference_skips(
    data: list | dict,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Valid JSON without the expected objects skips the analysis."""
    monkeypatch.setattr(analysis, "DATA_PATH", tmp_path)
    monkeypatch.setattr(analysis, "REFERENCE_DATA", {"test": "reference.json"})
    (tmp_path / "reference.json").write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(pytest.skip.Exception, match="AttributeError"):
        analysis.references.__wrapped__()


def test_cn_error_and_confidence_interval():
    """The CN error is |model - reference|, and its interval contains it."""
    cn = TimeSeriesEstimate(mean=6.5, sem=0.05, n_eff=200.0, ci_95=0.1)
    error = bootstrap_metric(analysis.absolute_error, [7.0], [cn], ref_sigma_1sd=[0.04])
    assert error.value == pytest.approx(0.5)
    assert error.ci_low < 0.5 < error.ci_high


def test_rdf_score():
    """Identical RDFs score 100, and a shifted RDF scores less."""
    r = np.linspace(0.1, 6.0, 150)
    peak = 1 + 5 * np.exp(-((r - 2.4) ** 2) / 0.02)
    shifted = 1 + 5 * np.exp(-((r - 2.6) ** 2) / 0.02)
    reference = {"Ca-O": (r, peak), "Ca-H": (r, np.ones_like(r))}
    model = {"Ca-O": (r, shifted), "Ca-H": (r, np.ones_like(r))}

    assert analysis.rdf_score(reference, reference) == pytest.approx(100.0)
    assert analysis.rdf_score(reference, model) < 100.0
