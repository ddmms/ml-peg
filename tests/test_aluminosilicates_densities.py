"""Regression tests for glass density restart and scoring."""

from __future__ import annotations

from unittest.mock import Mock

from ase import Atoms
from ase.io import write
import numpy as np
import pytest

from ml_peg.analysis.molecular_dynamics.aluminosilicates_densities import (
    analyse_aluminosilicates_densities as analysis,
)
from ml_peg.calcs.molecular_dynamics.aluminosilicates_densities import (
    calc_aluminosilicates_densities as calc,
)
from ml_peg.calcs.molecular_dynamics.aluminosilicates_densities.validation import (
    N_PRODUCTION_FRAMES,
)


@pytest.fixture
def replica(tmp_path, monkeypatch):
    """Set up one albite input and isolate all output and cached values."""
    monkeypatch.setattr(calc, "OUT_PATH", tmp_path)
    monkeypatch.setattr(calc, "download_s3_data", lambda **kwargs: tmp_path)
    monkeypatch.setattr(analysis, "CALC_PATH", tmp_path)
    monkeypatch.setattr(analysis, "OUT_PATH", tmp_path / "app")
    monkeypatch.setattr(analysis, "MODELS", ["mock"])
    inputs = tmp_path / "aluminosilicates_densities"
    inputs.mkdir()
    atoms = Atoms("Na27Al25Si83O217", cell=[17] * 3, pbc=True)
    write(inputs / "albite_start_seed0.xyz", atoms)
    folder = tmp_path / "mock" / "albite"
    folder.mkdir(parents=True)
    analysis.get_replica_densities.cache_clear()
    yield folder, atoms
    analysis.get_replica_densities.cache_clear()


@pytest.mark.parametrize(
    "problem",
    ["old_final", "old_frame", "no_cell", "nan_position", "short", "failed", "empty"],
)
def test_invalid_replica_is_retried_and_not_scored(replica, monkeypatch, problem):
    """A rejected replica must not be scored, displayed or skipped on restart."""
    folder, atoms = replica
    final = folder / "replica0_quenched.xyz"
    trajectory = folder / "replica0_03_hold_cold.extxyz"
    old = Atoms("Na25Al37Si74O216", cell=atoms.cell, pbc=True)
    frames = [atoms] * N_PRODUCTION_FRAMES
    frames[10] = atoms.copy()
    if problem == "old_frame":
        frames[10] = old
    elif problem == "no_cell":
        frames[10].set_cell([0, 0, 0])
    elif problem == "nan_position":
        frames[10].positions[0, 0] = np.nan
    elif problem == "short":
        frames.pop()
    write(trajectory, frames)
    if problem == "failed":
        atoms.info["failed"] = True
    write(final, old if problem == "old_final" else atoms)
    if problem == "empty":
        final.write_text("")

    assert np.isnan(analysis.get_replica_densities("mock", "albite")[0])
    analysis.copy_all_structures()
    assert not list(analysis.OUT_PATH.rglob("*.xyz"))
    simulate = Mock(return_value=atoms)
    monkeypatch.setattr(calc, "run_melt_quench", simulate)
    calc.test_aluminosilicates_densities(("mock", None), "albite", 0)
    simulate.assert_called_once()


def test_valid_replica_is_reused(replica, monkeypatch):
    """A valid replica contributes its mean density without running MD again."""
    folder, atoms = replica
    expanded = atoms.copy()
    expanded.set_cell([18] * 3)
    write(folder / "replica0_quenched.xyz", expanded)
    write(folder / "replica0_03_hold_cold.extxyz", [atoms] * 20 + [expanded])
    simulate = Mock()
    monkeypatch.setattr(calc, "run_melt_quench", simulate)
    calc.test_aluminosilicates_densities(("mock", None), "albite", 0)
    simulate.assert_not_called()
    expected = atoms.get_masses().sum() * 1.66054 * (20 / 17**3 + 1 / 18**3) / 21
    assert analysis.get_replica_densities("mock", "albite")[0] == pytest.approx(
        expected
    )
    assert np.isnan(analysis.compute_mae("mock", "albite"))
    analysis.copy_all_structures()
    assert len(list(analysis.OUT_PATH.rglob("*.xyz"))) == 1


@pytest.mark.parametrize(
    ("obsolete", "precision", "resume"),
    [
        (True, "low", False),
        (False, "low", True),
        (False, "high", False),
        (False, None, False),
    ],
)
def test_checkpoint_compatibility(replica, monkeypatch, obsolete, precision, resume):
    """Resume only a checkpoint matching the composition and requested precision."""
    folder, atoms = replica
    saved = Atoms("Na25Al37Si74O216", cell=atoms.cell) if obsolete else atoms.copy()
    if precision is not None:
        saved.info["precision"] = precision
    saved.info["stages_done"] = 1
    saved.positions[0, 0] = 3.0
    write(folder / "replica0_checkpoint.extxyz", saved)
    # Inspect the chosen state just before the first MD step.
    model = Mock()
    model.get_calculator.return_value = None
    monkeypatch.setattr(calc, "MaxwellBoltzmannDistribution", lambda *a, **kw: None)
    dynamics = Mock(side_effect=StopIteration)
    monkeypatch.setattr(calc, "NVTBerendsen", dynamics)
    monkeypatch.setattr(calc, "NPTBerendsen", dynamics)
    with pytest.raises(StopIteration):
        calc.run_melt_quench(atoms, model, folder / "replica0")
    model.get_calculator.assert_called_once_with(precision="low")
    chosen = dynamics.call_args.args[0]
    assert chosen.info["precision"] == "low"
    assert np.array_equal(chosen.numbers, atoms.numbers)
    assert chosen.positions[0, 0] == (3 if resume else 0)


def test_completed_high_precision_replica_warns(replica, monkeypatch):
    """Keep completed results and flag their previous precision."""
    folder, atoms = replica
    atoms.info["precision"] = "high"
    write(folder / "replica0_quenched.xyz", atoms)
    write(folder / "replica0_03_hold_cold.extxyz", [atoms] * N_PRODUCTION_FRAMES)
    simulate = Mock()
    monkeypatch.setattr(calc, "run_melt_quench", simulate)
    with pytest.warns(UserWarning, match="high precision"):
        calc.test_aluminosilicates_densities(("mock", None), "albite", 0)
    simulate.assert_not_called()
