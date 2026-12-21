"""Focused regression tests for shared calculation utilities."""

from __future__ import annotations

from pathlib import Path

from ase.build import bulk
import numpy as np
import pytest

from ml_peg.calcs.utils.strain import strained, voigt_strain_matrix
from ml_peg.calcs.utils.utils import extract_zip


def test_extract_zip_returns_parent_for_non_zip():
    """A raw file needs no extraction or disk access to resolve its directory."""
    filename = Path(__file__).with_name("example.extxyz")
    assert extract_zip(filename) == filename.parent


def test_voigt_strain_matrix_shear_is_engineering_strain():
    """Test shear components enter both off-diagonal entries at half magnitude."""
    shear = voigt_strain_matrix(3, 0.02)
    assert shear[1, 2] == pytest.approx(0.01)
    assert shear[2, 1] == pytest.approx(0.01)
    assert np.count_nonzero(shear) == 2
    normal = voigt_strain_matrix(0, 0.02)
    assert normal[0, 0] == pytest.approx(0.02)
    assert np.count_nonzero(normal) == 1


def test_strained_keeps_fractional_coordinates():
    """Test straining scales the atoms with the cell, leaving the input unchanged."""
    crystal = bulk("Si", "diamond", a=5.431, cubic=True)
    original_positions = crystal.positions.copy()
    deformed = strained(crystal, voigt_strain_matrix(4, 0.01))
    assert np.allclose(deformed.get_scaled_positions(), crystal.get_scaled_positions())
    assert not np.allclose(deformed.cell[:], crystal.cell[:])
    assert np.allclose(crystal.positions, original_positions)
