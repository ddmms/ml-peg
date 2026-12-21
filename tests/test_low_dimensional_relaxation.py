"""Unit tests for low-dimensional relaxation utilities."""

from __future__ import annotations

from ase import Atoms
import numpy as np
import pytest

from ml_peg.calcs.bulk_crystal.low_dimensional_relaxation.calc_low_dimensional_relaxation import (  # noqa: E501
    CELL_MASKS,
    get_area_per_atom,
    get_length_per_atom,
    set_vacuum_padding,
)


def test_get_area_per_atom() -> None:
    """Test get_area_per_atom for a simple 2D structure."""
    # 2-atom structure with 3x4 in-plane cell → area = 12, area/atom = 6
    atoms = Atoms("H2", positions=[[0, 0, 0], [1.5, 0, 0]], cell=[3, 4, 20], pbc=True)
    assert get_area_per_atom(atoms) == pytest.approx(6.0)


def test_get_length_per_atom() -> None:
    """Test get_length_per_atom for a simple 1D structure."""
    # 2-atom chain with c=5 Å → length/atom = 2.5
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 2.5]], cell=[20, 20, 5], pbc=True)
    assert get_length_per_atom(atoms) == pytest.approx(2.5)


def test_padding_1d_preserves_chain() -> None:
    """Test 1D padding only extends a and b, leaving the chain along c intact."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 2.5]], cell=[15, 16, 5], pbc=True)
    padded = set_vacuum_padding(atoms.copy(), "1D")

    assert padded.cell.lengths() == pytest.approx([100, 100, 5])
    assert padded.positions == pytest.approx(atoms.positions)
    # Only the chain direction may relax
    assert np.argwhere(CELL_MASKS["1D"]).tolist() == [[2, 2]]


def test_padding_2d_preserves_layer() -> None:
    """Test 2D padding only extends c."""
    atoms = Atoms("H2", positions=[[0, 0, 9], [1.5, 0, 10]], cell=[3, 4, 20], pbc=True)
    padded = set_vacuum_padding(atoms.copy(), "2D")

    assert padded.cell.lengths() == pytest.approx([3, 4, 100])
    assert padded.positions == pytest.approx(atoms.positions)


@pytest.mark.parametrize("dimensionality, axis", [("1D", 0), ("1D", 1), ("2D", 2)])
def test_padding_keeps_split_structure_together(dimensionality: str, axis: int) -> None:
    """Test atoms bonded across a vacuum cell boundary are not separated."""
    cell = [5.0, 5.0, 5.0]
    cell[axis] = 15.0
    positions = np.zeros((2, 3))
    positions[:, axis] = [0.5, 14.5]
    atoms = Atoms("H2", positions=positions, cell=cell, pbc=True)
    distance = atoms.get_distance(0, 1, mic=True)

    padded = set_vacuum_padding(atoms, dimensionality)
    assert padded.get_distance(0, 1) == pytest.approx(distance)
