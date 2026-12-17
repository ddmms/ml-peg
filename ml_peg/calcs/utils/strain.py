"""Homogeneous strains of periodic structures, shared by stress-based benchmarks."""

from __future__ import annotations

from ase import Atoms
import numpy as np

# Voigt order of the six strain and stress components, as used by ASE:
# xx, yy, zz, yz, xz, xy.
VOIGT_INDICES = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def voigt_strain_matrix(component: int, magnitude: float) -> np.ndarray:
    """
    Build the symmetric strain tensor of one Voigt strain component.

    Shear components are engineering strains, so they enter both off-diagonal
    entries of the strain tensor at half magnitude. With this convention, the
    derivative of the energy with respect to Voigt strain component k is the
    volume times Voigt stress component k, for normal and shear components alike.

    Parameters
    ----------
    component
        Voigt component index in ASE order: xx, yy, zz, yz, xz, xy.
    magnitude
        Engineering strain magnitude for the selected component.

    Returns
    -------
    np.ndarray
        Symmetric 3x3 strain tensor.
    """
    row, column = VOIGT_INDICES[component]
    strain = np.zeros((3, 3))
    if row == column:
        strain[row, row] = magnitude
    else:
        strain[row, column] = strain[column, row] = magnitude / 2
    return strain


def strained(atoms: Atoms, strain: np.ndarray) -> Atoms:
    """
    Get a copy of a structure deformed affinely by a symmetric strain tensor.

    The deformation gradient is the identity plus `strain`, applied to the cell
    with the atoms scaled with it, so fractional coordinates are unchanged.

    Parameters
    ----------
    atoms
        Periodic structure to deform. Not modified.
    strain
        Symmetric 3x3 strain tensor, for example from `voigt_strain_matrix`.

    Returns
    -------
    Atoms
        Deformed copy of `atoms`.
    """
    deformation = np.eye(3) + strain
    deformed = atoms.copy()
    # Cell vectors are rows, so the (symmetric) deformation acts from the right
    deformed.set_cell(atoms.cell.array @ deformation, scale_atoms=True)
    return deformed
