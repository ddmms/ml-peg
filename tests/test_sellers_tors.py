"""Regression tests for incomplete Sellers torsion scans."""

from __future__ import annotations

from pathlib import Path

from ase import Atoms, units
from ase.io import write
import numpy as np
import pytest

from ml_peg.analysis.conformers.Sellers_Tors.scans import (
    reference_scans,
    relative_energies,
)


@pytest.fixture
def scan() -> list[Atoms]:
    """Build a scan whose reference minimum is at zero degrees."""
    return [
        Atoms(
            "H",
            info={
                "mol_id": 1,
                "smiles": "[H]",
                "dihedral": angle,
                "ref_rel_energy": abs(angle),
                "model_energy": angle / 100,
            },
        )
        for angle in range(-170, 181, 10)
    ]


def test_partial_mock(tmp_path: Path, scan: list[Atoms]) -> None:
    """One complete reference file cannot define the benchmark by itself."""
    write(tmp_path / "1.extxyz", scan)
    with pytest.raises(ValueError, match="Missing fragments"):
        reference_scans(tmp_path)


@pytest.mark.parametrize("damage", ["short", "duplicate", "nonfinite", "wrong_id"])
def test_invalid_mock_scan(tmp_path: Path, scan: list[Atoms], damage: str) -> None:
    """Reject malformed reference data even when all filenames are present."""
    for label in range(2, 63):
        (tmp_path / f"{label}.extxyz").touch()
    if damage == "short":
        scan.pop()
    elif damage == "duplicate":
        scan[-1].info["dihedral"] = 0
    elif damage == "nonfinite":
        scan[0].info["ref_rel_energy"] = np.nan
    else:
        scan[0].info["mol_id"] = 2
    write(tmp_path / "1.extxyz", scan)
    with pytest.raises(ValueError, match="Invalid reference scan"):
        reference_scans(tmp_path)


@pytest.mark.parametrize(
    "damage", ["short", "truncated", "empty", "header", "duplicate", "wrong_id"]
)
def test_invalid_model_scan(tmp_path: Path, scan: list[Atoms], damage: str) -> None:
    """Return a full-length NaN array instead of breaking other model results."""
    path = tmp_path / "1.extxyz"
    frames = [frame.copy() for frame in scan]
    if damage == "short":
        frames.pop()
    elif damage == "duplicate":
        frames[-1].info["dihedral"] = 0
    elif damage == "wrong_id":
        frames[-1].info["mol_id"] = 2
    write(path, frames)
    if damage == "truncated":
        path.write_bytes(path.read_bytes()[:-50])
    elif damage == "empty":
        path.write_bytes(b"")
    elif damage == "header":
        path.write_text("1\n")
    with pytest.warns(UserWarning, match="invalid model scan"):
        result = relative_energies(path, scan)
    assert result.shape == (36,)
    assert np.isnan(result).all()


def test_reference_alignment(tmp_path: Path, scan: list[Atoms]) -> None:
    """Use angles and the trusted reference minimum even for reordered model frames."""
    path = tmp_path / "1.extxyz"
    frames = [frame.copy() for frame in reversed(scan)]
    for frame in frames:
        frame.info["ref_rel_energy"] = 0
    write(path, frames)
    expected = np.arange(-170, 181, 10) / 100 * units.mol / units.kcal
    np.testing.assert_allclose(relative_energies(path, scan), expected)
