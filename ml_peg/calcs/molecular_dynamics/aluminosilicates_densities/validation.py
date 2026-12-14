"""Validate aluminosilicate replicas identically on restart and during analysis."""

from __future__ import annotations

from pathlib import Path
from warnings import warn

from ase import Atoms
from ase.io import read
import numpy as np

from ml_peg.calcs.molecular_dynamics.aluminosilicates_densities.data import (
    build_structure,
)

ELEMENT_COUNTS = build_structure.COMPOSITIONS

# One snapshot per ps during the 20 ps production hold, including the initial frame.
N_PRODUCTION_FRAMES = 21


def valid_structure(atoms: Atoms, counts: dict[str, int]) -> bool:
    """
    Check that a frame represents the expected glass in a usable cell.

    Parameters
    ----------
    atoms
        Frame to validate.
    counts
        Expected atom count for each element in the glass.

    Returns
    -------
    bool
        Whether the frame has the expected composition, finite coordinates
        and a finite positive volume and is free of failure markers.
    """
    if (
        atoms.info.get("failed", False)
        or atoms.symbols.formula.count() != counts
        or not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell.array).all()
        or atoms.cell.rank != 3
    ):
        return False
    volume = atoms.get_volume()
    return bool(np.isfinite(volume) and volume > 0)


def production_frames(final: Path, composition: str) -> list[Atoms] | None:
    """
    Read the production frames of a completed replica.

    Parameters
    ----------
    final
        Path to the quenched XYZ file beside the production trajectory.
    composition
        Glass name used to look up the expected element counts.

    Returns
    -------
    list[Atoms] or None
        All production frames, or None if the replica needs a retry.
    """
    trajectory = final.with_name(
        final.name.replace("_quenched.xyz", "_03_hold_cold.extxyz")
    )
    if not final.is_file() or not trajectory.is_file():
        return None
    counts = ELEMENT_COUNTS[composition]
    try:
        quenched = read(final)
        frames = read(trajectory, index=":")
    except Exception:  # noqa: BLE001
        # ASE can raise different parsing errors for partially written XYZ files.
        return None
    if (
        len(frames) != N_PRODUCTION_FRAMES
        or not valid_structure(quenched, counts)
        or not all(valid_structure(frame, counts) for frame in frames)
    ):
        return None
    if quenched.info.get("precision") == "high":
        warn(
            f"{final} was generated with high precision. Reusing this completed "
            "replica. Use a fresh output directory to rerun at low precision.",
            stacklevel=2,
        )
    return frames
