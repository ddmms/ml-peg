"""Validate the fragment and angle coverage of Sellers torsion scans."""

from __future__ import annotations

from pathlib import Path
from warnings import warn

from ase import Atoms, units
from ase.io import read
import numpy as np

# The Sellers archive contains fragments 1–62, each sampled at 10° intervals.
FRAGMENTS = tuple(str(i) for i in range(1, 63))
ANGLES = tuple(range(-170, 181, 10))


def _read_scan(path: Path) -> list[Atoms]:
    """
    Read a complete scan in increasing dihedral order.

    Parameters
    ----------
    path
        Extended XYZ file named by fragment ID.

    Returns
    -------
    list[Atoms]
        One frame per expected dihedral angle.
    """
    # ASE raises different exceptions for an empty file and a partial XYZ frame.
    try:
        frames = read(path, index=":", format="extxyz")
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"unreadable XYZ data: {exc}") from exc
    if len(frames) != len(ANGLES):
        raise ValueError(f"expected {len(ANGLES)} frames, got {len(frames)}")
    if any(str(frame.info["mol_id"]) != path.stem for frame in frames):
        raise ValueError("fragment ID does not match the filename")
    frames.sort(key=lambda frame: frame.info["dihedral"])
    if tuple(frame.info["dihedral"] for frame in frames) != ANGLES:
        raise ValueError("missing, duplicate or unexpected dihedral angles")
    return frames


def reference_scans(directory: Path) -> dict[str, list[Atoms]]:
    """
    Load all Sellers references before writing metadata or scoring any model.

    Parameters
    ----------
    directory
        Mock output directory.

    Returns
    -------
    dict[str, list[Atoms]]
        Complete reference scans keyed by fragment ID.
    """
    labels = {path.stem for path in directory.glob("*.extxyz")}
    if labels != set(FRAGMENTS):
        raise ValueError(
            f"Missing fragments {sorted(set(FRAGMENTS) - labels)}, "
            f"unexpected fragments {sorted(labels - set(FRAGMENTS))}"
        )

    scans = {}
    for label in FRAGMENTS:
        path = directory / f"{label}.extxyz"
        try:
            scan = _read_scan(path)
            if not np.isfinite([frame.info["ref_rel_energy"] for frame in scan]).all():
                raise ValueError("non-finite reference energy")
            if not scan[0].info.get("smiles"):
                raise ValueError("missing fragment SMILES")
            scans[label] = scan
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid reference scan {path}: {exc}") from exc
    return scans


def relative_energies(path: Path, reference: list[Atoms]) -> np.ndarray:
    """
    Align one model scan to the reference minimum, preserving missing points as NaN.

    Parameters
    ----------
    path
        Model output file for this fragment.
    reference
        Validated reference frames in increasing dihedral order.

    Returns
    -------
    np.ndarray
        Relative energies in kcal/mol, all NaN for an incomplete or unreadable scan.
    """
    missing = np.full(len(reference), np.nan)
    if not path.is_file():
        return missing
    try:
        scan = _read_scan(path)
        energies = np.array([float(frame.info["model_energy"]) for frame in scan])
    except (ValueError, KeyError, TypeError) as exc:
        warn(f"Skipping invalid model scan {path}: {exc}", stacklevel=2)
        return missing

    energies[~np.isfinite(energies)] = np.nan
    minimum = np.argmin([frame.info["ref_rel_energy"] for frame in reference])
    return (energies - energies[minimum]) * (units.mol / units.kcal)
