"""Evaluate MLIPs on Al2O3 dopant NEB DFT singlepoints (energies + forces)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any
from warnings import warn

from ase.atoms import Atoms
from ase.io import read, write
import numpy as np
import pytest
from tqdm.auto import tqdm

from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

DATA_PATH = Path(__file__).parent / "data"
OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1
S3_KEY = "inputs/nebs/al2o3_defects/al2o3_defects.zip"
S3_FILENAME = "al2o3_defects.zip"


@dataclass(frozen=True)
class _Case:
    """Definition of a single Al2O3 defects NEB dataset."""

    key: str
    ref_file: str


CASES: tuple[_Case, ...] = (
    _Case(key="all_dopants", ref_file="mace_mp_0b3_paths_castep.extxyz"),
)


def _read_frames(path: Path) -> list[Atoms]:
    """
    Read all frames from an xyz trajectory.

    Parameters
    ----------
    path
        Path to xyz trajectory.

    Returns
    -------
    list[ase.atoms.Atoms]
        Frames as ASE atoms objects.
    """
    frames = read(path, index=":")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"No frames found in {path}")
    return frames


def _ref_energy_ev(atoms: Atoms) -> float:
    """
    Extract reference (DFT) energy in eV from a frame.

    Parameters
    ----------
    atoms
        Frame with ``CASTEP_energy`` or ``ref_energy_ev`` in ``atoms.info``.

    Returns
    -------
    float
        Reference energy in eV.
    """
    if "CASTEP_energy" in atoms.info:
        return float(atoms.info["CASTEP_energy"])
    if "ref_energy_ev" in atoms.info:
        return float(atoms.info["ref_energy_ev"])
    raise KeyError("Missing CASTEP_energy or ref_energy_ev in reference trajectory.")


def _ref_forces(atoms: Atoms) -> np.ndarray:
    """
    Extract reference (DFT) forces in eV/Å from a frame.

    Parameters
    ----------
    atoms
        Frame with ``CASTEP_forces`` or ``ref_forces`` in ``atoms.arrays``.

    Returns
    -------
    numpy.ndarray
        Reference forces array with shape ``(n_atoms, 3)``.
    """
    if "CASTEP_forces" in atoms.arrays:
        return np.asarray(atoms.arrays["CASTEP_forces"], dtype=float)
    if "ref_forces" in atoms.arrays:
        return np.asarray(atoms.arrays["ref_forces"], dtype=float)
    raise KeyError("Missing CASTEP_forces or ref_forces in reference trajectory.")


@pytest.mark.test_suite("mace-mp")
@pytest.mark.fast
@pytest.mark.parametrize("mlip", MODELS.items())
def test_al2o3_defects(mlip: tuple[str, Any]) -> None:
    """
    Compare MLIP energies and forces to DFT along fixed dopant NEB images in Al2O3.

    Outputs per-case trajectories containing:
    - ref_energy_ev, ref_forces
    - pred_energy_ev, pred_forces

    Parameters
    ----------
    mlip
        Tuple of ``(model_name, model)`` as provided by ``MODELS.items()``.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")

    local_files_present = all((DATA_PATH / case.ref_file).exists() for case in CASES)
    if local_files_present:
        data_dir = DATA_PATH
    else:
        data_dir = download_s3_data(key=S3_KEY, filename=S3_FILENAME) / "al2o3_defects"

    for case in CASES:
        frames = _read_frames(data_dir / case.ref_file)
        out_dir = OUT_PATH / model_name / case.key
        out_dir.mkdir(parents=True, exist_ok=True)

        results: list[Atoms] = []
        it = enumerate(frames)
        # Only show tqdm progress bars in an interactive terminal; otherwise the
        # carriage-return updates tend to spam CI/log outputs.
        if sys.stderr.isatty():
            it = tqdm(
                enumerate(frames),
                total=len(frames),
                desc=f"{model_name} {case.key}",
                unit="img",
                leave=False,
            )
        for idx, atoms in it:
            ref_energy_ev = _ref_energy_ev(atoms)
            ref_forces = _ref_forces(atoms)

            atoms_pred = atoms.copy()
            atoms_pred.calc = calc
            # Ensure charge and spin are integer values
            atoms_pred.info["charge"] = int(atoms_pred.info.get("charge", 0))
            atoms_pred.info["spin"] = int(atoms_pred.info.get("spin", 1))

            out_atoms = atoms.copy()
            out_atoms.info["ref_energy_ev"] = ref_energy_ev
            out_atoms.arrays["ref_forces"] = ref_forces

            try:
                pred_energy = float(atoms_pred.get_potential_energy())
                pred_forces = np.asarray(atoms_pred.get_forces(), dtype=float)
            except Exception as exc:
                label = atoms.info.get("NEB_label", case.key)
                warn(
                    f"Error calculating {label} frame {idx} for {model_name}: {exc}",
                    stacklevel=2,
                )
                pred_energy = np.nan
                pred_forces = np.full((len(atoms_pred), 3), np.nan)
            out_atoms.info["pred_energy_ev"] = pred_energy
            out_atoms.arrays["pred_forces"] = pred_forces
            results.append(out_atoms)

        write(out_dir / "al2o3_defects.extxyz", results)
