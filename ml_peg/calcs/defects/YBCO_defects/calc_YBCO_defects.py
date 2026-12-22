"""
Run calculations for the YBCO point-defect formation-energy benchmark.

Relaxes the perfect 6x6x2 supercell and the Ba/Cu/Y bulk references (cell + positions),
the O2 molecule in its fixed box, then each defect at the fixed relaxed host cell
(positions only). Inputs are a zipped bundle of LAMMPS-data files (types 1=Ba 2=Cu 3=O
4=Y).
"""

from __future__ import annotations

from copy import copy
from pathlib import Path
from typing import Any
from warnings import warn

from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.optimize import FIRE, LBFGS
import numpy as np
import pytest

from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

DATA_PATH = Path(__file__).parent / "data"
OUT_PATH = Path(__file__).parent / "outputs"

Z_OF_TYPE = {1: 56, 2: 29, 3: 8, 4: 39}  # Ba, Cu, O, Y

VACANCIES = ["O1", "O2", "O3", "O4", "Cu1", "Cu2", "Ba", "Y"]
ANTISITES = ["Ba_Cu1", "Ba_Cu2", "Ba_Y", "Y_Ba", "Y_Cu1", "Y_Cu2", "Cu_Y", "Cu_Ba"]
INTERSTITIALS = ["Oint1", "Oint2", "Oint3", "Oint4", "Oint5", "Oint6", "Oint7"]
REFERENCES = ["O2", "Ba", "Cu", "Y"]

# Relaxation protocol of arXiv:2511.22592: FIRE first (robust far from the minimum),
# then LBFGS, within a total step budget. Cell relaxations that change the volume by
# more than MAX_VOLUME_CHANGE are rejected, as the model has collapsed or exploded it.
FMAX = 0.02
FIRE_STEPS = 100
MAX_STEPS = 500
MAX_VOLUME_CHANGE = 2.0


def _read_struct(path: Path) -> Atoms:
    """
    Read a LAMMPS-data structure and mark it periodic and omol-safe.

    Parameters
    ----------
    path
        Path to the LAMMPS-data file.

    Returns
    -------
    Atoms
        The structure, with pbc set and charge/spin defaults in info.
    """
    atoms = read(path, format="lammps-data", Z_of_type=Z_OF_TYPE, atom_style="atomic")
    atoms.pbc = True
    atoms.info.setdefault("charge", 0)  # omol models need these; PBE ignores them
    atoms.info.setdefault("spin", 1)
    return atoms


def _relax(atoms: Atoms, calc, prefix: Path, relax_cell: bool) -> None:
    """
    Relax a structure with FIRE then LBFGS, and write the relaxed structure.

    Parameters
    ----------
    atoms
        Structure to relax (calculator attached by this function).
    calc
        Calculator to attach.
    prefix
        File prefix for the written structure.
    relax_cell
        Whether to relax the cell (True for host/references, False for defects).

    Raises
    ------
    ValueError
        If the energy is not finite, or a cell relaxation changes the volume by more
        than ``MAX_VOLUME_CHANGE``. Nothing is written in that case.
    """
    atoms.calc = copy(calc)
    target = FrechetCellFilter(atoms) if relax_cell else atoms
    initial_volume = atoms.get_volume()

    opt = FIRE(target, logfile=None)
    converged = opt.run(fmax=FMAX, steps=FIRE_STEPS)
    if not converged and opt.nsteps < MAX_STEPS:
        converged = LBFGS(target, logfile=None).run(
            fmax=FMAX, steps=MAX_STEPS - opt.nsteps
        )

    energy = atoms.get_potential_energy()
    if not np.isfinite(energy):
        raise ValueError(f"{prefix.name}: non-finite energy {energy}")
    ratio = atoms.get_volume() / initial_volume
    if relax_cell and not 1 / MAX_VOLUME_CHANGE < ratio < MAX_VOLUME_CHANGE:
        raise ValueError(
            f"{prefix.name}: cell volume changed by a factor of {ratio:.2f}"
        )
    if not converged:
        warn(f"{prefix.name} not converged within {MAX_STEPS} steps", stacklevel=2)

    atoms.info["converged"] = bool(converged)

    prefix.parent.mkdir(parents=True, exist_ok=True)
    write(f"{prefix}-traj.extxyz", atoms)


@pytest.mark.medium
@pytest.mark.parametrize("mlip", MODELS.items())
def test_ybco_defects(mlip: tuple[str, Any]) -> None:
    """
    Run the YBCO defect formation-energy calculations for one model.

    Parameters
    ----------
    mlip
        Name of model and model used to get a calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")
    out_dir = OUT_PATH / model_name

    # a failed rerun must not leave earlier results to be analysed
    for old_file in out_dir.rglob("*-traj.extxyz"):
        old_file.unlink()

    data_dir = (
        download_s3_data(
            key="inputs/defects/YBCO_defects/YBCO_defects.zip",
            filename="YBCO_defects.zip",
        )
        / "YBCO_defects"
    )
    inputs = (
        ["perfect.data"]
        + [f"ref_{ref}.data" for ref in REFERENCES]
        + [f"vac_{d}.data" for d in VACANCIES]
        + [f"anti_{d}.data" for d in ANTISITES]
        + [f"int_{d}.data" for d in INTERSTITIALS]
    )
    if missing := [f for f in inputs if not (data_dir / f).is_file()]:
        raise FileNotFoundError(f"Missing YBCO defect inputs in {data_dir}: {missing}")

    # perfect cell + references go in _energetics/
    energetics_dir = out_dir / "_energetics"

    # perfect: relax cell + positions, keep the relaxed cell for the defects
    perfect = _read_struct(data_dir / "perfect.data")
    try:
        _relax(perfect, calc, energetics_dir / "perfect", relax_cell=True)
    except Exception as exc:  # noqa: BLE001
        warn(f"Perfect cell relaxation failed for {model_name}: {exc}", stacklevel=2)
        return
    host_cell = perfect.cell.array.copy()

    # elemental references (for the chemical potentials); the O2 molecule stays in its
    # fixed box, the bulk metals relax their cell
    for ref in REFERENCES:
        ref_file = data_dir / f"ref_{ref}.data"
        try:
            _relax(
                _read_struct(ref_file),
                calc,
                energetics_dir / f"ref_{ref}",
                relax_cell=ref != "O2",
            )
        except Exception as exc:
            warn(f"Reference {ref} failed for {model_name}: {exc}", stacklevel=2)

    # defects: positions only, at the fixed relaxed cell
    defect_files = (
        [("vac", d) for d in VACANCIES]
        + [("anti", d) for d in ANTISITES]
        + [("int", d) for d in INTERSTITIALS]
    )
    for kind, name in defect_files:
        atoms = _read_struct(data_dir / f"{kind}_{name}.data")
        atoms.info["name"] = name
        atoms.info["defect_class"] = {
            "vac": "vacancy",
            "anti": "antisite",
            "int": "interstitial",
        }[kind]
        atoms.set_cell(host_cell, scale_atoms=True)
        try:
            _relax(atoms, calc, out_dir / f"{kind}_{name}", relax_cell=False)
        except Exception as exc:
            warn(f"Defect {name} failed for {model_name}: {exc}", stacklevel=2)
