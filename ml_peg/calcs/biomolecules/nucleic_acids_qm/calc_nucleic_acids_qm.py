"""
Calculate energies for the nucleic-acid QM benchmark.

Gas-phase single points on nucleic-acid fragments from nine published reference sets:
interaction energies (base stacking, base pairing, phosphate-pi, base-phosphate) and
relative conformational energies (sugar pucker, sugar-phosphate backbone).

Every structure needed is one frame of ``nucleic_acids_qm.extxyz``: each complex and
its fragments, frozen at their geometry in the complex, for interaction energies; each
conformer and the zero-energy conformer of its group for relative energies. This
script only calculates the energy of every frame. Interaction and relative energies
are formed in the analysis.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any
from warnings import warn

from ase import Atoms
from ase.io import read, write
import numpy as np
import pytest
from tqdm import tqdm

from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1

# Location of the input archive in the ml-peg S3 bucket, and its layout once
# extracted: nucleic_acids_qm/nucleic_acids_qm.extxyz
DATA_KEY = "inputs/biomolecules/nucleic_acids_qm/nucleic_acids_qm.zip"
DATA_FILENAME = "nucleic_acids_qm.zip"
DATA_DIRNAME = "nucleic_acids_qm"
STRUCTS_FILENAME = "nucleic_acids_qm.extxyz"


def load_frames(data_dir: Path) -> dict[str, list[Atoms]]:
    """
    Read all frames and group them by subset.

    Parameters
    ----------
    data_dir
        Directory containing the extracted dataset.

    Returns
    -------
    dict[str, list[Atoms]]
        Frames of each subset, in file order, with integer charge and spin set.
    """
    frames = defaultdict(list)
    for atoms in read(data_dir / STRUCTS_FILENAME, index=":"):
        # Charge and spin (multiplicity) are read from the comment line as numpy
        # integers; models expect plain ints
        atoms.info["charge"] = int(atoms.info["charge"])
        atoms.info["spin"] = int(atoms.info["spin"])
        frames[atoms.info["subset"]].append(atoms)
    return dict(frames)


def single_point(atoms: Atoms, calc: Any, model_name: str) -> Atoms:
    """
    Calculate the energy of one frame, storing NaN if the calculation fails.

    Parameters
    ----------
    atoms
        Frame to calculate. A copy is used.
    calc
        ASE calculator.
    model_name
        Name of the model, for warnings.

    Returns
    -------
    Atoms
        Copy of the frame without a calculator, with ``model_energy`` (eV) in info.
    """
    atoms = atoms.copy()
    atoms.calc = calc
    try:
        atoms.info["model_energy"] = float(atoms.get_potential_energy())
    except Exception as exc:
        # One failed frame (e.g. an element or charge the model does not support)
        # must not stop the benchmark: record NaN, so that every point using this
        # frame is NaN in the analysis, and say which frame failed
        warn(
            f"{model_name}: energy failed for {atoms.info['point_id']} "
            f"({atoms.info['role']}): {exc}",
            stacklevel=2,
        )
        atoms.info["model_energy"] = np.nan
    atoms.calc = None
    return atoms


@pytest.mark.slow
@pytest.mark.parametrize("mlip", MODELS.items())
def test_nucleic_acids_qm(mlip: tuple[str, Any]) -> None:
    """
    Run the nucleic-acid QM benchmark.

    Parameters
    ----------
    mlip
        Name of model use and model to get calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")
    # The references (CCSD(T), MP2, a dispersion-corrected double hybrid) include
    # dispersion, so D3 is added to models not trained on dispersion-corrected data
    calc = model.add_d3_calculator(calc)

    # Downloaded once into the ml-peg cache; a copy already in the cache is used
    data_dir = download_s3_data(key=DATA_KEY, filename=DATA_FILENAME) / DATA_DIRNAME

    write_dir = OUT_PATH / model_name
    write_dir.mkdir(parents=True, exist_ok=True)

    # One output file per subset, holding every frame with its model energy
    for subset, frames in load_frames(data_dir).items():
        results = [
            single_point(atoms, calc, model_name)
            for atoms in tqdm(frames, desc=f"{model_name} {subset}")
        ]
        write(write_dir / f"{subset}.xyz", results, format="extxyz")
