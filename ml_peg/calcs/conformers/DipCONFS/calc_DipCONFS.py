"""
Compute the DipCONFS dataset for amino acid and peptide conformers.

Toward Reliable Conformational Energies of Amino Acids and
Dipeptides─The DipCONFS Benchmark and DipCONL Datasets

Christoph Plett, Stefan Grimme, and Andreas Hansen
Journal of Chemical Theory and Computation 2024 20 (18), 8329-8339
DOI: 10.1021/acs.jctc.4c00801
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from warnings import warn

from ase import units
from ase.io import read, write
import numpy as np
import pandas as pd
import pytest
from tqdm import tqdm

from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

KCAL_TO_EV = units.kcal / units.mol

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1


def get_atoms(atoms_path):
    """
    Read atoms object and add charge and spin.

    Parameters
    ----------
    atoms_path
        Path to atoms object.

    Returns
    -------
    atoms
        ASE atoms object.
    """
    atoms = read(atoms_path)
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1
    return atoms


@pytest.mark.test_suite("mace-polar-1")
@pytest.mark.fast
@pytest.mark.parametrize("mlip", MODELS.items())
def test_dipconfs(mlip: tuple[str, Any]) -> None:
    """
    Run DipCONFS benchmark.

    Parameters
    ----------
    mlip
        Name of model use and model to get calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")
    # Add D3 calculator for this test
    calc = model.add_d3_calculator(calc)

    # Download data
    data_path = (
        download_s3_data(
            filename="DipCONFS.zip",
            key="inputs/conformers/DipCONFS/DipCONFS.zip",
        )
        / "DipCONFS"
    )

    df = pd.read_excel(
        data_path / "ct4c00801_si_004.xlsx",
        sheet_name="Conformational Energies in kcal",
    )

    for zero_conf_label, label, e_rel_ref in tqdm(
        zip(
            df["Reference Conformer"].tolist(),
            df["Conformer"].tolist(),
            df["PNO-LCCSD(T)-F12b/AVQZ’"].tolist(),
            strict=True,
        ),
        total=len(df["PNO-LCCSD(T)-F12b/AVQZ’"].tolist()),
    ):
        # Get reference energy
        e_rel_ref = float(e_rel_ref) * KCAL_TO_EV
        zero_conf_label = zero_conf_label.replace("/", "-")
        label = label.replace("/", "-")

        # Get zero ref conformer model energy
        zero_conf = get_atoms(data_path / zero_conf_label / "struc.xyz")
        zero_conf.calc = calc
        try:
            e_model_zero_conf = zero_conf.get_potential_energy()
        except Exception as exc:
            warn(f"Error calculating energy for {zero_conf_label}: {exc}", stacklevel=2)
            e_model_zero_conf = np.nan

        # Get current conformer model energy
        atoms = get_atoms(data_path / label / "struc.xyz")
        atoms.calc = calc
        try:
            atoms.info["model_rel_energy"] = (
                atoms.get_potential_energy() - e_model_zero_conf
            )
        except Exception as exc:
            warn(f"Error calculating relative energy for {label}: {exc}", stacklevel=2)
            atoms.info["model_rel_energy"] = np.nan
        atoms.info["ref_energy"] = e_rel_ref

        write_dir = OUT_PATH / model_name
        write_dir.mkdir(parents=True, exist_ok=True)
        write(write_dir / f"{label}.xyz", atoms)
