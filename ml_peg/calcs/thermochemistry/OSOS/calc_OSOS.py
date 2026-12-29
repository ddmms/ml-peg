"""Run calculations for OSOS TAEs benchmark."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any
from warnings import warn

from ase import Atoms
from ase.calculators.calculator import Calculator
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

# ground state multiplicities (2S+1)
ELEMENTS = {"H": 2, "C": 3, "N": 4, "O": 3, "F": 2}


def get_e0s(calc: Calculator) -> dict[str, float]:
    """
    Calculate isolated atom energies.

    Parameters
    ----------
    calc
        ASE calculator instance to use for energy calculations.

    Returns
    -------
    dict[str, float]
        Isolated atom energies.
    """
    e0s = {}
    for symbol, spin in ELEMENTS.items():
        atoms = Atoms(
            symbol, positions=[[0.0, 0.0, 0.0]], pbc=False, cell=[20.0, 20.0, 20.0]
        )
        atoms.info["spin"] = spin
        atoms.info["charge"] = 0

        atoms.calc = calc
        try:
            energy = atoms.get_potential_energy()
        except Exception as exc:
            warn(
                f"Error calculation for {symbol}: {exc}",
                stacklevel=2,
            )
            energy = np.nan

        e0s[symbol] = energy
        atoms.calc = None
    return e0s


def get_model_atomization_energy(atoms: Atoms, calc: Calculator, e0s: dict) -> float:
    """
    Calculate total atomization energy.

    Parameters
    ----------
    atoms
        Molecular structure.
    calc
        ASE calculator instance to use for energy calculations.
    e0s
        Isolated atom energies.

    Returns
    -------
    float
        Total atomization energy.
    """
    atoms.calc = calc
    total_energy = atoms.get_potential_energy()
    atoms.calc = None

    counts = Counter(atoms.get_chemical_symbols())
    reference = sum(count * e0s[atomic_sym] for atomic_sym, count in counts.items())

    return reference - total_energy


@pytest.mark.fast
@pytest.mark.parametrize("mlip", MODELS.items())
def test_osos(mlip: tuple[str, Any]) -> None:
    """
    Run OSOS TAEs benchmark.

    Parameters
    ----------
    mlip
        Name of model use and model to get calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")

    # get isolated atom energies for the model
    e0s = get_e0s(calc)

    data_path = (
        download_s3_data(
            filename="OSOS.zip", key="inputs/thermochemistry/OSOS/OSOS.zip"
        )
        / "OSOS"
    )

    structs = read(data_path / "osos_tae.xyz", index=":")

    write_dir = OUT_PATH / model_name
    write_dir.mkdir(parents=True, exist_ok=True)

    # The full set of molecule IDs in this benchmark, stored for analysis
    with open(OUT_PATH / "mol_ids.json", "w") as f:
        json.dump([atoms.info["mol_id"] for atoms in structs], f, indent=2)

    results = {}
    n_failed = 0
    for atoms in tqdm(structs, desc=f"Calculating TAE using {model_name}"):
        # extxyz parses these as np.int64, which some calculators reject
        atoms.info["charge"] = int(atoms.info.get("charge", 0))
        atoms.info["spin"] = int(atoms.info.get("spin", 2))

        try:
            pred = get_model_atomization_energy(atoms, calc, e0s)
        except Exception as exc:
            warn(
                f"Error calculation for {atoms.info['mol_id']}: {exc}",
                stacklevel=2,
            )
            pred = np.nan

        atoms.info["tae_pred"] = pred
        results[atoms.info["mol_id"]] = pred

        write(write_dir / f"{atoms.info['mol_id']}.xyz", atoms)

        # A NaN e0 propagates into pred without raising, so count NaNs not exceptions
        if np.isnan(pred):
            n_failed += 1

    with open(write_dir / "e0s.json", "w") as f:
        json.dump(e0s, f, indent=2)

    with open(write_dir / "tae.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"{model_name}: computed {len(results) - n_failed}/{len(results)} TAE")
