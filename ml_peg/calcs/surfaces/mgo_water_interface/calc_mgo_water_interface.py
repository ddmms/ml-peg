"""Run calculations for unified MgO(100)/water interface benchmark."""

from __future__ import annotations

from copy import copy
from pathlib import Path
from typing import Any
from warnings import warn

from ase.io import read, write
import numpy as np
import pytest
from tqdm import tqdm

from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

DATA_PATH = Path(__file__).parent / "data"
OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1


@pytest.mark.fast
@pytest.mark.parametrize("mlip", MODELS.items())
def test_mgo_water_interface(mlip: tuple[str, Any]) -> None:
    """
    Run unified MgO(100)/water interface vertical proton-transfer benchmark.

    Evaluates 48 paired periodic interfacial configurations (96 single-point
    energies) spanning two complementary physical subsets:
    - ``l1l2_*`` (24 pairs, 90 atoms, Mg36 O42 H12): vertical proton transfer
      across an L1-L2 hydrogen bond, State A (L2-OH- + L1-H2O) vs State B
      (L2-H2O + L1-OH-), dE = E(B) - E(A), vs RPA@PBE0/CBS references.
    - ``dissoc_*`` (24 pairs, 117-135 atoms, two-layer MgO(100) slab + ~1 ML H2O):
      single-proton interfacial water dissociation, State M (L1-H2O + Os) vs
      State D (L1-OH- + Os-H), dE = E(D) - E(M), vs CP2K revPBE0-D3(0)/ADMM.

    Both references include dispersion, so runtime D3 is added for models
    not natively trained with dispersion.

    Parameters
    ----------
    mlip
        Name of model to use and model object providing an ASE calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")
    # Both RPA@PBE0/CBS and revPBE0-D3(0) include dispersion.
    calc = model.add_d3_calculator(calc)

    dataset_dir = (
        download_s3_data(
            key="inputs/surfaces/mgo_water_interface/mgo_water_interface.zip",
            filename="mgo_water_interface.zip",
        )
        / "mgo_water_interface"
    )

    with (dataset_dir / "list").open(encoding="utf-8") as fh:
        systems = [line.strip() for line in fh if line.strip()]

    write_dir = OUT_PATH / model_name
    write_dir.mkdir(parents=True, exist_ok=True)

    for system in tqdm(systems, desc="Evaluating models on MgO(100)/water interface"):
        structs = read(dataset_dir / f"{system}.xyz", index=":")
        state_0, state_1 = structs[0], structs[1]

        for atoms in (state_0, state_1):
            atoms.info.setdefault("charge", 0)
            atoms.info.setdefault("spin", 1)
            atoms.info["charge"] = int(round(atoms.info["charge"]))
            atoms.info["spin"] = int(round(atoms.info["spin"]))
            # Enforce 3D periodic flags for all-or-none PBC calculators
            # (z-vacuum > 20 A >> MLIP cutoff, so 3D PBC is equivalent to 2D).
            atoms.pbc = [True, True, True]

        state_0.calc = calc
        try:
            state_0.get_potential_energy()
        except Exception as exc:
            warn(
                f"Error calculating initial-state energy for {model_name} on "
                f"{system}: {exc}",
                stacklevel=2,
            )
            state_0.calc = None
            state_0.info["energy"] = np.nan

        state_1.calc = copy(calc)
        try:
            state_1.get_potential_energy()
        except Exception as exc:
            warn(
                f"Error calculating transferred-state energy for {model_name} on "
                f"{system}: {exc}",
                stacklevel=2,
            )
            state_1.calc = None
            state_1.info["energy"] = np.nan

        write(write_dir / f"{system}.xyz", [state_0, state_1])
