# Author; alin m elena, alin@elena.re
# Contribs;
# Date: 29-01-2026
# ©alin m elena, GPL v3 https://www.gnu.org/licenses/gpl-3.0.en.html
"""Run calculations for QMOF tests."""

from __future__ import annotations

from copy import copy
from math import nan
from pathlib import Path
from typing import Any
from warnings import warn

from ase.io import read, write
from janus_core.calculations.single_point import SinglePoint
import pytest
from tqdm import tqdm

from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1


@pytest.mark.test_suite("mace-mp")
@pytest.mark.medium
@pytest.mark.parametrize("mlip", MODELS.items())
def test_qmof_energy(mlip: tuple[str, Any]) -> None:
    """
    Run QMOF energy test.

    Parameters
    ----------
    mlip
        Name of model use and model to get calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")

    # Add D3 calculator for this test (for models where applicable)
    calc = model.add_d3_calculator(calc)

    qmof_energy_dir = (
        download_s3_data(
            key="inputs/porous_materials/QMOF/QMOF.zip",
            filename="QMOF.zip",
        )
        / "QMOF"
    )
    input_file = "qmof_valid_structures.traj"
    output_file = "qmof_valid_structures.extxyz"
    mofs = read(qmof_energy_dir / input_file, index=":")
    mofs_results = []
    for mof in tqdm(mofs, desc=model_name):
        mof.calc = copy(calc)
        mof.info.setdefault("charge", 0)
        mof.info.setdefault("spin", 1)
        try:
            sp = SinglePoint(struct=mof)
            sp.run()
            mofs_results.append(sp.struct)
        except Exception as exc:
            warn(
                f"Error calculating energy for {mof.info.get('qmof_id', '<unknown>')}:"
                f" {exc}",
                stacklevel=2,
            )
            mof.info["energy"] = nan
            mofs_results.append(mof)
    # Write output structures
    write_dir = OUT_PATH / model_name
    write_dir.mkdir(parents=True, exist_ok=True)
    write(write_dir / output_file, mofs_results, format="extxyz")
