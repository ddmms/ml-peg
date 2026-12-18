"""Calculate single-point energies along carbon pathways."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any
from warnings import warn

from ase.io import read, write
import numpy as np
import pytest

from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)
OUT_PATH = Path(__file__).parent / "outputs"
CALC_VERSION = 1


@pytest.mark.fast
@pytest.mark.parametrize("mlip", MODELS.items())
def test_pathway_energetics(mlip: tuple[str, Any]) -> None:
    """
    Calculate single-point energies along carbon pathways.

    Parameters
    ----------
    mlip
        Name of model and model instance.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")

    data_path = (
        download_s3_data(
            key="inputs/carbon/pathway_energetics/pathway_energetics.zip",
            filename="pathway_energetics.zip",
        )
        / "pathway_energetics"
    )
    structures = read(data_path / "structures.extxyz", index=":")

    write_dir = OUT_PATH / model_name
    write_dir.mkdir(parents=True, exist_ok=True)

    if model_name == "mock":
        for filename in ("reference_1280.json", "structures.extxyz"):
            shutil.copy(data_path / filename, write_dir)

    for struct in structures:
        name = struct.info["structure_id"]
        struct.info["charge"] = 0
        struct.info["spin"] = 1
        struct.calc = calc

        try:
            struct.info["pred_energy"] = struct.get_potential_energy()
        except Exception as exc:
            warn(f"Error calculating {model_name}/{name}: {exc}", stacklevel=2)
            struct.info["pred_energy"] = np.nan

        write(write_dir / f"{name}.extxyz", struct)
