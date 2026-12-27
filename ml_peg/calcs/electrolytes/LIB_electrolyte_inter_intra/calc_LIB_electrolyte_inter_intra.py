"""Run calculations for LIB electrolyte inter intra benchmark."""

from __future__ import annotations

from copy import copy
from pathlib import Path
import shutil
from typing import Any

from ase.io import read, write
import pytest

pytest.importorskip("aseMolec", reason="Please install `asemolec` extra")
from aseMolec import anaAtoms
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


@pytest.mark.parametrize("mlip", MODELS.items())
def test_intra_inter(mlip: tuple[str, Any]) -> None:
    """
    Run calculations required for intra/inter molecule property comparison.

    Parameters
    ----------
    mlip
        Name of model use and model to get calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")
    # Add D3 calculator for this test
    calc = model.add_d3_calculator(calc)

    out_dir = OUT_PATH / model_name
    ref_dir = OUT_PATH / "ref"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    data_path = (
        download_s3_data(
            key="inputs/electrolytes/LIB_electrolyte_inter_intra/LIB_electrolyte_inter_intra.zip",
            filename="LIB_electrolyte_inter_intra.zip",
        )
        / "LIB_electrolyte_inter_intra"
    )

    shutil.copy(data_path / "intrainter_PBED3.xyz", ref_dir / "intrainter_PBED3.xyz")
    structure_paths = data_path.glob("output*.xyz")

    for struct_path in tqdm(structure_paths, total=5):
        # Copy structure files to output directory
        shutil.copy(struct_path, ref_dir / struct_path.name)

        file_prefix = out_dir / f"{struct_path.stem[:-6]}_{model_name}_D3.xyz"
        configs = read(struct_path, ":")
        for struct in configs:
            struct_elems = struct.get_chemical_symbols()
            if struct_elems == ["Li"]:
                struct.info["spin"] = 1
                struct.info["charge"] = 1

            elif (
                len(struct_elems) == 7
                and struct_elems.count("P") == 1
                and struct_elems.count("F") == 6
            ):
                struct.info["spin"] = 1
                struct.info["charge"] = -1

            else:
                struct.info["spin"] = 1
                struct.info["charge"] = 0

            struct.calc = copy(calc)
            try:
                struct.info["energy"] = struct.get_potential_energy()
                struct.arrays["forces"] = struct.get_forces()
                struct.info["virial"] = (
                    -struct.get_stress(voigt=False) * struct.get_volume()
                )
            except Exception as e:
                print(f"Error calculating energy for {struct_path.name}: {e}")
                struct.info["energy"] = float("nan")
                struct.arrays["forces"] = np.full((len(struct), 3), np.nan)
                struct.info["virial"] = np.full((3, 3), np.nan)

            struct.calc = None
        write(file_prefix, configs)

    eval_file_prefix = out_dir
    test = read(eval_file_prefix / f"output_{model_name}_D3.xyz", ":")
    single_molecule_test = []
    for molsym in ["EMC", "EC", "PF6", "Li"]:
        single_molecule_test += read(
            eval_file_prefix / f"output{molsym}_{model_name}_D3.xyz", ":"
        )
    anaAtoms.collect_molec_results_dict(test, single_molecule_test)
    write(eval_file_prefix / f"intrainter_{model_name}_D3.xyz", test)
