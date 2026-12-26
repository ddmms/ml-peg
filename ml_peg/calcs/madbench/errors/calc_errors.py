"""Predict the MADBench structures with each model."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any
from warnings import warn

from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.io import read
import numpy as np
import pytest
from tqdm import tqdm

from ml_peg.calcs.madbench.errors.inputs import (
    ARCHIVE_ROOT,
    REFERENCES,
    S3_FILENAME,
    S3_KEY,
    load_datasets,
)
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

CALC_VERSION = 1

OUT_PATH = Path(__file__).parent / "outputs"

ERROR_KEYS = ("error", "forces_error", "stress_error")

# calculators skipped because they read a total charge or spin, all others run
STATE_INPUTS = {
    "AIMNetCalc",
    "mace_omol",
    "mace_polar",
    "So3lrCalculator",
    "TMDNETCalculator",
}


def reads_state(model: Any) -> bool:
    """
    Check whether a model reads a total charge or spin multiplicity.

    Parameters
    ----------
    model
        Model of the registry.

    Returns
    -------
    bool
        True for the calculators in `STATE_INPUTS` and the omol tasks of UMA and Orb.
    """
    calculator = getattr(model, "class_name", None) or type(model).__name__

    return (
        calculator in STATE_INPUTS
        or getattr(model, "task_name", None) == "omol"
        or (calculator == "ORBCalculator" and str(model.name).endswith("omol"))
    )


def load_structures(data_path: Path) -> list[dict[str, Any]]:
    """
    Collect the distinct model inputs of the label files of one dataset.

    Parameters
    ----------
    data_path
        Folder of the dataset.

    Returns
    -------
    list[dict[str, Any]]
        Each structure with the (file, frame id) pairs it labels and whether any of
        them is a bulk frame.
    """
    names = [name for name in REFERENCES if (data_path / f"{name}.xyz").exists()]
    structures: dict[bytes, dict[str, Any]] = {}

    for name in names:
        for atoms in read(data_path / f"{name}.xyz", ":"):
            # identical inputs share one prediction
            # adding 0.0 maps -0.0 to 0.0
            arrays = (
                atoms.numbers,
                atoms.cell.array + 0.0,
                atoms.positions + 0.0,
                atoms.pbc,
            )
            entry = structures.setdefault(
                b"".join(array.tobytes() for array in arrays),
                {"atoms": atoms, "frames": [], "bulk": False},
            )
            identity = atoms.info["id"]
            if isinstance(identity, np.generic):
                identity = identity.item()
            entry["frames"].append([name, identity])
            entry["bulk"] = entry["bulk"] or atoms.info["class"] == "bulk"

    return list(structures.values())


def checked(values: Any, name: str) -> list:
    """
    Get a predicted property as a list after checking that it is finite.

    Parameters
    ----------
    values
        Property returned by the calculator.
    name
        Name of the property, for the error message.

    Returns
    -------
    list
        The property as nested lists of floats.
    """
    array = np.asarray(values, dtype=float)

    if not np.isfinite(array).all():
        raise ValueError(f"{name} is not finite")

    return array.tolist()


def predict(atoms: Atoms, calc: Calculator, with_stress: bool) -> dict[str, Any]:
    """
    Predict the energy, forces and, for bulk frames, stress of one structure.

    Parameters
    ----------
    atoms
        Structure to evaluate.
    calc
        Calculator of the model.
    with_stress
        Whether to request the stress.

    Returns
    -------
    dict[str, Any]
        Predicted properties in eV, eV/Å and eV/Å^3 that passed the checks, and the
        error message of each failed property.
    """
    # pass the geometry only
    structure = Atoms(
        numbers=atoms.numbers,
        positions=atoms.positions,
        cell=atoms.cell,
        pbc=atoms.pbc,
    )
    structure.calc = calc
    result: dict[str, Any] = {}

    try:
        energy = np.ravel(structure.get_potential_energy())
        result["energy"] = checked(energy, "energy")[0]
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"

    try:
        result["forces"] = checked(structure.get_forces(), "forces")
    except Exception as error:
        result["forces_error"] = f"{type(error).__name__}: {error}"

    if with_stress:
        try:
            result["stress"] = checked(structure.get_stress(voigt=True), "stress")
        except Exception as error:
            result["stress_error"] = f"{type(error).__name__}: {error}"

    return result


def run_benchmark(model_name: str, model: Any, data_root: Path, out_root: Path) -> None:
    """
    Predict every distinct structure of each dataset.

    Parameters
    ----------
    model_name
        Name of the model.
    model
        Model of the registry.
    data_root
        Directory of the extracted archive, holding datasets.json.
    out_root
        Root of the outputs, with a folder per model and dataset.
    """
    calc = model.get_calculator(precision="high")

    for dataset in load_datasets(data_root):
        structures = load_structures(data_root / dataset["id"])
        desc = f"{dataset['label']} structures for {model_name}"
        rows = []

        for entry in tqdm(structures, desc=desc):
            prediction = predict(entry["atoms"], calc, entry["bulk"])
            rows.append({"frames": entry["frames"], **prediction})

        out_dir = out_root / model_name / dataset["id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "predictions.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )

        failed = [row for row in rows if any(key in row for key in ERROR_KEYS)]

        if failed:
            first = next(failed[0][key] for key in ERROR_KEYS if key in failed[0])
            warn(
                f"{desc}: {len(failed)} of {len(rows)} structures have failed "
                f"properties, first: {first}",
                stacklevel=2,
            )


@pytest.mark.medium
@pytest.mark.parametrize("mlip", MODELS.items())
def test_madbench_predictions(mlip: tuple[str, Any]) -> None:
    """
    Predict every distinct structure of the MADBench samples.

    Parameters
    ----------
    mlip
        Name of model and model to get calculator.
    """
    model_name, model = mlip

    if reads_state(model):
        pytest.skip(f"{model_name} reads a charge or spin, not supported yet")

    data_root = download_s3_data(key=S3_KEY, filename=S3_FILENAME) / ARCHIVE_ROOT

    # the mock run also keeps the labels the analysis reads
    if model_name == "mock":
        labels = OUT_PATH / "mock" / ARCHIVE_ROOT
        shutil.copytree(data_root, labels, dirs_exist_ok=True)

    run_benchmark(model_name, model, data_root, OUT_PATH)
