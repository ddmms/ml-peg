"""Run MADBench calculations on the MAD-2 test split and the external datasets."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
import hashlib
from importlib.metadata import PackageNotFoundError, packages_distributions, version
import json
from pathlib import Path
import shutil
from typing import Any
from warnings import warn

from ase import Atoms
from ase.calculators.calculator import Calculator, PropertyNotImplementedError
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
import numpy as np
import pytest
from tqdm import tqdm

from ml_peg.calcs.madbench.errors.inputs import (
    ARCHIVE_ROOT,
    S3_FILENAME,
    S3_KEY,
    load_datasets,
    prediction_rows,
    structure_key,
)
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

CALC_VERSION = 2

# one label file per reference
LABEL_FILES = (
    "mad2_r2scan",
    "omat24",
    "matpes_pbe",
    "matpes_r2scan",
    "mptrj",
    "alexandria",
)

OUT_PATH = Path(__file__).parent / "outputs"

PRECISION = "high"

# the device is left out so other devices reuse predictions
FINGERPRINT_ATTRS = (
    "module",
    "class_name",
    "name",
    "model_name",
    "task_name",
    "kwargs",
    "overrides",
    "inference_settings",
    "repo_id",
    "filename",
    "revision",
    "compile",
    "default_dtype",
    "trained_on_dispersion",
    "dispersion_kwargs",
)

ERROR_KEYS = ("error", "forces_error", "stress_error")

# calculators that use the geometry only
GEOMETRY_ONLY = {
    "DP",
    "FAIRChemCalculator",
    "grace_fm",
    "mace_mp",
    "MatterSimCalculator",
    "MLFFCalculator",
    "NequIPCalc",
    "ORBCalculator",
    "SevenNetCalculator",
    "TACEAseCalc",
    "UPETCalculator",
}

# calculators that read charge and spin
STATE_INPUTS = {"AIMNetCalc", "mace_omol", "So3lrCalculator"}

# skip reasons
READS_STATE = "the model reads a charge and spin multiplicity, not supported yet"
SINGLET_ONLY = "the model stands for neutral singlets only, not supported yet"
UNVERIFIED = "the calculator is not verified to predict from the geometry alone"

# heavier atoms break UMA and MatterSim without an error
MAX_ATOMIC_NUMBER = {"FAIRChemCalculator": 99, "MatterSimCalculator": 94}


@cache
def library_versions(module: str) -> dict[str, str]:
    """
    Get the versions of the distributions that provide a module.

    Parameters
    ----------
    module
        Dotted module path of the calculator.

    Returns
    -------
    dict[str, str]
        Version of each distribution, empty when none is installed.
    """
    versions = {}

    for dist in sorted(set(packages_distributions().get(module.split(".")[0], []))):
        try:
            versions[dist] = version(dist)
        except PackageNotFoundError:
            continue

    return versions


def model_fingerprint(model: Any) -> str:
    """
    Get a hash of the model configuration, not of its weights.

    Parameters
    ----------
    model
        Model of the registry.

    Returns
    -------
    str
        The sha256 of the calculation version, the model wrapper and configuration,
        the precision and the version of the calculator library, where known.
    """
    module = getattr(model, "module", None)
    payload = {
        "calc_version": CALC_VERSION,
        "wrapper": type(model).__name__,
        "config": {attr: getattr(model, attr, None) for attr in FINGERPRINT_ATTRS},
        "precision": PRECISION,
        "versions": library_versions(module) if isinstance(module, str) else {},
    }
    text = json.dumps(payload, sort_keys=True, default=str)

    return hashlib.sha256(text.encode()).hexdigest()


def state_skip_reason(model: Any) -> str | None:
    """
    Get why a model is not run on the benchmark.

    Parameters
    ----------
    model
        Model of the registry.

    Returns
    -------
    str | None
        Reason for a model that reads a charge or spin, stands for neutral singlets
        only or is not verified. None for a model that predicts from the geometry
        alone, UMA materials tasks included.
    """
    calculator = getattr(model, "class_name", None) or type(model).__name__
    kwargs = getattr(model, "kwargs", None) or {}

    # omol tasks of UMA and Orb read charge and spin
    reads_state = (
        calculator in STATE_INPUTS
        or getattr(model, "task_name", None) == "omol"
        or (calculator == "ORBCalculator" and str(model.name).endswith("omol"))
    )

    if reads_state:
        return READS_STATE

    # the MACE-MH-1 omol head has no charge or spin input
    if calculator == "mace_off" or kwargs.get("head") == "omol":
        return SINGLET_ONLY

    if calculator not in GEOMETRY_ONLY:
        return UNVERIFIED

    return None


def load_structures(data_path: Path, classes: list[str]) -> list[dict[str, Any]]:
    """
    Collect the distinct model inputs of the label files of one dataset.

    Parameters
    ----------
    data_path
        Folder of the dataset.
    classes
        Frame classes the dataset declares.

    Returns
    -------
    list[dict[str, Any]]
        Each structure with the (file, frame id) pairs it labels, whether any of
        them is a bulk frame, and the sha256 of the model input.
    """
    names = [name for name in LABEL_FILES if (data_path / f"{name}.xyz").exists()]

    if not names:
        raise FileNotFoundError(f"no label file in {data_path}")

    structures: dict[bytes, dict[str, Any]] = {}

    for name in names:
        for atoms in read(data_path / f"{name}.xyz", ":"):
            if atoms.info["class"] not in classes:
                raise ValueError(
                    f"{name} frame {atoms.info['id']} has undeclared class "
                    f"{atoms.info['class']!r}"
                )

            key = structure_key(atoms)
            entry = structures.setdefault(
                key,
                {
                    "atoms": atoms,
                    "frames": [],
                    "bulk": False,
                    "input_sha256": hashlib.sha256(key).hexdigest(),
                },
            )
            identity = atoms.info["id"]
            if isinstance(identity, np.generic):
                identity = identity.item()
            entry["frames"].append([name, identity])
            entry["bulk"] = entry["bulk"] or atoms.info["class"] == "bulk"

    return list(structures.values())


def describe(error: Exception) -> str:
    """
    Get the message saved for a failed calculation.

    Parameters
    ----------
    error
        Raised exception.

    Returns
    -------
    str
        Exception type and message.
    """
    return f"{type(error).__name__}: {error}"


def checked(values: Any, shape: tuple[int, ...], name: str) -> list:
    """
    Get a predicted property as a list after checking its shape and values.

    Parameters
    ----------
    values
        Property returned by the calculator.
    shape
        Expected shape.
    name
        Name of the property, for the error message.

    Returns
    -------
    list
        The property as nested lists of floats.
    """
    array = np.asarray(values, dtype=float)

    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} is not finite")

    return array.tolist()


def predict(
    atoms: Atoms,
    calc: Callable[[], Calculator],
    with_stress: bool,
    max_atomic_number: int | None = None,
) -> dict[str, Any]:
    """
    Predict the energy, forces and, for bulk frames, stress of one structure.

    Parameters
    ----------
    atoms
        Structure to evaluate.
    calc
        Gets the calculator of the model, called only when the frame is predicted.
    with_stress
        Whether to request the stress.
    max_atomic_number
        Largest atomic number the calculator covers, None when it raises by itself.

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
    natoms = len(structure)
    result: dict[str, Any] = {"natoms": natoms}

    # a heavier atom may break the CUDA context of the run
    if max_atomic_number is not None and structure.numbers.max() > max_atomic_number:
        heaviest = int(structure.numbers.max())
        message = f"covers atomic numbers up to {max_atomic_number}, got {heaviest}"

        return {**result, "error": f"ValueError: calculator {message}"}

    structure.calc = calc()

    try:
        energy = np.ravel(structure.get_potential_energy())
        result["energy"] = checked(energy, (1,), "energy")[0]
    except Exception as error:
        result["error"] = describe(error)

    try:
        result["forces"] = checked(structure.get_forces(), (natoms, 3), "forces")
    except Exception as error:
        result["forces_error"] = describe(error)

    if with_stress:
        try:
            stress = structure.get_stress(voigt=True)
            result["stress"] = checked(stress, (6,), "stress")
        except PropertyNotImplementedError:
            result["stress_skipped"] = "the calculator does not implement stress"
        except Exception as error:
            result["stress_error"] = describe(error)

    return result


def cached_rows(
    out_file: Path, structures: list[dict[str, Any]], fingerprint: str
) -> dict[str, dict[str, Any]]:
    """
    Read the saved predictions that are still valid.

    Parameters
    ----------
    out_file
        Predictions of an earlier run, which may be missing or cut.
    structures
        Current structures of the dataset, from `load_structures`.
    fingerprint
        Current fingerprint of the model, from `model_fingerprint`.

    Returns
    -------
    dict[str, dict[str, Any]]
        Kept row of each input sha256, in structure order, with the current frames.
    """
    if not out_file.exists():
        return {}

    expected = {entry["input_sha256"]: entry for entry in structures}
    rows = {}

    for row in prediction_rows(out_file):
        if not isinstance(row, dict) or row.get("model_sha256") != fingerprint:
            continue

        # failed properties are retried
        if any(key in row for key in ERROR_KEYS):
            continue

        entry = expected.get(row.get("input_sha256"))

        # rows without stress are redone when stress is needed
        if entry is None or (entry["bulk"] and not row.get("stress_requested")):
            continue

        rows[entry["input_sha256"]] = {**row, "frames": entry["frames"]}

    return {sha: rows[sha] for sha in expected if sha in rows}


def write_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    """
    Replace a JSON lines file in one step.

    Parameters
    ----------
    path
        File to write.
    rows
        Rows to write.
    """
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tmp.replace(path)


def write_extxyz(
    path: Path, structures: list[dict[str, Any]], rows: dict[str, dict[str, Any]]
) -> None:
    """
    Write the predictions of a dataset as extended XYZ.

    Parameters
    ----------
    path
        File to write.
    structures
        Structures of the dataset, from `load_structures`.
    rows
        Row of each input sha256.
    """
    images = []

    for entry in structures:
        row = rows[entry["input_sha256"]]
        source = entry["atoms"]
        atoms = Atoms(
            numbers=source.numbers,
            positions=source.positions,
            cell=source.cell,
            pbc=source.pbc,
        )
        atoms.info["input_sha256"] = row["input_sha256"]
        atoms.info["model_sha256"] = row["model_sha256"]

        # the extxyz comment line needs one line without double quotes
        for key in (*ERROR_KEYS, "stress_skipped"):
            if key in row:
                atoms.info[key] = " ".join(str(row[key]).replace('"', "'").split())

        results = {
            key: np.asarray(row[key])
            for key in ("energy", "forces", "stress")
            if key in row
        }
        if results:
            atoms.calc = SinglePointCalculator(atoms, **results)

        images.append(atoms)

    tmp = path.with_name(f"{path.name}.tmp")
    write(tmp, images, format="extxyz")
    tmp.replace(path)


def run_dataset(
    model: Any,
    data_path: Path,
    out_dir: Path,
    fingerprint: str,
    calc: Callable[[], Calculator],
    classes: list[str],
    desc: str,
) -> dict[str, dict[str, Any]]:
    """
    Predict every distinct structure of one dataset, reusing valid saved rows.

    Parameters
    ----------
    model
        Model of the registry.
    data_path
        Folder of the dataset.
    out_dir
        Output folder of the model and dataset.
    fingerprint
        Fingerprint of the model, from `model_fingerprint`.
    calc
        Gets the calculator of the model, called only when a frame is predicted.
    classes
        Frame classes the dataset declares.
    desc
        Progress bar label.

    Returns
    -------
    dict[str, dict[str, Any]]
        Row of each input sha256.
    """
    structures = load_structures(data_path, classes)
    limit = MAX_ATOMIC_NUMBER.get(getattr(model, "class_name", None))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "predictions.jsonl"

    # drops rows of other inputs or a stale model
    rows = cached_rows(out_file, structures, fingerprint)
    write_lines(out_file, list(rows.values()))

    with out_file.open("a") as handle:
        for entry in tqdm(structures, desc=desc):
            if entry["input_sha256"] in rows:
                continue

            row = {
                "frames": entry["frames"],
                "input_sha256": entry["input_sha256"],
                "model_sha256": fingerprint,
                "stress_requested": entry["bulk"],
                **predict(entry["atoms"], calc, entry["bulk"], limit),
            }
            rows[entry["input_sha256"]] = row
            handle.write(json.dumps(row) + "\n")
            handle.flush()

    write_extxyz(out_dir / "predictions.xyz", structures, rows)

    failed = [row for row in rows.values() if any(key in row for key in ERROR_KEYS)]
    if failed:
        first = next(failed[0][key] for key in ERROR_KEYS if key in failed[0])
        warn(
            f"{desc}: {len(failed)} of {len(rows)} structures have failed "
            f"properties, first: {first}",
            stacklevel=2,
        )

    return rows


def run_benchmark(model_name: str, model: Any, data_root: Path, out_root: Path) -> None:
    """
    Predict every dataset of the archive in turn with one model.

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
    fingerprint = model_fingerprint(model)

    # load the calculator only when needed
    calc = cache(lambda: model.get_calculator(precision=PRECISION))
    usable = False

    for dataset in load_datasets(data_root):
        rows = run_dataset(
            model,
            data_root / dataset["id"],
            out_root / model_name / dataset["id"],
            fingerprint,
            calc,
            dataset["classes"],
            f"{dataset['label']} structures for {model_name}",
        )
        usable = usable or any(
            key in row
            for row in rows.values()
            for key in ("energy", "forces", "stress")
        )

    # the run log then records the model as failed
    if not usable:
        raise RuntimeError(f"{model_name} gave no usable prediction")


@pytest.mark.test_suite("madbench")
@pytest.mark.medium
@pytest.mark.parametrize("mlip", MODELS.items())
def test_madbench_predictions(mlip: tuple[str, Any]) -> None:
    """
    Predict every distinct structure of the MAD-2 and external datasets.

    Parameters
    ----------
    mlip
        Name of model and model to get calculator.
    """
    model_name, model = mlip
    reason = None if model_name == "mock" else state_skip_reason(model)

    if reason:
        pytest.skip(f"{model_name}: {reason}")

    data_root = download_s3_data(key=S3_KEY, filename=S3_FILENAME) / ARCHIVE_ROOT

    # the mock run also keeps the labels the analysis reads
    if model_name == "mock":
        labels = OUT_PATH / "mock" / ARCHIVE_ROOT
        shutil.rmtree(labels, ignore_errors=True)
        shutil.copytree(data_root, labels)

    run_benchmark(model_name, model, data_root, OUT_PATH)
