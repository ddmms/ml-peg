"""
Run calculations for the stress consistency physicality test.

For a conservative model the stress is the strain derivative of one scalar
energy, so two identities follow that need no reference calculation:

- Stress-energy consistency: the stress is the volume-normalised strain
  derivative of the energy, sigma = (1/V) dE/d(strain).
- Strain-strain symmetry: the second strain derivative of the energy (built from
  how the stress responds to a strain) is a symmetric matrix.

For every structure this calculation evaluates energy and stress at the
structure itself and at +/- one and two small strains along each of the six
Voigt components (cell and atoms deformed affinely). The finite differences and
deviations are formed during analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from warnings import warn

from ase import Atoms
from ase.io import read, write
import numpy as np
import pytest
from tqdm import tqdm

from ml_peg.calcs.physicality.stress_consistency.generate_water_boxes import (
    S3_FILENAME,
    S3_KEY,
    STRUCTURE_NAMES,
    WATER_BOXES_PATH,
)
from ml_peg.calcs.utils.strain import strained, voigt_strain_matrix
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

OUT_PATH = Path(__file__).parent / "outputs"

# Copy of the water boxes written alongside the model outputs, so the analysis
# reads the evaluated structures without downloading anything
STRUCTURES_FILENAME = WATER_BOXES_PATH.name

# Bumped when a change here would change the results produced
CALC_VERSION = 1

# Central-difference strain step (dimensionless; engineering shear strain for the
# shear components). It balances round-off against truncation: for MACE-MPA-0 the
# deviations of a conservative model stay below 1e-4 in float64 and about 1e-3 in
# float32, whereas a step of 1e-3 raises the float32 floor to 3e-3 and a step of
# 1e-2 raises the float64 floor to 5e-4.
STRAIN_STEP = 3e-3

# Fourth-order central-difference stencil: the weight of each positive multiple k
# of the step, applied to value(+k step) - value(-k step).
STRAIN_STENCIL = {1: 2 / 3, 2: -1 / 12}


def read_structures(path: Path) -> dict[str, Atoms]:
    """
    Read the strained, rattled water boxes from a file.

    Parameters
    ----------
    path
        File holding the water boxes, each named by info "name".

    Returns
    -------
    dict[str, Atoms]
        Water boxes keyed by name, in the order of `STRUCTURE_NAMES`.

    Raises
    ------
    ValueError
        If the file does not hold exactly the boxes of `STRUCTURE_NAMES`.
    """
    structures = {box.info["name"]: box for box in read(path, index=":")}
    if sorted(structures) != sorted(STRUCTURE_NAMES):
        raise ValueError(
            f"Water boxes {sorted(structures)} in {path} do not match the expected "
            f"{STRUCTURE_NAMES}. Delete the file and rerun the calculation."
        )
    return {name: structures[name] for name in STRUCTURE_NAMES}


def load_structures() -> dict[str, Atoms]:
    """
    Get the strained, rattled water boxes, downloading them if not cached.

    Water is within the training domain of models for molecules and for materials
    alike, so every model is tested on chemistry it was trained on. The boxes are
    stored rather than packed at run time, since packmol places molecules
    differently across versions even with the same seed (see
    generate_water_boxes).

    Returns
    -------
    dict[str, Atoms]
        Water boxes keyed by name, in the order of `STRUCTURE_NAMES`.
    """
    data_path = download_s3_data(key=S3_KEY, filename=S3_FILENAME)
    return read_structures(data_path / WATER_BOXES_PATH)


def evaluate(calc, struct: Atoms, model_name: str, struct_name: str) -> Atoms:
    """
    Evaluate energy and stress for `struct`, storing them as info.

    Parameters
    ----------
    calc
        ASE calculator to evaluate with.
    struct
        Structure to evaluate. Modified in place.
    model_name
        Name of the model, used to identify a failed evaluation.
    struct_name
        Name of the structure, used to identify a failed evaluation.

    Returns
    -------
    Atoms
        `struct`, with "energy" and "stress" (Voigt) info attached, NaN if the
        evaluation failed.
    """
    struct.calc = calc
    try:
        energy = struct.get_potential_energy()
        stress = struct.get_stress(voigt=True)
    except Exception as exc:
        warn(
            f"Error calculating energy/stress for model {model_name}, "
            f"structure {struct_name} in stress consistency calculation: {exc}",
            category=RuntimeWarning,
            stacklevel=2,
        )
        energy = np.nan
        stress = np.full(6, np.nan)

    struct.calc = None
    struct.info["energy"] = energy
    struct.info["stress"] = np.asarray(stress, dtype=float)
    return struct


def strained_structures(struct: Atoms) -> list[Atoms]:
    """
    Build the strained copies of `struct` used for finite differences.

    Each copy is labelled with info "component" (Voigt component) and "step" (the
    signed multiple of `STRAIN_STEP`).

    Parameters
    ----------
    struct
        Periodic structure to strain. Not modified.

    Returns
    -------
    list[Atoms]
        Strained copies for every Voigt component and point of `STRAIN_STENCIL`.
    """
    frames = []
    for component in range(6):
        for multiple in STRAIN_STENCIL:
            for step in (multiple, -multiple):
                frame = strained(
                    struct, voigt_strain_matrix(component, step * STRAIN_STEP)
                )
                frame.info.update(component=component, step=step)
                frames.append(frame)
    return frames


@pytest.mark.fast
@pytest.mark.parametrize("mlip", MODELS.items())
def test_stress_consistency(mlip: tuple[str, Any]) -> None:
    """
    Run stress consistency test.

    Evaluates energy and stress for each structure and for its strained copies.
    If the unstrained structure fails (for example, a model without stress), its
    strained copies are not attempted.

    Parameters
    ----------
    mlip
        Name of model use and model to get calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")

    write_dir = OUT_PATH / model_name
    write_dir.mkdir(parents=True, exist_ok=True)

    structures = load_structures()
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    write(OUT_PATH / STRUCTURES_FILENAME, list(structures.values()))

    for struct_name, struct in tqdm(structures.items(), desc=model_name):
        reference = struct.copy()
        reference.info.update(component=0, step=0)
        frames = [reference, *strained_structures(struct)]
        for frame in frames:
            frame.info["charge"] = 0
            frame.info["spin"] = 1

        reference = evaluate(calc, reference, model_name, struct_name)
        if np.isnan(reference.info["energy"]):
            write(write_dir / f"{struct_name}.xyz", [reference])
            continue

        frames = [reference] + [
            evaluate(calc, frame, model_name, struct_name) for frame in frames[1:]
        ]
        write(write_dir / f"{struct_name}.xyz", frames)
