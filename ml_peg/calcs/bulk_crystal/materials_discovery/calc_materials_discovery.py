"""Run calculations for the WBM materials-discovery benchmark."""

from __future__ import annotations

from contextlib import suppress
from io import StringIO
from pathlib import Path
from typing import Any
from warnings import warn

from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.io import iread, read, write
from ase.optimize import FIRE
import numpy as np
import pytest
from tqdm import tqdm

from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)
OUT_PATH = Path(__file__).parent / "outputs"

# Default relaxation settings of Matbench Discovery
FMAX = 0.05  # eV/Å
MAX_STEPS = 500


def get_data_path() -> Path:
    """
    Download the benchmark inputs.

    Returns
    -------
    Path
        Path to the extracted input directory.
    """
    return (
        download_s3_data(
            key="inputs/bulk_crystal/materials_discovery/materials_discovery.zip",
            filename="materials_discovery.zip",
        )
        / "materials_discovery"
    )


def relax(atoms: Atoms) -> tuple[float, bool]:
    """
    Relax a structure in place with its attached calculator.

    Parameters
    ----------
    atoms
        Structure, relaxed with FIRE and the Fréchet cell filter.

    Returns
    -------
    tuple[float, bool]
        Energy of the relaxed structure (eV), ``nan`` if the model gave a non-finite
        energy, force or stress, and whether the relaxation converged.
    """
    optimizer = FIRE(FrechetCellFilter(atoms), logfile=None)
    for converged in optimizer.irun(fmax=FMAX, steps=MAX_STEPS):  # noqa: B007
        # Stop here instead of running all remaining steps on nan positions
        if not np.isfinite(np.append(atoms.get_forces(), atoms.get_stress())).all():
            return np.nan, False
    energy = atoms.get_potential_energy()
    return (float(energy) if np.isfinite(energy) else np.nan), bool(converged)


def load_relaxed(path: Path, structures: list[Atoms]) -> list[Atoms]:
    """
    Load the structures relaxed by an interrupted run.

    Parameters
    ----------
    path
        File the run was writing to.
    structures
        All structures to relax.

    Returns
    -------
    list[Atoms]
        Relaxed structures, without one that was only partly written. Empty if they
        are not the first of ``structures``, which have then changed since.
    """
    relaxed = []
    if path.exists():
        # Without a partly written last line, which might still be valid
        text = path.read_text()
        text = text[: text.rfind("\n") + 1]
        # ASE raises many types of errors for a partly written structure
        with suppress(Exception):
            for atoms in iread(StringIO(text), index=":", format="extxyz"):
                relaxed.append(atoms)
    mat_ids = [atoms.info["mat_id"] for atoms in structures[: len(relaxed)]]
    return relaxed if [atoms.info["mat_id"] for atoms in relaxed] == mat_ids else []


@pytest.mark.slow
@pytest.mark.test_suite("matbench-discovery")
@pytest.mark.parametrize("mlip", MODELS.items())
def test_materials_discovery(mlip: tuple[str, Any]) -> None:
    """
    Relax the unrelaxed WBM structures and get their energies.

    Parameters
    ----------
    mlip
        Name of model use and model to get calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")
    structures = read(get_data_path() / "structures.extxyz", index=":")

    write_dir = OUT_PATH / model_name
    write_dir.mkdir(parents=True, exist_ok=True)

    # Saved after every relaxation, so that an interrupted run resumes where it stopped
    partial_path = write_dir / "structures.partial.extxyz"
    relaxed = load_relaxed(partial_path, structures)
    write(partial_path, relaxed)

    for atoms in tqdm(
        structures[len(relaxed) :],
        desc=model_name,
        initial=len(relaxed),
        total=len(structures),
    ):
        atoms.info.update({"charge": 0, "spin": 1})
        atoms.calc = calc
        try:
            energy, converged = relax(atoms)
        except Exception as exc:
            warn(
                f"Error relaxing {atoms.info['mat_id']} with {model_name}: {exc}",
                stacklevel=2,
            )
            energy, converged = np.nan, False
        atoms.calc = None
        atoms.info.update({"mlip_energy": energy, "converged": converged})
        write(partial_path, atoms, append=True)

    partial_path.replace(write_dir / "structures.extxyz")
