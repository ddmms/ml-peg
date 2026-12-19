"""Run calculations for the WBM materials-discovery benchmark."""

from __future__ import annotations

from hashlib import file_digest
from io import StringIO
from pathlib import Path
from shutil import copyfile
from typing import Any
from uuid import uuid4
from warnings import warn

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.filters import FrechetCellFilter
from ase.io import iread, read, write
from ase.optimize import LBFGS
import numpy as np
import pytest
from tqdm import tqdm

from ml_peg.calcs.bulk_crystal.materials_discovery.prepare_inputs import (
    ARCHIVE_NAME,
    RELAXED_ARCHIVE_NAME,
)
from ml_peg.calcs.utils.run_log import model_config
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)
OUT_PATH = Path(__file__).parent / "outputs"
CALC_VERSION = 3

# Match the force threshold and step limit of Matbench Discovery.
FMAX = 0.05  # eV/Å
MAX_STEPS = 500


class GuardedLBFGS(LBFGS):
    """
    Prevent negative curvature from turning a downhill step uphill.

    Remove this workaround once all supported ASE versions fix
    `issue 2078 <https://gitlab.com/ase/ase/-/work_items/2078>`__.
    """

    def update(self, pos, forces, r0, f0):
        """
        Give unreliable curvature pairs zero weight in the L-BFGS history.

        Parameters
        ----------
        pos, forces
            Current positions and forces.
        r0, f0
            Previous positions and forces, or None on the first step.
        """
        with np.errstate(divide="ignore"):
            super().update(pos, forces, r0, f0)
        history = getattr(self, "state", self)  # ASE 3.28 stores history on self.
        if history.rho and history.y[-1] @ history.s[-1] <= 1e-12:
            history.rho[-1] = 0.0


def get_data_path(archive: str = ARCHIVE_NAME) -> Path:
    """
    Download a benchmark input archive.

    Parameters
    ----------
    archive
        Name of the archive. Default is the unrelaxed structures.

    Returns
    -------
    Path
        Path to the extracted input directory.
    """
    return (
        download_s3_data(
            key=f"inputs/bulk_crystal/materials_discovery/{archive}.zip",
            filename=f"{archive}.zip",
        )
        / archive
    )


def stage_pbe_relaxed(structures: list[Atoms]) -> None:
    """
    Copy the PBE(+U) relaxed structures to the outputs, where the analysis reads them.

    They are the reference of the structure metrics, shared by all models.

    Parameters
    ----------
    structures
        Unrelaxed benchmark structures, in sample order.

    Raises
    ------
    ValueError
        If the archive holds other structures, compositions or another order than
        the sample.
    """
    path = get_data_path(RELAXED_ARCHIVE_NAME) / "relaxed.extxyz"
    relaxed = read(path, index=":")
    if len(relaxed) != len(structures) or any(
        ref.info["mat_id"] != atoms.info["mat_id"]
        or not np.array_equal(np.sort(ref.numbers), np.sort(atoms.numbers))
        for ref, atoms in zip(relaxed, structures, strict=False)
    ):
        raise ValueError("The relaxed structures do not match the benchmark sample")
    reference_dir = OUT_PATH / "references"
    reference_dir.mkdir(parents=True, exist_ok=True)
    # Every model's run stages this file, so a failed or concurrent copy must not
    # leave a partial one where the analysis and other runs read it
    partial_path = reference_dir / f".pbe_relaxed-{uuid4().hex}.extxyz"
    try:
        copyfile(path, partial_path)
        partial_path.replace(reference_dir / "pbe_relaxed.extxyz")
    finally:
        partial_path.unlink(missing_ok=True)


def relax(atoms: Atoms) -> bool:
    """
    Relax a structure in place with its attached calculator.

    Parameters
    ----------
    atoms
        Structure, relaxed with L-BFGS and the Fréchet cell filter.

    Returns
    -------
    bool
        Whether the relaxation converged. The final results stay attached to the atoms.

    Raises
    ------
    ValueError
        If the model gives non-finite energy, forces or stress at any step.
    """
    optimizer = GuardedLBFGS(FrechetCellFilter(atoms), logfile=None)
    for converged in optimizer.irun(fmax=FMAX, steps=MAX_STEPS):
        energy = atoms.get_potential_energy()
        forces, stress = atoms.get_forces(), atoms.get_stress()
        if not (
            np.isfinite(energy)
            and np.isfinite(forces).all()
            and np.isfinite(stress).all()
        ):
            raise ValueError("Non-finite energy, forces or stress")
        if converged:
            break
    # ASE tests convergence on both atomic and cell forces.
    target = optimizer.optimizable
    atoms.info.update(
        n_steps=optimizer.nsteps, fmax=target.gradient_norm(target.get_gradient())
    )
    atoms.calc = SinglePointCalculator(
        atoms, energy=energy, forces=forces, stress=stress
    )
    return bool(converged)


def resume_index(path: Path, structures: list[Atoms]) -> int:
    """
    Keep the complete prefix of an interrupted run.

    Parameters
    ----------
    path
        File the run was writing to.
    structures
        All structures to relax.

    Returns
    -------
    int
        Index of the first structure still to relax.
    """
    if not path.is_file():
        return 0
    # Even a truncated coordinate can parse as a number. Drop any unfinished line.
    text = path.read_text()
    stream = StringIO(text[: text.rfind("\n") + 1])
    complete = []
    try:
        for atoms in iread(stream, index=":", format="extxyz"):
            expected = structures[len(complete)]
            if (
                atoms.info["mat_id"] != expected.info["mat_id"]
                or atoms.calc is None
                or "energy" not in atoms.calc.results
                or "converged" not in atoms.info
            ):
                break
            complete.append(atoms)
    except Exception as exc:
        warn(f"Discarding incomplete checkpoint tail in {path}: {exc}", stacklevel=2)
    # A second interruption during recovery must not destroy the original checkpoint.
    recovered = path.with_suffix(".recovering.extxyz")
    write(recovered, complete)
    recovered.replace(path)
    return len(complete)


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
    inputs = get_data_path() / "structures.extxyz"
    structures = read(inputs, index=":")
    stage_pbe_relaxed(structures)

    write_dir = OUT_PATH / model_name
    write_dir.mkdir(parents=True, exist_ok=True)

    # Hide checkpoints from the run log and never reuse a different protocol or input.
    with inputs.open("rb") as file:
        digest = file_digest(file, "sha256")
    digest.update(str(model_config(model_name)["config_sha256"]).encode())
    partial_path = (
        write_dir / f".structures-v{CALC_VERSION}-{digest.hexdigest()[:16]}.extxyz"
    )
    start = resume_index(partial_path, structures)

    for atoms in tqdm(
        structures[start:],
        desc=model_name,
        initial=start,
        total=len(structures),
    ):
        atoms.info.update({"charge": 0, "spin": 1})
        atoms.calc = calc
        try:
            atoms.info["converged"] = relax(atoms)
        except Exception as exc:
            warn(
                f"Error relaxing {atoms.info['mat_id']} with {model_name}: {exc}",
                stacklevel=2,
            )
            atoms.calc = SinglePointCalculator(atoms, energy=np.nan)
            atoms.info["converged"] = False
        write(partial_path, atoms, append=True)

    partial_path.replace(write_dir / "structures.extxyz")
