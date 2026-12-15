"""Run calculations for SSE RDF benchmark tests."""

from __future__ import annotations

from collections.abc import Generator
from copy import copy
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any
from warnings import warn

from ase import Atoms, io, units
from ase.calculators.calculator import Calculator
from ase.io import Trajectory
from ase.md.nose_hoover_chain import NoseHooverChainNVT
from ase.md.velocitydistribution import (
    MaxwellBoltzmannDistribution,
    Stationary,
    ZeroRotation,
)
import numpy as np
import pytest

from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS: dict[str, Any] = load_models(models=current_models)

OUT_PATH: Path = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1

# Benchmark parameters
TOTAL_TIME_NS: float = 1.0  # ns
DELTA_T_FS: float = 0.5
SEED: int = 0
FRAME_FREQUENCY: int = 15
NSTEPS: int = int(TOTAL_TIME_NS * 1e6 / DELTA_T_FS)

EQUI_TIME_NS: float = 0.005  # 5 ps
N_EQUI_STEPS: int = int(EQUI_TIME_NS * 1e6 / DELTA_T_FS)
N_EQUI_FRAMES: int = N_EQUI_STEPS // FRAME_FREQUENCY
TCHAIN: int = 10

N_SYSTEMS: int = 49


def check_md_state(atoms: Atoms) -> None:
    """
    Raise if an MD configuration has exploded numerically.

    The thermostat does not raise on non-finite forces, so without this check an
    exploded trajectory would run to its final step and be reported as complete.

    Parameters
    ----------
    atoms
        Current MD configuration.

    Raises
    ------
    RuntimeError
        If positions, energy or forces are non-finite.
    """
    values_are_finite = (
        np.all(np.isfinite(atoms.get_positions()))
        and np.isfinite(atoms.get_potential_energy())
        and np.all(np.isfinite(atoms.get_forces()))
    )
    if not values_are_finite:
        raise RuntimeError("MD state contains non-finite values")


def get_systems(data_dir: Path) -> Generator[tuple[Path, float, str], None, None]:
    """
    Discover all SSE RDF systems from the extracted data directory.

    Walks the directory tree looking for POSCAR files under the structure
    ``{system}/stoichiometric/{temperature}K/POSCAR``.

    Parameters
    ----------
    data_dir
        Path to the top-level SSEs_data directory.

    Returns
    -------
    Generator[tuple[Path, float, str], None, None]
        Generator yielding (poscar_dir, temperature, system_name) for each system.
    """
    for poscar_file in sorted(data_dir.rglob(pattern="POSCAR")):
        temp_dir: Path = poscar_file.parent
        compound_dir: Path = temp_dir.parent.parent

        temperature = float(temp_dir.name.rstrip("K"))
        system_name = f"{compound_dir.name}_{temp_dir.parent.name}_{temp_dir.name}"
        yield temp_dir, temperature, system_name


def ssemd_input_dir() -> Path:
    """
    Get the cached SSEMD reference dataset.

    Returns
    -------
    Path
        Extracted dataset directory.
    """
    return (
        download_s3_data(
            key="inputs/electrolytes/SSEMD/SSEMD.zip", filename="SSEMD.zip"
        )
        / "SSEMD"
    )


def system_info(systems) -> dict[str, list]:
    """
    Read the system labels and elements from the reference POSCARs.

    Parameters
    ----------
    systems
        Reference systems in calculation order.

    Returns
    -------
    dict[str, list]
        Aligned system names and element lists for the app.
    """
    names, elements = [], []
    for directory, _, name in systems:
        atoms = io.read(directory / "POSCAR", format="vasp")
        names.append(name)
        elements.append(sorted(set(atoms.get_chemical_symbols())))
    if len(names) != N_SYSTEMS or len(set(names)) != N_SYSTEMS:
        raise ValueError(f"Expected {N_SYSTEMS} distinct SSEMD reference systems")
    return {"system": names, "elements": elements}


def system_output_dir(root: Path, model: str, system: str) -> Path:
    """
    Organise a system's outputs before starting or resuming its calculation.

    Parameters
    ----------
    root
        Benchmark output directory.
    model
        Model identifier.
    system
        Compound, composition and temperature identifier.

    Returns
    -------
    Path
        Directory containing this run's trajectory, log and status.
    """
    model_dir = root / model
    directory = model_dir / system
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in (".traj", ".log", "_status.json"):
        legacy = model_dir / f"{system}_{model}{suffix}"
        if legacy.exists():
            target = directory / legacy.name
            if target.exists():
                raise FileExistsError(f"Both {legacy} and {target} exist")
            legacy.rename(target)
    return directory


@pytest.mark.very_slow
@pytest.mark.parametrize(argnames="mlip", argvalues=MODELS.items())
def test_ssemd_benchmark(mlip: tuple[str, Any], system_id: int) -> None:
    """
    Run SSE RDF benchmark test.

    Runs NVT molecular dynamics using a Nosé-Hoover chain thermostat
    for each system.

    Parameters
    ----------
    mlip
        Name of model and model to get calculator.
    system_id
        Identifier of the SSE system to run MD on.
    """
    model_name, model = mlip
    calc: Calculator = model.get_calculator(precision="low")

    timestep: float = DELTA_T_FS * units.fs
    tdamp: float = 100 * timestep

    systems = list(get_systems(ssemd_input_dir()))
    info_path = OUT_PATH / "systems.json"
    if not info_path.exists():
        OUT_PATH.mkdir(parents=True, exist_ok=True)
        contents = json.dumps(system_info(systems))
        with NamedTemporaryFile(mode="w", dir=OUT_PATH, delete=False) as tmp:
            temp_path = Path(tmp.name)
            tmp.write(contents)
        temp_path.replace(info_path)

    poscar_dir, temperature, system_name = systems[system_id]
    poscar_file: Path = poscar_dir / "POSCAR"

    file_name = f"{system_name}_{model_name}"

    # Write output directory
    write_dir = system_output_dir(OUT_PATH, model_name, system_name)

    # Save reference RDFs for the analysis
    ref_dir = OUT_PATH / "AIMD_ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    saved_ref_file = ref_dir / f"{system_name}_rdf_aimd.pkl"
    if not saved_ref_file.exists():
        # Publish only complete copies when multiple models start the same system.
        with NamedTemporaryFile(dir=ref_dir, delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            shutil.copy(poscar_dir / "rdf_aimd.pkl", temp_path)
            temp_path.replace(saved_ref_file)
        finally:
            temp_path.unlink(missing_ok=True)

    log_path: Path = write_dir / f"{file_name}.log"
    traj_path: Path = write_dir / f"{file_name}.traj"

    # Restart if existing
    nsteps_done: int = 0
    if traj_path.exists():
        try:
            existing = Trajectory(filename=str(traj_path))
            atoms: Atoms = existing[-1]
            nsteps_done = (len(existing) - 1) * FRAME_FREQUENCY
            existing.close()
        except Exception as exc:  # noqa: BLE001
            print(f"Could not restart from {traj_path}: {exc}")
            nsteps_done = 0

    if nsteps_done == 0:
        atoms_initial: Atoms | list[Atoms] = io.read(
            filename=poscar_file, format="vasp"
        )
        atoms = atoms_initial.copy()  # type: ignore[assignment]

        rng = np.random.RandomState(seed=SEED)
        MaxwellBoltzmannDistribution(
            atoms, temperature_K=temperature, force_temp=True, rng=rng
        )
        Stationary(atoms)
        ZeroRotation(atoms)

    # Set before the MD so the metadata is written out with every frame
    atoms.info.update(
        {
            "charge": 0,
            "spin": 1,
            "system": system_name,
            "temperature": temperature,
            "delta_t": DELTA_T_FS,
            "nsteps": NSTEPS,
        }
    )
    atoms.calc = copy(calc)

    md_nvt = NoseHooverChainNVT(
        atoms=atoms,
        timestep=timestep,
        temperature_K=temperature,
        tdamp=tdamp,
        tchain=TCHAIN,
        logfile=str(log_path),
        trajectory=str(traj_path),
        loginterval=FRAME_FREQUENCY,
        append_trajectory=True,
    )
    md_nvt.nsteps = nsteps_done
    md_nvt.attach(check_md_state, interval=FRAME_FREQUENCY, atoms=atoms)

    failure: str | None = None
    start_time: float = perf_counter()
    try:
        md_nvt.run(steps=max(NSTEPS - nsteps_done, 0))
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        warn(f"Error running MD: {exc}", stacklevel=2)

    status: dict[str, Any] = {
        "stable": failure is None and md_nvt.nsteps >= NSTEPS,
        "completed_steps": md_nvt.nsteps,
        "completed_time_ps": md_nvt.nsteps * DELTA_T_FS / 1000,
        "expected_steps": NSTEPS,
        "failure": failure,
        "walltime_seconds": perf_counter() - start_time,
        "model": model_name,
        "system": system_name,
        "temperature": temperature,
        "seed": SEED,
    }
    status_path: Path = write_dir / f"{file_name}_status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n")
