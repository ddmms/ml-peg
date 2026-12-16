"""Calculate aqueous NaCl densities at five molalities using NPT dynamics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import time
from typing import Any

from ase import Atoms, units
from ase.io import Trajectory, read
from ase.md.nose_hoover_chain import IsotropicMTKNPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
import numpy as np
import pytest

from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1
LOGGED_OPTIONS = ("--nacl-input-dir",)

NACL_PAIRS = (4, 8, 12, 16, 20)
NUM_MD_STEPS = 1_000_000
TIMESTEP = 1 * units.fs
LOG_INTERVAL = 100
PROGRESS_INTERVAL = 10_000
ATM = 1.01325 * units.bar
TEMPERATURE_K = 298.0
AU_TO_G_CM3 = 1e24 / units.mol


def get_data_dir() -> Path:
    """
    Locate the starting structures and experimental reference data.

    Returns
    -------
    Path
        Root of the extracted NaCl benchmark archive.
    """
    return (
        download_s3_data(
            filename="nacl_water_density_v1.zip",
            key="inputs/molecular_dynamics/nacl_water_density/nacl_water_density_v1.zip",
        )
        / "nacl_water_density"
    )


def validate_input(atoms: Atoms, pairs: int) -> None:
    """
    Check the periodic solution against its requested salt content.

    Parameters
    ----------
    atoms
        Pre-equilibrated NaCl solution.
    pairs
        Number of NaCl pairs in 270 water molecules.
    """
    if Counter(atoms.get_chemical_symbols()) != Counter(
        H=540, O=270, Na=pairs, Cl=pairs
    ):
        raise ValueError("Expected 270 water molecules and equal Na/Cl counts")
    if not atoms.pbc.all() or atoms.get_volume() <= 0:
        raise ValueError("NPT requires a positive periodic cell")
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise ValueError("Invalid coordinates or cell")
    if (
        atoms.info.get("n_water") != 270
        or atoms.info.get("n_nacl_pairs") != pairs
        or not np.isclose(
            atoms.info.get("molality_mol_per_kg", np.nan), pairs / (270 * 0.01801528)
        )
    ):
        raise ValueError("Composition metadata disagrees with the structure")


def log_md(dyn, trajectory, log, start_time):
    """
    Save the frame, mass and volume for density analysis and report progress.

    Parameters
    ----------
    dyn
        ASE molecular dynamics integrator.
    trajectory
        Open ASE trajectory.
    log
        Thermodynamic log file.
    start_time
        Wall-clock time at the beginning of the run.
    """
    atoms = dyn.atoms
    energy = atoms.get_potential_energy()
    volume = atoms.get_volume()
    temperature = atoms.get_temperature()
    if (
        volume <= 0
        or not np.isfinite([energy, volume, temperature]).all()
        or not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell).all()
        or not np.isfinite(atoms.get_forces()).all()
        or not np.isfinite(atoms.get_stress()).all()
    ):
        raise FloatingPointError(f"Invalid MD state at step {dyn.nsteps}")
    mass = atoms.get_masses().sum()
    density = AU_TO_G_CM3 * mass / volume
    atoms.info["md_step"] = dyn.nsteps
    atoms.info["md_time_fs"] = dyn.get_time() / units.fs
    trajectory.write(atoms)
    log.write(
        f"{dyn.nsteps} {dyn.get_time() / (1000 * units.fs):.6f} "
        f"{time.time() - start_time:.3f} {temperature:.6f} "
        f"{energy:.10f} {volume:.10f} {mass:.8f} {density:.8f}\n"
    )
    log.flush()
    if dyn.nsteps % PROGRESS_INTERVAL == 0 or dyn.nsteps == NUM_MD_STEPS:
        print(
            f"{atoms.info['molality_mol_per_kg']:.3f} mol/kg, "
            f"step {dyn.nsteps:,}/{NUM_MD_STEPS:,} ({dyn.nsteps / NUM_MD_STEPS:.0%})",
            flush=True,
        )


def run_npt(atoms, calc, output_fname):
    """
    Run isotropic MTK dynamics, resuming only a matching log and trajectory.

    Parameters
    ----------
    atoms
        Starting solution with validated composition metadata.
    calc
        ASE calculator.
    output_fname
        Path to the concentration's trajectory.
    """
    log_path = output_fname.with_suffix(".log")
    pairs = atoms.info["n_nacl_pairs"]
    nsteps = 0
    resume = output_fname.exists()
    if resume != log_path.exists():
        raise ValueError(f"Missing trajectory or log for {output_fname}")
    if resume:
        with Trajectory(output_fname) as traj:
            atoms = traj[-1]
            nsteps = atoms.info["md_step"]
            steps = np.loadtxt(log_path, usecols=0, ndmin=1)
            if (
                nsteps <= 0
                or nsteps != (len(traj) - 1) * LOG_INTERVAL
                or not np.array_equal(steps, np.arange(len(traj)) * LOG_INTERVAL)
            ):
                raise ValueError(f"Inconsistent trajectory and log for {output_fname}")
        validate_input(atoms, pairs)
        if nsteps >= NUM_MD_STEPS:
            return
    else:
        MaxwellBoltzmannDistribution(
            atoms, temperature_K=TEMPERATURE_K, rng=np.random.default_rng(12345 + pairs)
        )
        Stationary(atoms)

    atoms.calc = calc
    atoms.info.update(charge=0, spin=1, external_field=np.zeros(3))
    dyn = IsotropicMTKNPT(
        atoms=atoms,
        timestep=TIMESTEP,
        temperature_K=TEMPERATURE_K,
        pressure_au=ATM,
        tdamp=50 * units.fs,
        pdamp=500 * units.fs,
    )
    dyn.nsteps = nsteps
    with (
        log_path.open("a" if resume else "x", encoding="utf8") as log,
        Trajectory(output_fname, mode="a") as trajectory,
    ):
        if not resume:
            log.write(
                "# step time_ps walltime_s temperature_K potential_energy_eV "
                "volume_A3 mass_amu density_g_cm3\n"
            )
        dyn.attach(log_md, LOG_INTERVAL, dyn, trajectory, log, time.time())
        dyn.run(steps=NUM_MD_STEPS - nsteps)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """
    Load models only when collecting calculations, never during analysis.

    Parameters
    ----------
    metafunc
        Pytest calculation to parametrise.
    """
    models = load_models(current_models)
    metafunc.parametrize("pairs", NACL_PAIRS, ids=lambda n: f"conc-{n}")
    metafunc.parametrize("mlip", models.items(), ids=list(models))


@pytest.mark.multi_day
def test_nacl_water_density(mlip: tuple[str, Any], pairs: int, request) -> None:
    """
    Run one NaCl concentration at 298 K and 1 atm.

    Parameters
    ----------
    mlip
        Model name and ML-PEG model.
    pairs
        Number of NaCl pairs.
    request
        Pytest request for an optional local structure directory.
    """
    local = request.config.getoption("--nacl-input-dir")
    data_path = Path(local) if local else get_data_dir() / "equilibrated_structures_xyz"
    system_name = f"conc-{pairs}"
    atoms = read(data_path / f"{system_name}.extxyz")
    validate_input(atoms, pairs)

    model_name, model = mlip
    calc = model.get_calculator(precision="low")
    calc = model.add_d3_calculator(calc)
    out_dir = OUT_PATH / model_name
    out_dir.mkdir(exist_ok=True, parents=True)
    run_npt(atoms, calc, out_dir / f"{system_name}.traj")
