"""Calculate aqueous NaCl densities at five molalities using NPT dynamics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from shutil import copyfile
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
CALC_VERSION = 2
LOGGED_OPTIONS = ("--nacl-input-dir",)

NACL_PAIRS = (4, 8, 12, 16, 20)
NUM_MD_STEPS = 1_000_000
TIMESTEP = 1 * units.fs
LOG_INTERVAL = 100
PROGRESS_INTERVAL = 10_000
ATM = 1.01325 * units.bar
TEMPERATURE_K = 298.0
AU_TO_G_CM3 = 1e24 / units.mol
LOG_HEADER = (
    "# step time_ps walltime_s temperature_K potential_energy_eV "
    "volume_A3 mass_amu density_g_cm3\n"
)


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


def read_md_log(lines, final_step):
    """
    Validate the full sampling grid, including a possible final partial interval.

    Parameters
    ----------
    lines
        Thermodynamic log lines including the header.
    final_step
        Last step recorded in the trajectory or run metadata.

    Returns
    -------
    numpy.ndarray
        Log rows in the order specified by LOG_HEADER.
    """
    count = 1 + (final_step + LOG_INTERVAL - 1) // LOG_INTERVAL
    if len(lines) != count + 1 or lines[0].split() != LOG_HEADER.split():
        raise ValueError("Inconsistent thermodynamic log length or header")
    data = np.loadtxt(lines, ndmin=2)
    if data.shape != (count, 8) or not np.isfinite(data).all():
        raise ValueError("Invalid thermodynamic log")
    steps = np.arange(count) * LOG_INTERVAL
    steps[-1] = final_step
    times = steps * TIMESTEP / (1000 * units.fs)
    if not np.array_equal(data[:, 0], steps) or not np.allclose(
        data[:, 1], times, rtol=0, atol=5e-7
    ):
        raise ValueError("Inconsistent MD steps or times")
    if np.any(data[:, 5:7] <= 0):
        raise ValueError("Invalid volume or mass")
    return data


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
    # ASE calls observers again when continuing from step zero.
    if dyn.nsteps == 0 and len(trajectory):
        return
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
    row = (
        f"{dyn.nsteps} {dyn.get_time() / (1000 * units.fs):.6f} "
        f"{time.time() - start_time:.3f} {temperature:.6f} "
        f"{energy:.10f} {volume:.10f} {mass:.8f} {density:.8f}\n"
    )
    # ASE saves positions and momenta. Also save the MTK variables and log row
    # so a restart can finish an interrupted log write from this frame.
    atoms.info["mtk"] = {
        "cell0": dyn._cell0,
        "volume0": dyn._volume0,
        "eps": dyn._eps,
        "p_eps": dyn._p_eps,
        "eta": dyn._thermostat._eta,
        "p_eta": dyn._thermostat._p_eta,
        "xi": dyn._barostat._xi,
        "p_xi": dyn._barostat._p_xi,
        "row": row,
    }
    trajectory.write(atoms)
    log.write(row)
    log.flush()
    if dyn.nsteps % PROGRESS_INTERVAL == 0 or dyn.nsteps == NUM_MD_STEPS:
        print(
            f"{atoms.info['molality_mol_per_kg']:.3f} mol/kg, "
            f"step {dyn.nsteps:,}/{NUM_MD_STEPS:,} ({dyn.nsteps / NUM_MD_STEPS:.0%})",
            flush=True,
        )


def run_npt(atoms, calc, output_fname, *, mock=False):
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
    mock
        Write only the initial frame and log row for the reference calculation.
    """
    log_path = output_fname.with_suffix(".log")
    pairs = atoms.info["n_nacl_pairs"]
    nsteps = 0
    state = None
    resume = not mock and output_fname.exists()
    if not mock and resume != log_path.exists():
        raise ValueError(f"Missing trajectory or log for {output_fname}")
    if resume:
        with Trajectory(output_fname) as traj:
            if not len(traj):
                raise ValueError(f"Empty trajectory: {output_fname}")
            atoms = traj[-1]
            validate_input(atoms, pairs)
            nsteps = atoms.info["md_step"]
            if nsteps != (len(traj) - 1) * LOG_INTERVAL:
                raise ValueError(f"Inconsistent trajectory for {output_fname}")
        state = atoms.info.pop("mtk", None)
        lines = log_path.read_text(encoding="utf8").splitlines(keepends=True)
        suffix = ""
        if state is not None:
            if len(lines) == nsteps // LOG_INTERVAL + 1:
                lines.append("")
            if not lines or not state["row"].startswith(lines[-1]):
                raise ValueError(f"Inconsistent trajectory and log for {output_fname}")
            suffix = state["row"][len(lines[-1]) :]
            lines[-1] = state["row"]
        read_md_log(lines, nsteps)
        if suffix:
            with log_path.open("a", encoding="utf8") as log:
                log.write(suffix)
        if nsteps >= NUM_MD_STEPS:
            return
        if nsteps and state is None:
            raise ValueError(f"Cannot resume without MTK state in {output_fname}")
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
    if state is not None:
        dyn._cell0 = np.asarray(state["cell0"])
        dyn._volume0 = state["volume0"]
        dyn._eps = state["eps"]
        dyn._p_eps = state["p_eps"]
        dyn._thermostat._eta[:] = state["eta"]
        dyn._thermostat._p_eta[:] = state["p_eta"]
        dyn._barostat._xi[:] = state["xi"]
        dyn._barostat._p_xi[:] = state["p_xi"]
    with (
        log_path.open("w" if mock else "a" if resume else "x", encoding="utf8") as log,
        Trajectory(output_fname, mode="w" if mock else "a") as trajectory,
    ):
        if not resume:
            log.write(LOG_HEADER)
            log.flush()
        dyn.attach(log_md, LOG_INTERVAL, dyn, trajectory, log, time.time())
        dyn.run(steps=0 if mock else NUM_MD_STEPS - nsteps)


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
    structure = data_path / f"{system_name}.extxyz"
    atoms = read(structure)
    validate_input(atoms, pairs)

    model_name, model = mlip
    out_dir = OUT_PATH / model_name
    out_dir.mkdir(exist_ok=True, parents=True)
    if model_name == "mock" and pairs == NACL_PAIRS[0]:
        reference = data_path.parent / "reference/experimental_densities.csv"
        copyfile(reference, out_dir / reference.name)
    calc = model.get_calculator(precision="low")
    calc = model.add_d3_calculator(calc)
    run_npt(atoms, calc, out_dir / f"{system_name}.traj", mock=model_name == "mock")
