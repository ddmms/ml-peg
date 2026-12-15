"""Calculate NaCl solution densities with isotropic MTK NPT dynamics."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any
from warnings import warn

from ase import Atoms, units
from ase.io import Trajectory, read, write
from ase.md.nose_hoover_chain import IsotropicMTKNPT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
import numpy as np
import pytest

if TYPE_CHECKING:
    from typing import TextIO

    from ase.calculators.calculator import Calculator

OUT_PATH = Path(__file__).parent / "outputs"
TEMPERATURE_K = 298.0
TIMESTEP = 1.0 * units.fs
ATM = 1.01325 * units.bar
AU_TO_G_CM3 = 1e24 / units.mol


def validate_input(atoms: Atoms) -> dict[str, Any]:
    """
    Validate a neutral periodic NaCl solution and its composition metadata.

    Parameters
    ----------
    atoms
        Starting configuration exported from the equilibrated source trajectory.

    Returns
    -------
    dict[str, Any]
        Water count, NaCl pair count and molality for the calculation record.
    """
    counts = Counter(atoms.get_chemical_symbols())
    if set(counts) - {"H", "O", "Na", "Cl"}:
        raise ValueError("Input contains elements outside H, O, Na and Cl")
    waters, pairs = counts["O"], counts["Na"]
    if waters <= 0 or counts["H"] != 2 * waters or counts["Cl"] != pairs:
        raise ValueError("Input must contain water and equal Na/Cl counts")
    if not atoms.pbc.all() or atoms.get_volume() <= 0:
        raise ValueError(
            "NPT requires a positive cell and periodicity in all directions"
        )
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise ValueError("Input coordinates or cell are not finite")
    molality = pairs / (waters * 0.01801528)
    if (
        atoms.info.get("n_water") != waters
        or atoms.info.get("n_nacl_pairs") != pairs
        or not np.isclose(atoms.info.get("molality_mol_per_kg", np.nan), molality)
    ):
        raise ValueError(
            "Composition metadata is missing or disagrees with atom counts"
        )
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1
    atoms.info["external_field"] = np.zeros(3)
    return {"n_water": waters, "n_nacl_pairs": pairs, "molality_mol_per_kg": molality}


def log_md(
    dyn: IsotropicMTKNPT,
    trajectory: Trajectory,
    log_file: TextIO,
    start_time: float,
) -> None:
    """
    Save the MD state and reject non-finite model outputs.

    Parameters
    ----------
    dyn
        Molecular dynamics integrator.
    trajectory
        ASE trajectory receiving the configuration and calculator outputs.
    log_file
        Open file receiving thermodynamic quantities.
    start_time
        Wall-clock time at the start of the calculation.
    """
    atoms = dyn.atoms
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    stress = atoms.get_stress()
    volume = atoms.get_volume()
    temperature = atoms.get_temperature()
    if (
        not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell).all()
        or not np.isfinite(forces).all()
        or not np.isfinite(stress).all()
        or not np.isfinite([energy, volume, temperature]).all()
        or volume <= 0
    ):
        raise FloatingPointError(f"Invalid MD state at step {dyn.nsteps}")
    mass = atoms.get_masses().sum()
    density = AU_TO_G_CM3 * mass / volume
    atoms.info["md_step"] = dyn.nsteps
    atoms.info["md_time_fs"] = dyn.get_time() / units.fs
    trajectory.write(atoms)
    log_file.write(
        f"{dyn.nsteps} {dyn.get_time() / (1000 * units.fs):.6f} "
        f"{time.time() - start_time:.3f} {temperature:.6f} "
        f"{energy:.10f} {volume:.10f} {mass:.8f} {density:.8f}\n"
    )
    log_file.flush()


def run_npt(
    atoms: Atoms,
    calc: Calculator,
    out_dir: Path,
    steps: int,
    log_interval: int,
    seed: int,
    max_walltime_s: float | None = None,
) -> int:
    """
    Run a fresh NPT calculation using the water/liquid density protocol.

    Parameters
    ----------
    atoms
        Starting configuration; modified in place during MD.
    calc
        ASE calculator prepared through ML-PEG's model registry.
    out_dir
        New output directory; existing calculations are never overwritten.
    steps
        Number of MD integration steps.
    log_interval
        Interval between saved configurations and thermodynamic records.
    seed
        Random seed for initial velocities at 298 K.
    max_walltime_s
        Optional MD wall-clock limit; save the endpoint and finish at this limit.

    Returns
    -------
    int
        Number of completed MD steps.
    """
    if steps <= 0 or log_interval <= 0:
        raise ValueError("Steps and log interval must both be positive")
    if max_walltime_s is not None and (
        not np.isfinite(max_walltime_s) or max_walltime_s <= 0
    ):
        raise ValueError("The MD wall-clock limit must be finite and positive")
    if not atoms.pbc.all() or atoms.get_volume() <= 0:
        raise ValueError("NPT requires a positive periodic cell")
    out_dir.mkdir(parents=True, exist_ok=False)
    atoms.calc = calc
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=TEMPERATURE_K, rng=np.random.default_rng(seed)
    )
    Stationary(atoms)
    dyn = IsotropicMTKNPT(
        atoms=atoms,
        timestep=TIMESTEP,
        temperature_K=TEMPERATURE_K,
        pressure_au=ATM,
        tdamp=50 * units.fs,
        pdamp=500 * units.fs,
    )
    with (
        Trajectory(
            str(out_dir / "trajectory.traj"), mode="w", atoms=atoms
        ) as trajectory,
        (out_dir / "md.log").open("w", encoding="utf8") as log_file,
    ):
        log_file.write(
            "# step time_ps walltime_s temperature_K potential_energy_eV "
            "volume_A3 mass_amu density_g_cm3\n"
        )
        start_time = time.time()
        dyn.attach(
            log_md,
            interval=log_interval,
            dyn=dyn,
            trajectory=trajectory,
            log_file=log_file,
            start_time=start_time,
        )
        walltime_start = time.monotonic()
        for _ in dyn.irun(steps):
            if (
                max_walltime_s is not None
                and time.monotonic() - walltime_start >= max_walltime_s
            ):
                break
        if dyn.nsteps % log_interval:
            log_md(dyn, trajectory, log_file, start_time)
    write(out_dir / "final.extxyz", atoms.copy(), format="extxyz")
    return dyn.nsteps


@pytest.fixture(scope="module")
def mlip(model_name: str, request: pytest.FixtureRequest) -> tuple[str, Calculator]:
    """
    Load one calculator per model and reuse it across concentrations.

    Parameters
    ----------
    model_name
        Selected model identifier from the ML-PEG registry.
    request
        Pytest fixture request containing device and precision options.

    Returns
    -------
    tuple[str, Calculator]
        Model identifier and configured ASE calculator.
    """
    from ml_peg.models.get_models import load_models

    device = request.config.getoption("--nacl-device")
    precision = request.config.getoption("--nacl-precision")
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            pytest.fail(
                "CUDA is unavailable: run this calculation in your GPU allocation"
            )
    model = load_models([model_name])[model_name]
    model.device = device
    calc = model.get_calculator(precision=precision)
    calc = model.add_d3_calculator(calc)
    print(f"Model: {model_name}; device: {device}; precision: {precision}", flush=True)
    return model_name, calc


@pytest.mark.framework("mace-polar-1")
@pytest.mark.multi_day
def test_nacl_water_density(
    mlip: tuple[str, Calculator],
    input_path: Path,
    output_tag: str,
    request: pytest.FixtureRequest,
) -> None:
    """
    Run and record one independent NaCl concentration calculation.

    Parameters
    ----------
    mlip
        Model identifier and ASE calculator.
    input_path
        Path to a pre-equilibrated extxyz configuration.
    output_tag
        Unique directory name shared by calculations in this invocation.
    request
        Pytest fixture request containing the MD settings.
    """
    model_name, calc = mlip
    out_dir = OUT_PATH / model_name / output_tag / input_path.stem
    if out_dir.exists():
        pytest.fail(f"Output already exists; choose a new --nacl-output-tag: {out_dir}")
    settings = {
        "model": model_name,
        "input": str(input_path),
        "device": request.config.getoption("--nacl-device"),
        "precision": request.config.getoption("--nacl-precision"),
        "requested_steps": request.config.getoption("--nacl-steps"),
        "log_interval": request.config.getoption("--nacl-log-interval"),
        "temperature_K": TEMPERATURE_K,
        "pressure_bar": 1.01325,
        "timestep_fs": 1.0,
        "walltime_limit_hours": request.config.getoption("--nacl-walltime-hours"),
    }
    try:
        atoms = read(input_path, format="extxyz")
        settings.update(validate_input(atoms))
        settings["seed"] = (
            request.config.getoption("--nacl-seed") + settings["n_nacl_pairs"]
        )
        print(
            f"Starting {input_path.stem}: {len(atoms)} atoms, "
            f"{settings['molality_mol_per_kg']:.6f} mol/kg, "
            f"{settings['requested_steps']} MD steps",
            flush=True,
        )
        completed = run_npt(
            atoms,
            calc,
            out_dir,
            steps=settings["requested_steps"],
            log_interval=settings["log_interval"],
            seed=settings["seed"],
            max_walltime_s=(
                settings["walltime_limit_hours"] * 3600
                if settings["walltime_limit_hours"] is not None
                else None
            ),
        )
        if (
            completed != settings["requested_steps"]
            and settings["walltime_limit_hours"] is None
        ):
            raise RuntimeError(
                f"Completed {completed} steps instead of the requested total"
            )
    except Exception as exc:
        out_dir.mkdir(parents=True, exist_ok=True)
        settings.update(status="failed", error=str(exc))
        (out_dir / "status.json").write_text(json.dumps(settings, indent=2) + "\n")
        warn(f"{model_name}/{input_path.stem} failed: {exc}", stacklevel=2)
        pytest.fail(f"{model_name}/{input_path.stem}: {exc}")
    settings.update(
        status="passed",
        completed_steps=completed,
        completed_time_ps=completed / 1000,
        termination_reason=(
            "walltime_limit" if completed < settings["requested_steps"] else "steps"
        ),
    )
    (out_dir / "status.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(
        f"Completed {input_path.stem}: {completed} steps; outputs: {out_dir}",
        flush=True,
    )
