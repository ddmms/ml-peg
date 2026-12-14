"""
Melt-quench of albite, anorthite, and sanidine for the ML-PEG benchmark.

Protocol:
- Velocities initialized at T_HOLD (2500K) - no heating ramp.
- NVT hold at 2500K for 5 ps (volume fixed, stabilizes random packed structure).
- NPT hold at 2500K for 20 ps to ensure full melting.
- NPT staircase cooling 2500 -> 300K at 5 K/ps (50K steps, 10 ps/rung).
- NPT hold at 300K for 20 ps (production run for density averaging).
- Barostat: NPTBerendsen (ASE native isotropic - cubic cell only).
- Thermostat: NPTBerendsen (taut=taup=25 fs).
- Bulk modulus estimate: 20 GPa (melt/glass compromise for aluminosilicates).

System size: ~350 atoms per composition.
Density is averaged over the 20 ps production run at 300K.
"""

from __future__ import annotations

import os
from pathlib import Path
import warnings

from ase import units
from ase.io import read, write
from ase.md.nptberendsen import NPTBerendsen
from ase.md.nvtberendsen import NVTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
import numpy as np
import pytest

from ml_peg.calcs.molecular_dynamics.aluminosilicates_densities.validation import (
    ELEMENT_COUNTS,
    production_frames,
    valid_structure,
)
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

INPUT_KEY = (
    "inputs/molecular_dynamics/aluminosilicates_densities/"
    "aluminosilicates_densities.zip"
)
OUT_PATH = Path(os.environ.get("MLPEG_OUT_PATH", Path(__file__).parent / "outputs"))

COMPOSITIONS = list(ELEMENT_COUNTS)
N_REPLICAS = 3

# ---------------------------------------------------------------------------
# MD protocol parameters
# ---------------------------------------------------------------------------
T_START = 300.0
T_HOLD = 2500.0
T_STEP = 50.0
RAMP_RATE = 5.0  # K/ps
TIMESTEP_PS = 0.001  # 1 fs

TAUT = 25 * units.fs  # thermostat time constant
TAUP = 25 * units.fs  # barostat time constant
PRESSURE_AU = 0.0

B_ESTIMATE = 20 * units.GPa
COMPRESSIBILITY_AU = 1 / B_ESTIMATE

NVT_HOT_PS = 5.0
HOLD_HOT_PS = 20.0
HOLD_COLD_PS = 20.0
NVT_HOT_STEPS = int(NVT_HOT_PS / TIMESTEP_PS)
HOLD_HOT_STEPS = int(HOLD_HOT_PS / TIMESTEP_PS)
HOLD_COLD_STEPS = int(HOLD_COLD_PS / TIMESTEP_PS)
STEPS_PER_RUNG = int((T_STEP / RAMP_RATE) / TIMESTEP_PS)


def save_checkpoint(atoms, path: Path, stages_done: int) -> None:
    """
    Save the state of the run after a finished stage.

    Only the last checkpoint is kept. A non-finite state is never saved, so an
    exploded run stops here instead of continuing for hours.

    Parameters
    ----------
    atoms : Atoms
        Structure (positions, cell and momenta) at the end of the stage.
    path : Path
        Checkpoint file.
    stages_done : int
        Number of stages completed so far.

    Returns
    -------
    None
        This function does not return a value.
    """
    positions_ok = np.isfinite(atoms.get_positions()).all()
    if not (positions_ok and np.isfinite(atoms.get_volume())):
        raise RuntimeError(f"Non-finite positions or volume after stage {stages_done}")
    atoms.info["stages_done"] = stages_done
    tmp = path.with_name(path.stem + "_tmp.extxyz")
    write(tmp, atoms)
    tmp.replace(path)  # a kill during writing cannot corrupt the checkpoint


def run_melt_quench(atoms, model, log_prefix: Path, seed: int = 0):
    """
    Run the full melt-quench protocol on a single structure.

    A checkpoint is saved after every stage. A compatible low-precision
    checkpoint resumes the run from the last finished stage.

    Parameters
    ----------
    atoms : Atoms
        The input ASE Atoms structure.
    model : object
        The model wrapper object.
    log_prefix : Path
        Path prefix for log and output files.
    seed : int
        Seed of the random generator used for the initial velocities.

    Returns
    -------
    Atoms
        The final structure, with the requested precision stored in `atoms.info`. The
        production-run trajectory (``_03_hold_cold.extxyz``) is the output from
        which the density is computed in the analysis.
    """
    # stages_done counts the finished stages:
    # 1 = NVT, 2 = NPT hold at 2500 K, 3-46 = the 44 cooling steps
    ckpt = Path(str(log_prefix) + "_checkpoint.extxyz")
    stages_done = 0
    if ckpt.exists():
        try:
            ckpt_atoms = read(ckpt)  # positions, cell and momenta of the last stage
            if ckpt_atoms.info.get("precision") != "low":
                raise ValueError("Checkpoint precision is unknown or incompatible")
            if not valid_structure(ckpt_atoms, atoms.symbols.formula.count()):
                raise ValueError("Invalid or outdated checkpoint structure")
            stages_done = int(ckpt_atoms.info["stages_done"])
        except Exception as exc:  # noqa: BLE001
            # Replace the old file only after the first new stage succeeds.
            warnings.warn(
                f"Restarting {log_prefix.name} from scratch: {exc}",
                stacklevel=2,
            )
            stages_done = 0
        else:
            atoms = ckpt_atoms
            print(
                f"Resuming {log_prefix.name} after {stages_done} finished stages",
                flush=True,
            )
    # Neutral, closed-shell system: total charge 0, spin multiplicity 1.
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1
    atoms.info["precision"] = "low"
    atoms.calc = model.get_calculator(precision="low")

    dt = TIMESTEP_PS * 1000 * units.fs

    # --- Stage 1: NVT at 2500 K, 5 ps ---
    if stages_done == 0:
        MaxwellBoltzmannDistribution(
            atoms, temperature_K=T_HOLD, rng=np.random.default_rng(seed)
        )
        traj_nvt_path = str(log_prefix) + "_00_hold_hot.extxyz"
        nvt = NVTBerendsen(
            atoms,
            dt,
            temperature_K=T_HOLD,
            taut=TAUT,
            logfile=str(log_prefix) + "_00_nvt_hot.log",
            loginterval=1000,
        )
        write(traj_nvt_path, atoms)

        nvt.attach(lambda: write(traj_nvt_path, atoms, append=True), interval=1000)

        nvt.run(NVT_HOT_STEPS)
        save_checkpoint(atoms, ckpt, 1)

    # --- Stage 2: NPT hold at 2500 K, 20 ps ---
    if stages_done <= 1:
        traj_hot_path = str(log_prefix) + "_01_hold_hot.extxyz"
        Path(traj_hot_path).unlink(missing_ok=True)  # frames of an interrupted try
        dyn = NPTBerendsen(
            atoms,
            dt,
            temperature_K=T_HOLD,
            pressure_au=PRESSURE_AU,
            taut=TAUT,
            taup=TAUP,
            compressibility_au=COMPRESSIBILITY_AU,
            logfile=str(log_prefix) + "_01_hold_hot.log",
            loginterval=1000,
        )
        dyn.attach(lambda: write(traj_hot_path, atoms, append=True), interval=1000)
        dyn.run(HOLD_HOT_STEPS)
        save_checkpoint(atoms, ckpt, 2)

    # --- Stages 3-46: NPT staircase cooling 2500 -> 300 K at 5 K/ps ---
    temps = range(int(T_HOLD) - int(T_STEP), int(T_START) - 1, -int(T_STEP))
    for rung, temp in enumerate(temps):
        if stages_done > 2 + rung:  # this step was already finished
            continue
        dyn = NPTBerendsen(
            atoms,
            dt,
            temperature_K=temp,
            pressure_au=PRESSURE_AU,
            taut=TAUT,
            taup=TAUP,
            compressibility_au=COMPRESSIBILITY_AU,
            logfile=str(log_prefix) + f"_02_cool_{int(temp)}K.log",
            loginterval=1000,
        )
        dyn.run(STEPS_PER_RUNG)
        save_checkpoint(atoms, ckpt, 3 + rung)

    # --- NPT at 300 K for 20 ps (production run) ---
    traj_cold_path = str(log_prefix) + "_03_hold_cold.extxyz"
    Path(traj_cold_path).unlink(missing_ok=True)

    def write_and_record() -> None:
        """
        Write current frame to the production trajectory.

        Returns
        -------
        None
            Appends the frame to the trajectory in-place.
        """
        write(traj_cold_path, atoms, append=True)
        rho = sum(atoms.get_masses()) * 1.66054e-24 / (atoms.get_volume() * 1e-24)
        print(
            f"  density: {rho:.4f} g/cm3 | vol: {atoms.get_volume():.2f} A3", flush=True
        )

    dyn = NPTBerendsen(
        atoms,
        dt,
        temperature_K=T_START,
        pressure_au=PRESSURE_AU,
        taut=TAUT,
        taup=TAUP,
        compressibility_au=COMPRESSIBILITY_AU,
        logfile=str(log_prefix) + "_03_hold_cold.log",
        loginterval=1000,
    )
    dyn.attach(write_and_record, interval=1000)
    dyn.run(HOLD_COLD_STEPS)

    # --- Final checks ---
    if not np.isfinite(atoms.get_volume()):
        raise RuntimeError("Non-finite volume at the end of the production run")
    atoms.info.pop("stages_done", None)
    return atoms


@pytest.mark.multi_day
@pytest.mark.parametrize("mlip", MODELS.items(), ids=list(MODELS.keys()))
@pytest.mark.parametrize("composition", COMPOSITIONS)
@pytest.mark.parametrize("replica", range(N_REPLICAS))
def test_aluminosilicates_densities(mlip, composition, replica) -> None:
    """
    Run melt-quench for one model/composition/replica combination.

    Skipped if a valid output file already exists. A failed run is written as a
    structure marked as failed, and is retried at the next launch.

    Parameters
    ----------
    mlip : tuple
        A tuple of (model_name, model) specifying the MLIP model.
    composition : str
        The aluminosilicate name.
    replica : int
        The replica/seed index for the simulation.

    Returns
    -------
    None
        This test function does not return a value.
    """
    model_name, model = mlip
    write_dir = OUT_PATH / model_name / composition
    write_dir.mkdir(parents=True, exist_ok=True)

    struct_path = write_dir / f"replica{replica}_quenched.xyz"
    data_dir = (
        download_s3_data(key=INPUT_KEY, filename="aluminosilicates_densities.zip")
        / "aluminosilicates_densities"
    )
    start_path = data_dir / f"{composition}_start_seed{replica}.xyz"
    if production_frames(struct_path, composition) is not None:
        return  # already completed, skip

    try:
        start = read(start_path)
        if not valid_structure(start, ELEMENT_COUNTS[composition]):
            raise ValueError(
                f"Invalid starting structure for {composition}: {start_path}"
            )
        atoms = run_melt_quench(
            start,
            model,
            write_dir / f"replica{replica}",
            seed=replica,
        )
    except Exception as exc:  # noqa: BLE001
        warnings.warn(
            f"Melt-quench failed for {model_name}, {composition}, "
            f"replica {replica}: {exc}",
            stacklevel=2,
        )
        atoms = read(start_path)  # clean structure as failure marker
        atoms.info["failed"] = True
        atoms.info["failure"] = str(exc).replace("\n", " ")[:200]
        write(struct_path, atoms)
        return  # the checkpoint is kept, so the next launch resumes

    write(struct_path, atoms)
    checkpoint = write_dir / f"replica{replica}_checkpoint.extxyz"
    checkpoint.unlink(missing_ok=True)
