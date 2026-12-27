"""Run calculations for copper water interface benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from warnings import warn

from ase.constraints import FixAtoms
from ase.io import read
from janus_core.calculations.md import NVT
import numpy as np
import pytest

from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.calcs.utils.water_md import (
    REFERENCE_FILES,
    stage_reference_data,
    water_md_restart,
)
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

# Local directory to store output data
OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 2

# MD settings
TEMPERATURE = 330  # Kelvin
# janus-core takes the Langevin friction in fs^-1, so this is 5 ps^-1. It restores
# the damping of the original ASE implementation, whose friction of 0.05 was in
# ASE time units (about 4.9 ps^-1); a stronger thermostat damps the velocity
# correlations that the VDOS and VACF metrics compare against the AIMD reference.
FRICTION = 0.005  # fs^-1
TIMESTEP = 1  # fs, MD integration step
# Frames are written every TRAJ_EVERY steps, so the stored spacing is
# TIMESTEP * TRAJ_EVERY fs -- this must match the reference's spacing.
# 2 fs resolves the O-D stretch (~10 fs period) without aliasing the VDOS.
TRAJ_EVERY = 2
EQUIL_STEPS = 50000  # equilibration steps (not recorded)
RUN_STEPS = 300000  # 300 ps production (recorded)

# Dipole and density references, in addition to the shared set.
DIPOLE_REFERENCE_FILES = (
    "ref_dipole_data.npy",
    "dipole_profile_reference.pkl",
    "density_profile_reference.pkl",
)


@pytest.mark.very_slow
@pytest.mark.parametrize("mlip", MODELS.items())
def test_copper_water_interface(mlip: tuple[str, Any]) -> None:
    """
    Run Copper-Water Interface test.

    Runs Langevin MD (via janus-core) on the Cu/water interface with deuterated
    hydrogens and the bottom slab layers fixed. The trajectory (positions and
    momenta) is written to ``md-traj.extxyz`` for analysis.

    Parameters
    ----------
    mlip
        Name of model use and model to get calculator.
    """
    # Setup calculator with d3 correction
    model_name, model = mlip
    if getattr(model, "requires_full_pbc", False):
        pytest.skip(
            f"{model_name} requires full periodicity, but the slab uses xy only"
        )
    write_dir = OUT_PATH / model_name
    write_dir.mkdir(parents=True, exist_ok=True)
    failed_marker = write_dir / "md-failed"
    failed_marker.touch()

    calc = model.get_calculator(precision="low")
    calc = model.add_d3_calculator(calc)

    # Get copper water benchmark data
    data_dir = (
        download_s3_data(
            filename="copper_water_interface.zip",
            key="inputs/surfaces/copper_water_interface/copper_water_interface.zip",
        )
        / "copper_water_interface"
    )

    # Load initial structure
    # Staged here so the analysis never downloads anything.
    stage_reference_data(
        data_dir, OUT_PATH / "references", REFERENCE_FILES + DIPOLE_REFERENCE_FILES
    )

    start_config = read(data_dir / "init.xyz")

    # Set deuterium mass for H atoms
    masses = start_config.get_masses()
    masses[np.array(start_config.get_chemical_symbols()) == "H"] = 2.0
    start_config.set_masses(masses)

    # Fix bottom layers of slab
    if "fix_indices" not in start_config.info:
        raise ValueError("Structure missing 'fix_indices' in info dict")
    start_config.set_constraint(FixAtoms(start_config.info["fix_indices"]))

    start_config.pbc = [True, True, False]
    start_config.info["charge"] = 0
    start_config.info["spin"] = 1
    start_config.calc = calc

    md = NVT(
        **water_md_restart(
            start_config,
            write_dir,
            EQUIL_STEPS,
            EQUIL_STEPS + RUN_STEPS,
            calc_version=CALC_VERSION,
        ),
        temp=TEMPERATURE,
        steps=EQUIL_STEPS + RUN_STEPS,
        equil_steps=EQUIL_STEPS,
        timestep=TIMESTEP,
        friction=FRICTION,
        stats_every=100,
        rotate_restart=True,
        traj_every=TRAJ_EVERY,
        file_prefix=write_dir / "md",
        write_kwargs={"columns": ["symbols", "positions", "momenta", "masses"]},
    )

    try:
        md.run()
    except Exception as exc:
        warn(f"Error running MD: {exc}", stacklevel=2)
    else:
        failed_marker.unlink()
