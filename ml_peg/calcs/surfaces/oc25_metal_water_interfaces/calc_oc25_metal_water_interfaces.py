"""Run calculations for OC25 metal water interfaces benchmark."""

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
from ml_peg.calcs.utils.water_md import stage_reference_data, water_md_restart
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

# Local directory to store output data
OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1

SYSTEMS = ("Ag111", "Au111", "Pd111", "Pt111", "Rh111")

# Results are written per system, as OUT_PATH/[system]/[model]
RESULT_PATHS = [OUT_PATH / system for system in SYSTEMS]

# Reference files the analysis reads, staged per system.
REFERENCE_FILES = (
    "init.xyz",
    "init.pdb",
    "rdf_reference.pkl",
    "density_profile_reference.pkl",
)

# MD settings, following the reference AIMD protocol
TEMPERATURE = 298  # Kelvin
FRICTION = 0.005  # fs^-1 in janus-core, i.e. the reference 5 ps^-1
TIMESTEP = 1  # fs, MD integration step
TRAJ_EVERY = 10  # steps between stored frames (10 fs)
EQUIL_STEPS = 10000  # 10 ps equilibration (not recorded)
RUN_STEPS = 40000  # 40 ps production (recorded)


@pytest.mark.very_slow
@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("mlip", MODELS.items())
def test_oc25_metal_water_interfaces(mlip: tuple[str, Any], system: str) -> None:
    """
    Run OC25 metal water interfaces test.

    Runs Langevin MD (via janus-core) on a metal(111)/water interface with the
    bottom two slab layers fixed. The production trajectory is written to
    ``md-traj.extxyz`` for analysis.

    Parameters
    ----------
    mlip
        Name of model use and model to get calculator.
    system
        Name of the metal surface.
    """
    # Setup calculator with d3 correction
    model_name, model = mlip
    write_dir = OUT_PATH / system / model_name
    write_dir.mkdir(parents=True, exist_ok=True)
    failed_marker = write_dir / "md-failed"
    failed_marker.touch()

    calc = model.get_calculator(precision="low")
    calc = model.add_d3_calculator(calc)

    data_dir = (
        download_s3_data(
            filename="oc25_metal_water_interfaces.zip",
            key=(
                "inputs/surfaces/oc25_metal_water_interfaces/"
                "oc25_metal_water_interfaces.zip"
            ),
        )
        / "oc25_metal_water_interfaces"
        / system
    )
    # Staged here so the analysis never downloads anything.
    stage_reference_data(data_dir, OUT_PATH / "references" / system, REFERENCE_FILES)

    start_config = read(data_dir / "init.xyz")

    # Use the hydrogen mass of the reference AIMD
    masses = start_config.get_masses()
    hydrogens = np.array(start_config.get_chemical_symbols()) == "H"
    masses[hydrogens] = start_config.info["ref_h_mass"]
    start_config.set_masses(masses)

    # Fix bottom layers of slab; a plain list, as fairchem rejects arrays in info
    fix_indices = [int(i) for i in start_config.info["fix_indices"]]
    start_config.info["fix_indices"] = fix_indices
    start_config.set_constraint(FixAtoms(fix_indices))

    start_config.pbc = [True, True, False]
    start_config.info["charge"] = 0
    start_config.info["spin"] = 1
    start_config.calc = calc

    md = NVT(
        **water_md_restart(
            start_config, write_dir, EQUIL_STEPS, EQUIL_STEPS + RUN_STEPS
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
        # Restart files share these columns and must hold momenta
        write_kwargs={"columns": ["symbols", "positions", "momenta"]},
    )

    try:
        md.run()
        # Langevin keeps stepping through an explosion, so check the final frame:
        # NaN persists, and atoms that crossed the vacuum keep moving away.
        positions = md.struct.positions
        if not np.isfinite(positions).all() or (
            np.ptp(positions[:, 2]) > md.struct.cell[2, 2]
        ):
            raise RuntimeError("non-finite positions or atoms left the cell along z")
    except Exception as exc:
        warn(f"Error running MD for {model_name} on {system}: {exc}", stacklevel=2)
    else:
        failed_marker.unlink()
