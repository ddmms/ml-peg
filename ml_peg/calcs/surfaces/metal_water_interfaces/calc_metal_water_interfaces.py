"""Run calculations for metal water interfaces benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
CALC_VERSION = 2

SYSTEMS = ("Ag111", "Au111", "Pd111", "Pt111", "Rh111")


def RESULT_PATHS(params: dict[str, Any]) -> list[Path]:  # noqa: N802
    """
    Get where one case writes its results, as OUT_PATH/[system]/[model].

    Parameters
    ----------
    params
        Parameters of the case other than the model.

    Returns
    -------
    list[Path]
        Results directory of the case's system, so resuming reruns only that system.
    """
    return [OUT_PATH / params["system"]]


# Reference files the analysis reads, staged per system by the mock calculation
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
# As for the copper water interface: shorter runs may not converge the density profiles
EQUIL_STEPS = 50000  # 50 ps equilibration (not recorded)
RUN_STEPS = 300000  # 300 ps production (recorded)


@pytest.mark.very_slow
@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("mlip", MODELS.items())
def test_metal_water_interfaces(mlip: tuple[str, Any], system: str) -> None:
    """
    Run metal water interfaces test.

    Runs Langevin MD (via janus-core) on a metal(111)/water interface with the
    bottom two slab layers fixed. The production trajectory is written to
    ``md-traj.extxyz`` for analysis. The mock model only stages the references.

    Parameters
    ----------
    mlip
        Name of model use and model to get calculator.
    system
        Name of the metal surface.
    """
    model_name, model = mlip
    write_dir = OUT_PATH / system / model_name
    write_dir.mkdir(parents=True, exist_ok=True)
    # Exists only while MD runs, so a failure before MD (including setup) is never
    # mistaken for failed MD, even after an earlier attempt failed
    failed_marker = write_dir / "md-failed"
    failed_marker.unlink(missing_ok=True)

    data_dir = (
        download_s3_data(
            filename="metal_water_interfaces.zip",
            key="inputs/surfaces/metal_water_interfaces/metal_water_interfaces.zip",
        )
        / "metal_water_interfaces"
        / system
    )
    if model_name == "mock":
        # Staged here so the analysis never downloads anything; no MD is needed
        stage_reference_data(data_dir, write_dir, REFERENCE_FILES)
        return

    calc = model.add_d3_calculator(model.get_calculator(precision="low"))

    # Standard H mass (1.008 u), as the reference POMASS was not deposited
    start_config = read(data_dir / "init.xyz")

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

    # A failure raises, so the run log records it; the marker stays for the analysis
    failed_marker.touch()
    md.run()
    # Langevin keeps stepping through an explosion, so check the final frame:
    # NaN persists, and atoms that crossed the vacuum keep moving away.
    positions = md.struct.positions
    if not np.isfinite(positions).all() or (
        np.ptp(positions[:, 2]) > md.struct.cell[2, 2]
    ):
        raise RuntimeError(
            f"MD of {model_name} on {system}: non-finite positions or atoms left "
            "the cell along z"
        )
    failed_marker.unlink()
