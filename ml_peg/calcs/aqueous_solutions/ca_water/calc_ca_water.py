"""Run NVT MD of a Ca2+ ion in water for the Ca2+ in water benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from warnings import warn

from ase.io import read
from janus_core.calculations.md import NVT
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

# Version of the reference data, stored in each reference JSON file and in the name
# of the archive, so that cached or staged copies of older references are not used.
# Separate from CALC_VERSION, as new references do not change the MD: existing
# trajectories stay valid.
REFERENCE_VERSION = 2

# Files the analysis reads, staged into the calculation outputs: the starting
# structure and the RDFs and coordination number of each reference trajectory
REFERENCE_FILES = (
    "init.xyz",
    "reference_pbe_d3.json",
    "reference_r2scan.json",
    "reference_ccsdt.json",
)

# Set MD parameters
TEMPERATURE = 298  # K
TIMESTEP = 0.5  # fs
FRICTION = 0.05  # fs^-1, Langevin friction coefficient
# Frames are 250 fs apart, as in the references
TRAJ_EVERY = 500  # steps
EQUIL_STEPS = 200_000  # 100 ps, not recorded
RUN_STEPS = 1_000_000  # 500 ps, recorded
SEED = 2026


@pytest.mark.multi_day
@pytest.mark.parametrize("mlip", MODELS.items())
def test_ca_water(mlip: tuple[str, Any]) -> None:
    """
    Run NVT MD of one Ca2+ ion and 125 water molecules.

    Runs Langevin MD (via janus-core), writing the production trajectory to
    ``md-traj.extxyz`` for analysis. An interrupted run restarts from its latest
    checkpoint when run again.

    Parameters
    ----------
    mlip
        Name of model use and model to get calculator.
    """
    model_name, model = mlip
    write_dir = OUT_PATH / model_name
    write_dir.mkdir(parents=True, exist_ok=True)
    failed_marker = write_dir / "md-failed"
    failed_marker.touch()

    # D3 is added to models not trained on dispersion, as for bulk water.
    calc = model.get_calculator(precision="low")
    calc = model.add_d3_calculator(calc)

    # This archive must be uploaded to S3 by a maintainer under this key.
    data_dir = (
        download_s3_data(
            filename=f"ca_water_v{REFERENCE_VERSION}.zip",
            key=(
                f"inputs/aqueous_solutions/ca_water/ca_water_v{REFERENCE_VERSION}.zip"
            ),
        )
        / "ca_water"
    )
    # Staged here so the analysis never downloads anything
    stage_reference_data(data_dir, OUT_PATH / "references", REFERENCE_FILES)

    start_config = read(data_dir / "init.xyz")
    start_config.info["charge"] = 2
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
        seed=SEED,
        stats_every=100,
        rotate_restart=True,
        traj_every=TRAJ_EVERY,
        file_prefix=write_dir / "md",
        write_kwargs={"columns": ["symbols", "positions", "momenta", "masses"]},
    )

    try:
        md.run()
    except Exception as exc:
        warn(f"Error running MD for {model_name}: {exc}", stacklevel=2)
        # Raised so the run is logged as failed, and rerun with --skip-completed
        raise
    failed_marker.unlink()
