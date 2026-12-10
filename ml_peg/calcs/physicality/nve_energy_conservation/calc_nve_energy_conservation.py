"""
Measure total energy conservation during NVE molecular dynamics.

A microcanonical (NVE) molecular dynamics simulation is run for each of a set of
representative systems, and the total mechanical energy ``E = PE + KE`` is recorded
along the trajectory. Without a thermostat, the total energy is a conserved quantity
of the dynamics, so any systematic drift is a defect of the potential or of the
forces derived from it.
"""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any
from warnings import warn

import pytest

pytest.importorskip("mlipaudit", reason="Please install `mlipaudit` extra")
from mlipaudit.benchmarks.nve_energy_conservation.nve_energy_conservation import (
    NVEEnergyConservationModelOutput,
)
from mlipaudit.io import write_model_output_to_disk

from ml_peg.calcs.utils.mlipaudit import MlPegNVEEnergyConservationBenchmark
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

BENCHMARK = MlPegNVEEnergyConservationBenchmark.name

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1


@pytest.mark.very_slow
@pytest.mark.parametrize("mlip", MODELS.items())
@pytest.mark.test_suite("mlip_audit")
def test_nve_energy_conservation(mlip: tuple[str, Any]) -> None:
    """
    Benchmark total energy conservation during NVE molecular dynamics.

    Parameters
    ----------
    mlip
        Name of model and model object to get calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="low")
    # Do not add D3 term: evaluate energy conservation of model alone.

    data_input_dir = download_s3_data(
        key=f"inputs/physicality/{BENCHMARK}/{BENCHMARK}.zip",
        filename=f"{BENCHMARK}.zip",
    )

    # Copy the input structures into the outputs, so the analysis can rebuild the
    # benchmark without downloading the data again.
    shutil.copytree(
        data_input_dir / BENCHMARK, OUT_PATH / BENCHMARK, dirs_exist_ok=True
    )

    benchmark = MlPegNVEEnergyConservationBenchmark(
        force_field=calc,
        data_input_dir=data_input_dir,
        run_mode="standard",
    )
    try:
        benchmark.run_model()
    except Exception as exc:
        warn(
            f"Error running NVE energy conservation benchmark for {model_name}: {exc}",
            stacklevel=2,
        )
        # An empty set of systems is treated as a failed benchmark by analyze().
        benchmark.model_output = NVEEnergyConservationModelOutput(
            structure_names=[],
            num_atoms=[],
            times_ps=[],
            potential_energies_ev=[],
            kinetic_energies_ev=[],
            skipped_structures=[],
        )

    write_model_output_to_disk(BENCHMARK, benchmark.model_output, OUT_PATH / model_name)
