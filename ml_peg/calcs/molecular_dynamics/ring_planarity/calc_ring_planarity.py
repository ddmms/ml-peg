"""
Measure the planarity of aromatic rings during molecular dynamics.

A molecular dynamics simulation is run for each of a set of small organic
molecules with aromatic rings, and the deviation of the ring atoms from a
perfect plane is measured over the trajectory.
"""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any
from warnings import warn

import pytest

pytest.importorskip("mlipaudit", reason="Please install `mlipaudit` extra")
from mlipaudit.benchmarks.ring_planarity.ring_planarity import (
    RING_PLANARITY_DATASET,
    RingPlanarityModelOutput,
)
from mlipaudit.io import write_model_output_to_disk

from ml_peg.calcs.utils.mlipaudit import MlPegRingPlanarityBenchmark
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1


@pytest.mark.slow
@pytest.mark.parametrize("mlip", MODELS.items())
@pytest.mark.test_suite("mlip_audit")
def test_ring_planarity(mlip: tuple[str, Any]) -> None:
    """
    Benchmark aromatic ring planarity during MD.

    Parameters
    ----------
    mlip
        Name of model and model object to get calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="low")
    calc = model.add_d3_calculator(calc)

    data_input_dir = download_s3_data(
        key="inputs/molecular_dynamics/ring_planarity/ring_planarity.zip",
        filename="ring_planarity.zip",
    )

    dataset_dir = OUT_PATH / MlPegRingPlanarityBenchmark.name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(
        data_input_dir / MlPegRingPlanarityBenchmark.name / RING_PLANARITY_DATASET,
        dataset_dir,
    )

    benchmark = MlPegRingPlanarityBenchmark(
        force_field=calc,
        data_input_dir=data_input_dir,
        run_mode="standard",
    )
    try:
        benchmark.run_model()
    except Exception as exc:
        warn(
            f"Error running ring planarity benchmark for {model_name}: {exc}",
            stacklevel=2,
        )
        # An empty set of molecules is treated as a failed benchmark by analyze().
        benchmark.model_output = RingPlanarityModelOutput(molecules=[])

    write_model_output_to_disk(
        "ring_planarity", benchmark.model_output, OUT_PATH / model_name
    )
