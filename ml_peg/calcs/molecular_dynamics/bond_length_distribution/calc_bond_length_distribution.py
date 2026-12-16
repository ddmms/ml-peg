"""
Measure covalent bond length deviations during molecular dynamics.

A molecular dynamics simulation is run for each of a set of small organic
molecules, and the deviation of a tracked covalent bond from its reference
equilibrium length is measured over the trajectory.
"""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any
from warnings import warn

import pytest

pytest.importorskip("mlipaudit", reason="Please install `mlipaudit` extra")
from mlipaudit.benchmarks.bond_length_distribution.bond_length_distribution import (
    BOND_LENGTH_DISTRIBUTION_DATASET_FILENAME,
    BondLengthDistributionModelOutput,
)
from mlipaudit.io import write_model_output_to_disk

from ml_peg.calcs.utils.mlipaudit import MlPegBondLengthDistributionBenchmark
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
def test_bond_length_distribution(mlip: tuple[str, Any]) -> None:
    """
    Benchmark covalent bond length deviations during MD.

    Parameters
    ----------
    mlip
        Name of model and model object to get calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="low")
    calc = model.add_d3_calculator(calc)

    data_input_dir = download_s3_data(
        key="inputs/molecular_dynamics/bond_length_distribution/bond_length_distribution.zip",
        filename="bond_length_distribution.zip",
    )

    benchmark_name = MlPegBondLengthDistributionBenchmark.name

    dataset_dir = OUT_PATH / benchmark_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(
        data_input_dir / benchmark_name / BOND_LENGTH_DISTRIBUTION_DATASET_FILENAME,
        dataset_dir,
    )

    benchmark = MlPegBondLengthDistributionBenchmark(
        force_field=calc,
        data_input_dir=data_input_dir,
        run_mode="standard",
    )
    try:
        benchmark.run_model()
    except Exception as exc:
        warn(
            f"Error running bond length distribution benchmark for {model_name}: {exc}",
            stacklevel=2,
        )
        # An empty set of molecules is treated as a failed benchmark by analyze().
        benchmark.model_output = BondLengthDistributionModelOutput(molecules=[])

    write_model_output_to_disk(
        "bond_length_distribution", benchmark.model_output, OUT_PATH / model_name
    )
