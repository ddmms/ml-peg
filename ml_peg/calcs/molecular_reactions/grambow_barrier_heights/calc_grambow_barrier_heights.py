"""
Compute the Grambow reaction barrier dataset.

Grambow, C.A., Pattanaik, L. & Green, W.H.
Reactants, products, and transition states of elementary chemical reactions
based on quantum chemistry.
Sci Data 7, 137 (2020).
DOI: 10.1038/s41597-020-0460-4
"""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any
from warnings import warn

import pytest

pytest.importorskip("mlipaudit", reason="Please install `mlipaudit` extra")
from mlipaudit.benchmarks.reactivity.reactivity import (
    GRAMBOW_DATASET_FILENAME,
    ReactivityModelOutput,
)

from ml_peg.calcs.utils.mlipaudit import MlPegGrambowBarrierHeightsBenchmark
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1


@pytest.mark.fast
@pytest.mark.parametrize("mlip", MODELS.items())
@pytest.mark.test_suite("mlip_audit")
def test_grambow_barrier_heights(mlip: tuple[str, Any]) -> None:
    """
    Benchmark the Grambow reaction barrier dataset.

    Parameters
    ----------
    mlip
        Name of model and model object to get calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")
    calc = model.add_d3_calculator(calc)

    data_input_dir = download_s3_data(
        key="inputs/molecular_reactions/grambow_barrier_heights/grambow_barrier_heights.zip",
        filename="grambow_barrier_heights.zip",
    )

    out_path = OUT_PATH / model_name
    out_path.mkdir(parents=True, exist_ok=True)

    benchmark_name = MlPegGrambowBarrierHeightsBenchmark.name
    dataset_dir = OUT_PATH / benchmark_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(
        data_input_dir / "grambow_barrier_heights" / GRAMBOW_DATASET_FILENAME,
        dataset_dir,
    )

    benchmark = MlPegGrambowBarrierHeightsBenchmark(
        force_field=calc,
        data_input_dir=OUT_PATH,
        run_mode="standard",
    )
    try:
        benchmark.run_model()
    except Exception as exc:
        warn(
            f"Error running Grambow barrier heights benchmark for {model_name}: {exc}",
            stacklevel=2,
        )
        benchmark.model_output = ReactivityModelOutput(
            reaction_ids=[], energy_predictions=[]
        )

    (out_path / "model_output.json").write_text(
        benchmark.model_output.model_dump_json()
    )
