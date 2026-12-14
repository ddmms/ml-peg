"""
Calculate the transition metal complex energy datasets in GSCDB138 database.

https://arxiv.org/html/2508.13468v1
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ml_peg.calcs.utils.gscdb138 import run_gscdb138
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1

# Transition metal complex datasets.
DATASETS = [
    "3d4dIPSS",
    "CUAGAU83",
    "DAPD",
    "MME52",
    "MOBH28",
    "MOR13",
    "ROST61",
    "TMB11",
    "TMD10",
]


@pytest.mark.test_suite("mace-polar-1")
@pytest.mark.fast
@pytest.mark.parametrize("mlip", MODELS.items())
def test_gscdb138(mlip: tuple[str, Any]) -> None:
    """
    Run GSCDB138 benchmark.

    Parameters
    ----------
    mlip
        Name of model use and model to get calculator.
    """
    run_gscdb138(mlip=mlip, datasets=DATASETS, out_path=OUT_PATH)
