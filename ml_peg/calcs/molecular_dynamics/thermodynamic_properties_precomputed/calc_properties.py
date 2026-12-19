"""
Stage precomputed thermodynamic properties of selected organic liquids.

Liquids include 146 chemicals from https://doi.org/10.1021/ct200731v
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from shutil import copy2
from typing import Any
from warnings import warn

import pytest

from ml_peg.analysis.molecular_dynamics.thermodynamic_properties.utils import (
    has_usable_md_row,
)
from ml_peg.calcs.molecular_dynamics.thermodynamic_properties.utils import (
    get_available_cas,
    get_config_path,
)
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

OUT_PATH = Path(__file__).parent / "outputs"
CALC_VERSION = 1


@cache
def get_precomputed_logs(model_name: str) -> Path:
    """
    Get the path to precomputed thermodynamic property logs.

    Parameters
    ----------
    model_name
        Name of the model.

    Returns
    -------
    pathlib.Path
        Path to the directory containing the precomputed log files.
    """
    logs_path = (
        download_s3_data(
            filename=f"thermodynamic_properties_{model_name}.zip",
            key=(
                "inputs/molecular_dynamics/"
                "thermodynamic_properties_precomputed/"
                f"thermodynamic_properties_{model_name}.zip"
            ),
        )
        / f"thermodynamic_properties_{model_name}"
    )

    if not logs_path.is_dir():
        raise FileNotFoundError(f"Expected log directory: {logs_path}")

    return logs_path


def stage_precomputed_results(
    model_name: str,
    cas: str,
    config_path: Path,
    logs_path: Path,
) -> bool:
    """
    Stage precomputed thermodynamic property results for one system.

    Parameters
    ----------
    model_name
        Name of the model.
    cas
        CAS number identifying the system.
    config_path
        Path to the shared input configurations.
    logs_path
        Path to the precomputed log files.

    Returns
    -------
    bool
        Whether both phases were staged successfully.
    """
    out_dir = OUT_PATH / model_name
    phases = ("liq", "gas")

    xyz_files = [
        config_path / "equilibrated_structures_xyz" / f"{cas}-{phase}.xyz"
        for phase in phases
    ]
    log_files = [logs_path / f"{cas}-{phase}.log" for phase in phases]

    missing = [path.name for path in xyz_files if not path.is_file()]
    if missing:
        warn(
            f"Skipping {model_name}, {cas}: missing {', '.join(missing)}",
            stacklevel=2,
        )
        return False

    out_dir.mkdir(exist_ok=True, parents=True)

    invalid_logs = [
        path
        for path, phase in zip(log_files, phases, strict=True)
        if not has_usable_md_row(path, phase)
    ]

    if invalid_logs:
        for path in invalid_logs:
            (out_dir / path.with_suffix(".failed").name).touch()
        warn(
            f"Skipping {model_name}, {cas}: missing or invalid "
            f"{', '.join(path.name for path in invalid_logs)}",
            stacklevel=2,
        )
        return False

    for path in xyz_files + log_files:
        copy2(path, out_dir / path.name)

    for path in log_files:
        (out_dir / path.with_suffix(".failed").name).unlink(missing_ok=True)

    return True


@pytest.mark.parametrize("mlip", MODELS.items())
def test_thermodynamic_properties_precomputed(
    mlip: tuple[str, Any],
    cas: str,
) -> None:
    """
    Stage precomputed thermodynamic property results.

    Parameters
    ----------
    mlip
        Name of model and model definition.
    cas
        CAS number identifier of the system.
    """
    model_name, _ = mlip

    if cas is None:
        pytest.skip(
            "No default CAS subset for precomputed results. "
            "Pass --cas with a CAS number or 'all'."
        )

    config_path = get_config_path()
    logs_path = get_precomputed_logs(model_name)

    cas_numbers = get_available_cas() if cas == "all" else [cas]

    staged = False

    for selected_cas in cas_numbers:
        staged |= stage_precomputed_results(
            model_name=model_name,
            cas=selected_cas,
            config_path=config_path,
            logs_path=logs_path,
        )

    if not staged:
        if cas == "all":
            pytest.skip(f"No precomputed results are available for {model_name}")
        pytest.fail(f"No precomputed results are available for {model_name}, {cas}")
