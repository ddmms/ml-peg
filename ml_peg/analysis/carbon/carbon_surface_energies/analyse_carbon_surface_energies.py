"""Analyse carbon surface energies benchmark."""

from __future__ import annotations

from pathlib import Path

from ase.io import read
import numpy as np
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_parity
from ml_peg.analysis.utils.run_log import completed_models, reference_path
from ml_peg.analysis.utils.utils import get_struct_info, load_metrics_config, mape
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.carbon.carbon_surface_energies.calc_carbon_surface_energies import (
    AMORPHOUS_SYSTEM,
)
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "carbon" / "carbon_surface_energies" / "outputs"
OUT_PATH = APP_ROOT / "data" / "carbon" / "carbon_surface_energies"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)

INFO = get_struct_info(
    calc_path=CALC_PATH,
    glob_pattern="*.extxyz",
    index=0,
    write_info=True,
    write_structs=True,
    out_path=OUT_PATH,
    include_filenames=True,
)
SYSTEMS = INFO["filenames"]
RELAXED_SYSTEMS = [system for system in SYSTEMS if system != AMORPHOUS_SYSTEM]

AS_CUT_ENTRIES = [(system, "as_cut_surface_energy_j_m2") for system in SYSTEMS]
RELAXED_ENTRIES = [
    (system, "relaxed_surface_energy_j_m2") for system in RELAXED_SYSTEMS
]


def gather_metric_values(entries: list[tuple[str, str]]) -> dict[str, list]:
    """
    Gather reference and predicted values for a set of (system, info key) entries.

    Parameters
    ----------
    entries
        System and info-key pairs identifying which structures and fields to read.

    Returns
    -------
    dict[str, list]
        Reference and per-model predicted values, ordered as `entries`. A missing
        file appends `np.nan`, so it reaches the aggregate and voids that model's
        score, same as any other failed evaluation.
    """
    results = {"ref": []} | {mlip: [] for mlip in MODELS}

    # References come from the same calculation as the entries
    ref_dir = reference_path(CALC_PATH)
    for system, key in entries:
        results["ref"].append(read(ref_dir / f"{system}.extxyz").info[f"ref_{key}"])

    for model_name in completed_models(CALC_PATH, MODELS):
        model_dir = CALC_PATH / model_name
        for system, key in entries:
            struct_file = model_dir / f"{system}.extxyz"
            if not struct_file.is_file():
                results[model_name].append(np.nan)
                continue

            atoms = read(struct_file)
            results[model_name].append(atoms.info.get(key, np.nan))

    return results


def mape_or_nan(results: dict[str, list], model_name: str) -> float:
    """
    Get one model's mean absolute percentage error, or `np.nan` with no reference.

    Parameters
    ----------
    results
        Reference and per-model predicted values, from `gather_metric_values`.
    model_name
        Name of the model.

    Returns
    -------
    float
        Mean absolute percentage error, or `np.nan` if `results["ref"]` is empty.
    """
    if not results["ref"]:
        return np.nan
    return mape(results["ref"], results[model_name])


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_surface_energies_as_cut.json",
    title="As-cut surface energy",
    x_label="Reference as-cut surface energy / J per m^2",
    y_label="Predicted as-cut surface energy / J per m^2",
    hoverdata={"System": SYSTEMS},
)
def as_cut_surface_energy() -> dict[str, list]:
    """
    Get reference and predicted as-cut surface energy.

    Returns
    -------
    dict[str, list]
        Reference and per-model predicted as-cut surface energy, in J/m^2, for all
        three surfaces.
    """
    return gather_metric_values(AS_CUT_ENTRIES)


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_surface_energies_relaxed.json",
    title="Relaxed surface energy",
    x_label="Reference relaxed surface energy / J per m^2",
    y_label="Predicted relaxed surface energy / J per m^2",
    hoverdata={"System": RELAXED_SYSTEMS},
)
def relaxed_surface_energy() -> dict[str, list]:
    """
    Get reference and predicted relaxed surface energy.

    Returns
    -------
    dict[str, list]
        Reference and per-model predicted relaxed surface energy, in J/m^2, for the
        two surfaces with a relaxed reference.
    """
    return gather_metric_values(RELAXED_ENTRIES)


@pytest.fixture
@build_table(
    filename=OUT_PATH / "surface_energies_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(
    as_cut_surface_energy: dict[str, list], relaxed_surface_energy: dict[str, list]
) -> dict[str, dict]:
    """
    Get all surface energies metrics.

    Parameters
    ----------
    as_cut_surface_energy
        Reference and predicted as-cut surface energy.
    relaxed_surface_energy
        Reference and predicted relaxed surface energy.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    return {
        "As-cut surface energy MAPE": {
            m: mape_or_nan(as_cut_surface_energy, m) for m in MODELS
        },
        "Relaxed surface energy MAPE": {
            m: mape_or_nan(relaxed_surface_energy, m) for m in MODELS
        },
    }


@pytest.mark.test_suite("gap-20")
def test_carbon_surface_energies(metrics: dict[str, dict]) -> None:
    """
    Run surface energies test.

    Parameters
    ----------
    metrics
        All surface energies metrics.
    """
    return
