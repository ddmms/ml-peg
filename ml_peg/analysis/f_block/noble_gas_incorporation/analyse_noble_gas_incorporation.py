"""Analyse noble gas incorporation in actinide dioxides against DFT+U."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from warnings import warn

from ase.io import read, write
import numpy as np
import pytest

from ml_peg.analysis.utils.decorators import build_table, cell_to_scatter
from ml_peg.analysis.utils.run_log import completed_models, reference_path
from ml_peg.analysis.utils.utils import load_metrics_config, mae, write_struct_info
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.f_block.noble_gas_incorporation.calc_noble_gas_incorporation import (
    NOBLE_GASES,
    OXIDES,
    SITES,
)
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "f_block" / "noble_gas_incorporation" / "outputs"
OUT_PATH = APP_ROOT / "data" / "f_block" / "noble_gas_incorporation"
SCATTER_FILENAME = OUT_PATH / "noble_gas_incorporation_scatter.json"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)

# Table column (metric) name for each oxide
METRIC_LABELS = {oxide: f"{oxide} MAE" for oxide in OXIDES}

# DFT+U (PBEsol+U) incorporation energies (eV), E_inc(Ng, X) = E(Ng, X) - E(X) - E(Ng),
# for the octahedral interstitial and the An site of a bound <111> Schottky defect.
# Atomic positions were relaxed at fixed cell, mostly to 0.01 eV/Å. Values marked
# "under-converged" are slightly under-converged, with residual forces of 0.1 eV/Å:
# slow rotation of the magnetic moments limited force convergence in those cells.
DUMMY_REFERENCE = False
REF_VALUES = {
    "ThO2": {
        "interstitial": {"He": 0.749, "Kr": 6.835, "Xe": 10.210},
        "schottky": {"He": 0.134, "Kr": 1.600, "Xe": 2.440},
    },
    "UO2": {
        "interstitial": {
            "He": 0.860,
            "Kr": 7.262,
            "Xe": 10.6,  # under-converged (0.1 eV/Å force tol)
        },
        "schottky": {
            "He": 0.152,
            "Kr": 1.8,  # under-converged (0.1 eV/Å force tol)
            "Xe": 2.8,  # under-converged (0.1 eV/Å force tol)
        },
    },
    "NpO2": {
        "interstitial": {"He": 0.867, "Kr": 7.354, "Xe": 10.701},
        "schottky": {
            "He": 0.162,
            "Kr": 1.872,  # under-converged (0.1 eV/Å force tol)
            "Xe": 2.815,  # under-converged (0.1 eV/Å force tol)
        },
    },
    "PuO2": {
        "interstitial": {"He": 0.887, "Kr": 7.703, "Xe": 11.127},
        "schottky": {"He": 0.187, "Kr": 2.070, "Xe": 3.060},
    },
}


def system_label(oxide: str, site: str, gas: str) -> str:
    """
    Get the label identifying a single incorporation energy.

    Parameters
    ----------
    oxide
        Actinide dioxide formula.
    site
        Incorporation site.
    gas
        Noble gas symbol.

    Returns
    -------
    str
        Label, also used as the structure file stem.
    """
    return f"{oxide}_{site}_{gas}"


def read_prediction(model_name: str, label: str) -> tuple[float, Any]:
    """
    Read one predicted incorporation energy, checking the calculation succeeded.

    A missing, unreadable or failed system gives a NaN prediction with a warning, so
    that it voids the score of its oxide rather than being left out. A system whose
    relaxations did not converge is still scored, as a wrong prediction rather than
    missing data, with a warning.

    Parameters
    ----------
    model_name
        Name of the model.
    label
        System label, as given by ``system_label``.

    Returns
    -------
    tuple[float, Any]
        Predicted incorporation energy in eV, and the relaxed structure if the
        prediction is valid, otherwise ``None``.
    """
    struct_file = CALC_PATH / model_name / f"{label}.xyz"
    if not struct_file.is_file():
        warn(f"No output for {model_name} ({label}): {struct_file}", stacklevel=2)
        return np.nan, None

    try:
        atoms = read(struct_file)
        pred = float(atoms.info["e_inc_pred"])
    except Exception as exc:
        warn(f"Could not read a prediction from {struct_file}: {exc}", stacklevel=2)
        return np.nan, None

    if not np.isfinite(pred):
        error = atoms.info.get("error", "no energy recorded")
        warn(f"Calculation failed for {model_name} ({label}): {error}", stacklevel=2)
        return np.nan, None
    if not atoms.info.get("converged", False):
        warn(
            f"Relaxation not converged for {model_name} ({label}); scored anyway",
            stacklevel=2,
        )
    return pred, atoms


@pytest.fixture
def incorporation_energies() -> dict[str, dict[str, list[dict[str, Any]]]]:
    """
    Get reference and predicted incorporation energies, grouped by model and oxide.

    Skips, before reading any model or writing anything, unless the mock calculation
    completed under the current protocol. Only models whose calculations completed
    are read. Every system keeps its point, with a NaN prediction if it is missing or
    failed, so that it reaches the oxide's MAE. Valid relaxed structures are copied to
    the app data directory for visualisation.

    Returns
    -------
    dict[str, dict[str, list[dict[str, Any]]]]
        Points with ``ref``, ``pred`` and ``id`` for each model and oxide.
    """
    if DUMMY_REFERENCE:
        warn(
            "Noble gas incorporation reference energies are dummy placeholders.",
            stacklevel=2,
        )

    # Skip before any fixture publishes results if mock is absent, failed or stale
    reference_path(CALC_PATH)

    results = {}
    for model_name in completed_models(CALC_PATH, MODELS):
        struct_dir = OUT_PATH / model_name
        struct_dir.mkdir(parents=True, exist_ok=True)

        results[model_name] = {oxide: [] for oxide in OXIDES}
        for oxide in OXIDES:
            for site in SITES:
                for gas in NOBLE_GASES:
                    label = system_label(oxide, site, gas)
                    pred, atoms = read_prediction(model_name, label)
                    if atoms is not None:
                        write(struct_dir / f"{label}.xyz", atoms)
                    results[model_name][oxide].append(
                        {
                            "ref": REF_VALUES[oxide][site][gas],
                            "pred": pred,
                            "id": label,
                        }
                    )
    return results


@pytest.fixture
@cell_to_scatter(
    filename=SCATTER_FILENAME,
    x_label="DFT+U incorporation energy / eV",
    y_label="Predicted incorporation energy / eV",
)
def interactive_dataset(
    incorporation_energies: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    """
    Pre-generate parity plots for each model and oxide.

    Parameters
    ----------
    incorporation_energies
        Reference and predicted incorporation energies per model and oxide.

    Returns
    -------
    dict[str, Any]
        Scatter points per model and table column. Systems with no valid
        prediction are not plotted.
    """
    return {
        "metrics": METRIC_LABELS,
        "models": {
            model_name: {
                "metrics": {
                    oxide: {"points": [p for p in points if np.isfinite(p["pred"])]}
                    for oxide, points in oxides.items()
                }
            }
            for model_name, oxides in incorporation_energies.items()
        },
    }


@pytest.fixture
def oxide_mae(
    incorporation_energies: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, dict[str, float]]:
    """
    Get the mean absolute error of incorporation energies for each oxide.

    A NaN prediction for any of an oxide's systems makes its MAE NaN, so a model is
    never scored on only the systems that worked.

    Parameters
    ----------
    incorporation_energies
        Reference and predicted incorporation energies per model and oxide.

    Returns
    -------
    dict[str, dict[str, float]]
        MAE for each oxide (table column) and model, NaN if any system is missing.
    """
    results = {label: {} for label in METRIC_LABELS.values()}
    for model_name, oxides in incorporation_energies.items():
        for oxide, points in oxides.items():
            results[METRIC_LABELS[oxide]][model_name] = mae(
                [p["ref"] for p in points], [p["pred"] for p in points]
            )
    return results


@pytest.fixture
@build_table(
    filename=OUT_PATH / "noble_gas_incorporation_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(oxide_mae: dict[str, dict[str, float]]) -> dict[str, dict]:
    """
    Get all noble gas incorporation metrics.

    Parameters
    ----------
    oxide_mae
        MAE for each oxide and model.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    return oxide_mae


def test_noble_gas_incorporation(
    metrics: dict[str, dict], interactive_dataset: dict[str, Any]
) -> None:
    """
    Run noble gas incorporation analysis.

    Parameters
    ----------
    metrics
        All noble gas incorporation metrics.
    interactive_dataset
        Pre-generated parity plots for each model and oxide.
    """
    # Elements come from the mock calculation, which writes every system
    write_struct_info(
        data_path=sorted(reference_path(CALC_PATH).glob("*.xyz")),
        out_path=OUT_PATH,
    )
