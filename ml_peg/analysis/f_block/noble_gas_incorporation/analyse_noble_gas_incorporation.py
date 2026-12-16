"""Analyse noble gas incorporation in actinide dioxides against DFT+U."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from warnings import warn

from ase.io import read, write
import pytest

from ml_peg.analysis.utils.decorators import build_table, cell_to_scatter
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
            "Kr": 1.872,
            "Xe": 2.815,  # under-converged (0.1 eV/Å)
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


@pytest.fixture
def incorporation_energies() -> dict[str, dict[str, list[dict[str, Any]]]]:
    """
    Get reference and predicted incorporation energies, grouped by model and oxide.

    Relaxed structures are also copied to the app data directory for visualisation.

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

    results = {}
    for model_name in MODELS:
        model_dir = CALC_PATH / model_name
        if not model_dir.exists():
            continue

        struct_dir = OUT_PATH / model_name
        struct_dir.mkdir(parents=True, exist_ok=True)

        results[model_name] = {oxide: [] for oxide in OXIDES}
        for oxide in OXIDES:
            for site in SITES:
                for gas in NOBLE_GASES:
                    label = system_label(oxide, site, gas)
                    struct_file = model_dir / f"{label}.xyz"
                    if not struct_file.exists():
                        continue
                    atoms = read(struct_file)
                    write(struct_dir / f"{label}.xyz", atoms)
                    results[model_name][oxide].append(
                        {
                            "ref": REF_VALUES[oxide][site][gas],
                            "pred": atoms.info["e_inc_pred"],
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
        Scatter points per model and table column.
    """
    return {
        "metrics": METRIC_LABELS,
        "models": {
            model_name: {
                "metrics": {
                    oxide: {"points": points} for oxide, points in oxides.items()
                }
            }
            for model_name, oxides in incorporation_energies.items()
        },
    }


@pytest.fixture
def oxide_mae(
    incorporation_energies: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, dict[str, float | None]]:
    """
    Get the mean absolute error of incorporation energies for each oxide.

    Parameters
    ----------
    incorporation_energies
        Reference and predicted incorporation energies per model and oxide.

    Returns
    -------
    dict[str, dict[str, float | None]]
        MAE for each oxide (table column) and model.
    """
    results = {label: {} for label in METRIC_LABELS.values()}
    for model_name, oxides in incorporation_energies.items():
        for oxide, points in oxides.items():
            results[METRIC_LABELS[oxide]][model_name] = (
                mae([p["ref"] for p in points], [p["pred"] for p in points])
                if points
                else None
            )
    return results


@pytest.fixture
@build_table(
    filename=OUT_PATH / "noble_gas_incorporation_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(oxide_mae: dict[str, dict[str, float | None]]) -> dict[str, dict]:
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
    write_struct_info(
        data_path=sorted(CALC_PATH.glob("*/*.xyz")),
        out_path=OUT_PATH,
    )
