"""Analyse single-point energies along carbon pathways."""

from __future__ import annotations

import json
from pathlib import Path
from warnings import warn

from ase.io import read, write
import numpy as np
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_parity, plot_scatter
from ml_peg.analysis.utils.run_log import completed_models, reference_path
from ml_peg.analysis.utils.utils import load_metrics_config, mae, write_struct_info
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "carbon" / "pathway_energetics" / "outputs"
OUT_PATH = APP_ROOT / "data" / "carbon" / "pathway_energetics"

DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    Path(__file__).with_name("metrics.yml")
)

START = "M121"
SYSTEMS = ("TS251", "M17", "TS253", "M119", "TS133")
STEPS = (("TS251", START), ("TS253", START), ("TS133", "M119"))
PATHWAYS = {
    "Single-step": (START, "TS251", "M17"),
    "Two-step": (START, "TS253", "M119", "TS133", "M17"),
}
# The shared endpoint M17 opens the single-step profile.
PATHWAY_FOR = {
    name: "Single-step" if name in PATHWAYS["Single-step"] else "Two-step"
    for name in SYSTEMS
}
N_ATOMS = 8


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_energies.json",
    title="Energies relative to the starting minimum",
    x_label="DFT relative energy / meV per atom",
    y_label="MLIP relative energy / meV per atom",
    hoverdata={
        "Structure": SYSTEMS,
        "Pathway": [PATHWAY_FOR[name] for name in SYSTEMS],
    },
)
def energies() -> dict[str, list[float]]:
    """
    Calculate energies relative to the starting minimum for each method.

    Returns
    -------
    dict[str, list[float]]
        DFT and MLIP relative energies in meV per atom, in SYSTEMS order.
    """
    data_path = reference_path(CALC_PATH)
    try:
        reference = json.loads((data_path / "reference_1280.json").read_text())
        if not all(np.isfinite(reference[name]) for name in (START, *SYSTEMS)):
            pytest.skip("Non-finite reference energy. Please re-run mock calculation.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        pytest.skip(f"Invalid reference data: {exc}. Please re-run mock calculation.")

    write_struct_info(data_path / "structures.extxyz", OUT_PATH)
    structures = {
        atoms.info["structure_id"]: atoms
        for atoms in read(data_path / "structures.extxyz", index=":")
    }
    for key, names in PATHWAYS.items():
        write(OUT_PATH / f"{key}.extxyz", [structures[name] for name in names])
    results = {"ref": reference}

    for model_name in completed_models(CALC_PATH, MODELS):
        results[model_name] = {}
        for name in (START, *SYSTEMS):
            path = CALC_PATH / model_name / f"{name}.extxyz"
            results[model_name][name] = np.nan
            if not path.is_file():
                continue
            try:
                value = float(read(path).info.get("pred_energy", np.nan))
            except Exception as exc:
                warn(f"Could not read {model_name}/{name}: {exc}", stacklevel=2)
                continue
            if np.isfinite(value):
                results[model_name][name] = value

    # Both pathways share M17, so count it only once.
    return {
        key: [(values[name] - values[START]) * 1000 / N_ATOMS for name in SYSTEMS]
        for key, values in results.items()
    }


@pytest.fixture
def relative_energy_mae(energies: dict[str, list[float]]) -> dict[str, float]:
    """
    Calculate the relative energy MAE.

    Parameters
    ----------
    energies
        DFT and MLIP energies relative to M121.

    Returns
    -------
    dict[str, float]
        MAE over the five distinct non-starting geometries for each model.
    """
    return {
        model: mae(energies["ref"], values)
        for model, values in energies.items()
        if model != "ref"
    }


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_steps.json",
    title="Energy differences from the preceding minimum",
    x_label="DFT energy difference / meV per atom",
    y_label="MLIP energy difference / meV per atom",
    hoverdata={
        "Step": [f"{ts} − {minimum}" for ts, minimum in STEPS],
        "Pathway": [PATHWAY_FOR[ts] for ts, _ in STEPS],
    },
)
def steps(energies: dict[str, list[float]]) -> dict[str, list[float]]:
    """
    Calculate energy differences for the three forward steps.

    Parameters
    ----------
    energies
        DFT and MLIP energies relative to M121.

    Returns
    -------
    dict[str, list[float]]
        DFT and MLIP energy differences in meV per atom, in STEPS order.
    """
    differences = {}
    for key, values in energies.items():
        relative = dict(zip(SYSTEMS, values, strict=True))
        relative[START] = 0.0
        differences[key] = [relative[ts] - relative[minimum] for ts, minimum in STEPS]

    return differences


@pytest.fixture
def stepwise_mae(
    steps: dict[str, list[float]], energies: dict[str, list[float]]
) -> dict[str, float]:
    """
    Calculate the stepwise energy difference MAE.

    Parameters
    ----------
    steps
        DFT and MLIP energy differences for the three forward steps.
    energies
        Relative energies used to check that all six predictions are available.

    Returns
    -------
    dict[str, float]
        MAE over the three steps for each model.
    """
    return {
        model: mae(steps["ref"], values)
        if np.isfinite(energies[model]).all()
        else np.nan
        for model, values in steps.items()
        if model != "ref"
    }


@pytest.fixture
@build_table(
    filename=OUT_PATH / "pathway_energetics_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(
    relative_energy_mae: dict[str, float], stepwise_mae: dict[str, float]
) -> dict[str, dict[str, float]]:
    """
    Collect both pathway metrics for the benchmark table.

    Parameters
    ----------
    relative_energy_mae
        Relative energy MAE for each model.
    stepwise_mae
        Stepwise energy difference MAE for each model.

    Returns
    -------
    dict[str, dict[str, float]]
        Per-model errors in meV per atom, keyed by metric name.
    """
    return {
        "Relative energy MAE": relative_energy_mae,
        "Stepwise energy difference MAE": stepwise_mae,
    }


def write_profile(
    key: str, names: tuple[str, ...], energies: dict[str, list[float]]
) -> None:
    """
    Save a profile of the selected geometries in pathway order.

    Parameters
    ----------
    key
        Pathway identifier for the saved figure.
    names
        Ordered minima and transition-state geometries.
    energies
        Relative energies in meV per atom, excluding M121.
    """

    @plot_scatter(
        filename=OUT_PATH / "profiles" / f"{key}.json",
        title=f"{key} pathway from graphite to diamond",
        x_label="Structure in pathway order",
        y_label="Energy relative to M121 / meV per atom",
        show_line=True,
        hoverdata={"Pathway": [key] * len(names)},
        hovertemplate="%{x}<br>%{y:.3f} meV/atom<br>",
    )
    def profile() -> dict[str, tuple[list[str], list[float]]]:
        """
        Order the relative energies along the pathway.

        Returns
        -------
        dict[str, tuple[list[str], list[float]]]
            Structure labels and energies for DFT and each MLIP.
        """
        results = {}
        for model, values in energies.items():
            relative = dict(zip(SYSTEMS, values, strict=True))
            relative[START] = 0.0
            label = "DFT (r²SCAN)" if model == "ref" else model
            results[label] = (list(names), [relative[name] for name in names])
        return results

    profile()


def test_pathway_energetics(
    metrics: dict[str, dict[str, float]], energies: dict[str, list[float]]
) -> None:
    """
    Run the carbon pathway analysis.

    Parameters
    ----------
    metrics
        Relative and stepwise energy errors for the selected models.
    energies
        DFT and MLIP relative energies for plotting.
    """
    for key, names in PATHWAYS.items():
        write_profile(key, names, energies)
    print(metrics)
