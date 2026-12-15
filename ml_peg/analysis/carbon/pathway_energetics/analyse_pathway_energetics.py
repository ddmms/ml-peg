"""Analyse single-point energies along carbon pathways."""

from __future__ import annotations

import json
from pathlib import Path

from ase.io import read
import numpy as np
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_parity, plot_scatter
from ml_peg.analysis.utils.run_log import completed_models
from ml_peg.analysis.utils.utils import load_metrics_config, mae, write_struct_info
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.utils.utils import download_s3_data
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
    "single": (START, "TS251", "M17"),
    "two_step": (START, "TS253", "M119", "TS133", "M17"),
}
N_ATOMS = 8


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_energies.json",
    title="Energies relative to the starting minimum",
    x_label="DFT relative energy / meV per atom",
    y_label="MLIP relative energy / meV per atom",
    hoverdata={"Structure": SYSTEMS},
)
def energies() -> dict[str, list[float]]:
    """
    Calculate energies relative to the starting minimum for each method.

    Returns
    -------
    dict[str, list[float]]
        DFT and MLIP relative energies in meV per atom, in SYSTEMS order.
    """
    data_path = (
        download_s3_data(
            key="inputs/carbon/pathway_energetics/pathway_energetics.zip",
            filename="pathway_energetics.zip",
        )
        / "pathway_energetics"
    )
    reference = json.loads((data_path / "reference_1280.json").read_text())
    write_struct_info(data_path / "structures.extxyz", OUT_PATH)
    results = {"ref": reference}

    for model_name in completed_models(CALC_PATH, MODELS):
        results[model_name] = {}
        for name in (START, *SYSTEMS):
            path = CALC_PATH / model_name / f"{name}.extxyz"
            results[model_name][name] = (
                read(path).info.get("pred_energy", np.nan) if path.is_file() else np.nan
            )

    # Both pathways share M17, so count it only once.
    return {
        key: [(values[name] - values[START]) * 1000 / N_ATOMS for name in SYSTEMS]
        for key, values in results.items()
    }


@pytest.fixture
def metric_1(energies: dict[str, list[float]]) -> dict[str, float]:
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
    hoverdata={"Step": [f"{ts} − {minimum}" for ts, minimum in STEPS]},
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
def metric_2(steps: dict[str, list[float]]) -> dict[str, float]:
    """
    Calculate the stepwise energy difference MAE.

    Parameters
    ----------
    steps
        DFT and MLIP energy differences for the three forward steps.

    Returns
    -------
    dict[str, float]
        MAE over the three steps for each model.
    """
    return {
        model: mae(steps["ref"], values)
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
    metric_1: dict[str, float], metric_2: dict[str, float]
) -> dict[str, dict[str, float]]:
    """
    Collect both pathway metrics for the benchmark table.

    Parameters
    ----------
    metric_1
        Relative energy MAE for each model.
    metric_2
        Stepwise energy difference MAE for each model.

    Returns
    -------
    dict[str, dict[str, float]]
        Per-model errors in meV per atom, keyed by metric name.
    """
    return {
        "Relative energy MAE": metric_1,
        "Stepwise energy difference MAE": metric_2,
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
        filename=OUT_PATH / f"profile_{key}.json",
        title="Graphite to diamond",
        x_label="Structure in pathway order",
        y_label="Energy relative to M121 / meV per atom",
        show_line=True,
        hovertemplate="%{x}<br>%{y:.3f} meV/atom<extra>%{fullData.name}</extra>",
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
