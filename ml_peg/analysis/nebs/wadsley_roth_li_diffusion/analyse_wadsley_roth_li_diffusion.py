"""Analyse Wadsley-Roth Li diffusion benchmark."""

from __future__ import annotations

from functools import cache
import json
from pathlib import Path
from typing import Any
from warnings import warn

from ase import Atoms
from ase.io import read, write
import numpy as np
import plotly.graph_objects as go
import pytest

from ml_peg.analysis.utils.decorators import build_table, cell_to_scatter
from ml_peg.analysis.utils.run_log import completed_models
from ml_peg.analysis.utils.utils import get_struct_info, load_metrics_config
from ml_peg.app import APP_ROOT
from ml_peg.app.utils.filtering import write_values
from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "nebs" / "wadsley_roth_li_diffusion" / "outputs"
OUT_PATH = APP_ROOT / "data" / "nebs" / "wadsley_roth_li_diffusion"
ASSETS_PATH = "/assets/nebs/wadsley_roth_li_diffusion"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)

# Quantities compared to DFT, and the metric each contributes to
QUANTITIES = {
    "forward": "Barrier MAE",
    "reverse": "Barrier MAE",
    "reaction_energy": "Reaction Energy MAE",
}
UNCONVERGED = "Unconverged Percentage"
# Values written for each hop, for the app to recompute metrics from
HOP_VALUES = (*QUANTITIES, "converged")


@cache
def get_info() -> dict[str, list]:
    """
    Get and write out metadata for each hop, from the DFT reference bands.

    Returns
    -------
    dict[str, list]
        Elements and name of each hop.
    """
    return get_struct_info(
        calc_path=CALC_PATH,
        model_name="DFT",
        glob_pattern="*.xyz",
        index="0",
        include_filenames=True,
        write_info=True,
        write_structs=False,
        out_path=OUT_PATH,
    )


def get_quantities(energies: np.ndarray) -> dict[str, float]:
    """
    Get barriers and the reaction energy from the energies along a band.

    Parameters
    ----------
    energies
        Energy of each image.

    Returns
    -------
    dict[str, float]
        Forward barrier, reverse barrier, and reaction energy.
    """
    return {
        "forward": float(energies.max() - energies[0]),
        "reverse": float(energies.max() - energies[-1]),
        "reaction_energy": float(energies[-1] - energies[0]),
    }


def read_band(path: Path) -> tuple[list[Atoms], np.ndarray, bool] | None:
    """
    Read a band, whether or not its NEB converged.

    Parameters
    ----------
    path
        Path to the band.

    Returns
    -------
    tuple[list[Atoms], np.ndarray, bool] | None
        Images, their energies, and whether the NEB converged, or `None` if the NEB is
        missing, unreadable, or failed.
    """
    if not path.exists():
        return None
    try:
        band = read(path, index=":")
    except Exception as exc:
        warn(f"Unable to read {path}: {exc}", stacklevel=2)
        return None
    # Failed calculations are written without energies
    if not band or any(image.calc is None for image in band):
        return None
    energies = np.array([image.get_potential_energy() for image in band])
    if not np.isfinite(energies).all():
        return None
    return band, energies, bool(band[0].info["converged"])


def read_references(models: list[str]) -> dict[str, list[Atoms]]:
    """
    Read the DFT bands, skipping the analysis if any are missing or incomplete.

    Parameters
    ----------
    models
        Models with completed calculations, whose hops all need a DFT band.

    Returns
    -------
    dict[str, list[Atoms]]
        Images of each DFT band, keyed by hop name.
    """
    restore = "Rerun the calculation for any model to restore the DFT bands."
    paths = {path.stem: path for path in sorted((CALC_PATH / "DFT").glob("*.xyz"))}
    # Hops are taken from the DFT bands, so any missing would otherwise be left out
    calculated = {
        path.stem for model in models for path in (CALC_PATH / model).glob("*.xyz")
    }
    if missing := sorted(calculated - set(paths)):
        pytest.skip(f"DFT bands missing for {', '.join(missing)}. {restore}")

    bands = {}
    for name, path in paths.items():
        try:
            bands[name] = read(path, index=":")
        except Exception as exc:
            pytest.skip(f"Unable to read {path}: {exc}. {restore}")
        # A barrier needs at least one image between the end points
        if len(bands[name]) < 3:
            pytest.skip(f"Too few images in {path}. {restore}")
    return bands


def select_images(energies: np.ndarray, n_images: int) -> np.ndarray:
    """
    Select the images of an MLIP band for the app to show.

    Parameters
    ----------
    energies
        Energy of each image.
    n_images
        Number of images to select. Matching the number of DFT images lets the app
        show both at the same point along the hop.

    Returns
    -------
    np.ndarray
        Indices of evenly spaced images, with the closest replaced by the highest image
        if it is not already selected, as this defines the barriers.
    """
    indices = np.linspace(0, len(energies) - 1, n_images).round().astype(int)
    highest = energies.argmax()
    if highest not in indices:
        # The end points are always kept
        indices[1 + np.abs(indices[1:-1] - highest).argmin()] = highest
    return indices


def build_profile(
    ref_energies: np.ndarray,
    pred_energies: np.ndarray,
    pred_positions: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    """
    Build a figure comparing the DFT and MLIP energies along a hop.

    Parameters
    ----------
    ref_energies
        Energy of each DFT image.
    pred_energies
        Energy of each MLIP image shown.
    pred_positions
        Position of each MLIP image shown, as a fraction of the band.
    model_name
        Name of MLIP.

    Returns
    -------
    dict[str, Any]
        Serialised figure. Bands have different numbers of images, so are plotted
        against the fraction of the band.
    """
    fig = go.Figure()
    for name, positions, energies, dash in (
        ("PBE(+U)", np.linspace(0, 1, len(ref_energies)), ref_energies, "solid"),
        (model_name, pred_positions, pred_energies, "dash"),
    ):
        fig.add_trace(
            go.Scatter(
                x=positions.round(4).tolist(),
                y=(energies - energies[0]).round(5).tolist(),
                mode="lines+markers",
                name=name,
                line={"dash": dash},
            )
        )
    fig.update_layout(
        xaxis={"title": {"text": "Fraction of band"}},
        yaxis={"title": {"text": "Relative energy / eV"}},
    )
    return json.loads(fig.to_json())


def write_images(path: Path, band: list[Atoms]) -> None:
    """
    Write images of a band for the app to visualise.

    Parameters
    ----------
    path
        Path to write images to.
    band
        Images to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [
        Atoms(
            numbers=image.numbers,
            positions=image.positions,
            cell=image.cell,
            pbc=True,
        )
        for image in band
    ]
    write(path, images, format="extxyz")


@pytest.fixture
def hops() -> dict[str, Any]:
    """
    Get barriers and reaction energies for all hops.

    Returns
    -------
    dict[str, Any]
        Values of each quantity for each hop, and whether its NEB converged, keyed by
        quantity then model name, and the points to plot for each model. Values are NaN
        for failed hops.
    """
    models = completed_models(CALC_PATH, MODELS)
    ref_bands = read_references(models)
    names = get_info()["filenames"]
    values = {quantity: {"ref": []} for quantity in HOP_VALUES}
    points = {}

    ref_energies = {}
    for name in names:
        ref_band = ref_bands[name]
        ref_energies[name] = np.array([img.get_potential_energy() for img in ref_band])
        write_images(OUT_PATH / "DFT" / f"{name}.xyz", ref_band)
        for quantity, value in get_quantities(ref_energies[name]).items():
            values[quantity]["ref"].append(value)
        values["converged"]["ref"].append(1.0)

    for model_name in models:
        for quantity in HOP_VALUES:
            values[quantity][model_name] = []
        points[model_name] = {metric: [] for metric in QUANTITIES.values()}

        for name in names:
            result = read_band(CALC_PATH / model_name / f"{name}.xyz")
            if result is None:
                for quantity in HOP_VALUES:
                    values[quantity][model_name].append(float("nan"))
                continue

            band, energies, converged = result
            values["converged"][model_name].append(float(converged))
            status = "" if converged else ", unconverged"
            # Only images with structures saved are plotted, so all can be clicked
            shown = select_images(energies, len(ref_energies[name]))
            positions = shown / (len(band) - 1)
            write_images(
                OUT_PATH / model_name / f"{name}.xyz", [band[index] for index in shown]
            )
            profile = build_profile(
                ref_energies[name], energies[shown], positions, model_name
            )
            ref_quantities = get_quantities(ref_energies[name])
            for quantity, value in get_quantities(energies).items():
                values[quantity][model_name].append(value)
                points[model_name][QUANTITIES[quantity]].append(
                    {
                        "id": f"{name} ({quantity.replace('_', ' ')}{status})",
                        "reaction": name,
                        "ref": ref_quantities[quantity],
                        "pred": value,
                        "data_paths": {
                            "ref": f"{ASSETS_PATH}/DFT/{name}.xyz",
                            "pred": f"{ASSETS_PATH}/{model_name}/{name}.xyz",
                        },
                        "profile_figure": profile,
                    }
                )

    for quantity in HOP_VALUES:
        write_values(OUT_PATH / f"{quantity}.json", names, values[quantity])

    return {"values": values, "points": points}


def get_metrics(
    values: dict[str, dict[str, list[float]]],
) -> dict[str, dict[str, float | None]]:
    """
    Get all metrics.

    Parameters
    ----------
    values
        Values for each hop, and whether its NEB converged, keyed by quantity then
        model name, plus a "ref" entry for each quantity. Values are NaN for failed
        hops.

    Returns
    -------
    dict[str, dict[str, float | None]]
        Metric names and values for all models. `None` if there are no hops. Errors
        include unconverged hops, and are NaN if any hop failed.
    """
    metrics = {metric: {} for metric in (*QUANTITIES.values(), UNCONVERGED)}
    n_hops = len(values["forward"]["ref"])

    for model_name in MODELS:
        if n_hops == 0:
            for metric in metrics.values():
                metric[model_name] = None
            continue
        if model_name not in values["forward"]:
            for metric in metrics.values():
                metric[model_name] = float("nan")
            continue

        errors = {metric: [] for metric in QUANTITIES.values()}
        for quantity, metric in QUANTITIES.items():
            pred = np.array(values[quantity][model_name], dtype=float)
            errors[metric].append(np.abs(pred - np.array(values[quantity]["ref"])))
        for metric, metric_errors in errors.items():
            metrics[metric][model_name] = float(np.mean(metric_errors))

        # Failed hops are NaN, so also count as unconverged
        converged = np.array(values["converged"][model_name], dtype=float) == 1
        metrics[UNCONVERGED][model_name] = float(100 * (1 - converged.mean()))

    return metrics


@pytest.fixture
@build_table(
    filename=OUT_PATH / "wadsley_roth_li_diffusion_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(hops: dict[str, Any]) -> dict[str, dict]:
    """
    Get all Wadsley-Roth Li diffusion metrics.

    Parameters
    ----------
    hops
        Values and points for all hops.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    return get_metrics(hops["values"])


@pytest.fixture
@cell_to_scatter(
    filename=OUT_PATH / "interactive.json",
    x_label="DFT / eV",
    y_label="MLIP / eV",
)
def interactive_dataset(hops: dict[str, Any]) -> dict[str, Any]:
    """
    Get points for the scatter plot shown for each table cell.

    Parameters
    ----------
    hops
        Values and points for all hops.

    Returns
    -------
    dict[str, Any]
        Metric labels, and points for each model and metric.
    """
    return {
        "metrics": {metric: metric for metric in QUANTITIES.values()},
        "models": {
            model_name: {
                "metrics": {
                    metric: {"points": metric_points}
                    for metric, metric_points in model_points.items()
                }
            }
            for model_name, model_points in hops["points"].items()
        },
    }


def test_wadsley_roth_li_diffusion(
    metrics: dict[str, dict], interactive_dataset: dict[str, Any]
) -> None:
    """
    Run Wadsley-Roth Li diffusion test.

    Parameters
    ----------
    metrics
        All Wadsley-Roth Li diffusion metrics.
    interactive_dataset
        Points for the scatter plots.
    """
    return
