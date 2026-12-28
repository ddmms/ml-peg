"""Analyse the metal self-diffusion benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from warnings import warn

from ase.io import Trajectory
from ase.units import kB
import numpy as np
from plotly.colors import qualitative
import pytest
from scipy.integrate import trapezoid

from ml_peg.analysis.utils.decorators import (
    build_table,
    merge_saved_models,
    plot_scatter,
)
from ml_peg.analysis.utils.utils import (
    get_struct_info,
    load_metrics_config,
)
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.molecular_dynamics.metal_self_diffusion.calc_metal_self_diffusion import (  # noqa: E501
    REPEAT,
    VACF_SAMPLES,
    VACF_STEPS,
    load_vacf,
)
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

CALC_PATH = CALCS_ROOT / "molecular_dynamics" / "metal_self_diffusion" / "outputs"
OUT_PATH = APP_ROOT / "data" / "molecular_dynamics" / "metal_self_diffusion"

VACF_TAPER_STARTS = np.linspace(450.0, 600.0, 11)
VACF_TAPER_END = 1000.0
TAPER_SENSITIVITY_THRESHOLD = 0.05

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)

INFO = get_struct_info(
    calc_path=CALC_PATH,
    glob_pattern="*.xyz",
    index=0,
    write_info=True,
    write_structs=True,
    out_path=OUT_PATH,
    include_filenames=True,
    per_file_info={
        "temperatures": lambda atoms: np.asarray(
            atoms[0].info["temperatures"]
        ).tolist(),
        "diffusion_constants": lambda atoms: np.asarray(
            atoms[0].info["diffusion_constants"]
        ).tolist(),
        "n_atoms": lambda atoms: len(atoms[0]) * REPEAT**3,
    },
)


def has_expected_size(traj_path: Path, n_atoms: int) -> bool:
    """
    Check that VACFs were sampled from a trajectory of the current system size.

    Parameters
    ----------
    traj_path
        NPT trajectory that the VACFs saved beside it were sampled from.
    n_atoms
        Number of atoms in the repeated input structure.

    Returns
    -------
    bool
        Whether the trajectory is readable and holds ``n_atoms`` atoms.
    """
    try:
        with Trajectory(traj_path) as traj:
            found = len(traj[0])
    except Exception as exc:
        warn(f"Skipping VACFs, cannot read {traj_path}: {exc}", stacklevel=2)
        return False
    if found != n_atoms:
        warn(
            f"Skipping VACFs, expected {n_atoms} atoms in {traj_path}, "
            f"but found {found}",
            stacklevel=2,
        )
        return False
    return True


@pytest.fixture(scope="session")
def vacfs() -> dict:
    """
    Load raw VACFs and plot them with the central cosine taper.

    Returns
    -------
    dict
        Shared lag times and raw VACFs by model, element, and temperature.
    """
    results = {"times": None} | {model_name: {} for model_name in MODELS}

    for model_name in MODELS:
        for label, temperatures, n_atoms in zip(
            INFO["filenames"], INFO["temperatures"], INFO["n_atoms"], strict=True
        ):
            vacfs = np.full((len(temperatures), VACF_SAMPLES, VACF_STEPS + 1), np.nan)

            for t, temp in enumerate(temperatures):
                run_path = CALC_PATH / model_name / label / f"{temp:g}K"
                # Not run, or stopped before any VACF was saved
                if not any(run_path.glob("vacf_*.npy")):
                    continue
                if not has_expected_size(run_path / "npt.traj", n_atoms):
                    continue
                for s in range(VACF_SAMPLES):
                    data = load_vacf(run_path / f"vacf_{s}.npy")
                    if data is None:
                        continue
                    times, values = data
                    vacfs[t, s] = values
                    if results["times"] is None:
                        results["times"] = times

            results[model_name][label] = {
                temp: vacfs[t]
                for t, temp in enumerate(temperatures)
                if np.isfinite(vacfs[t]).any()
            }

    if results["times"] is not None:
        start = np.median(VACF_TAPER_STARTS)
        phase = np.clip((results["times"] - start) / (VACF_TAPER_END - start), 0, 1)
        plot_window = (1 + np.cos(np.pi * phase)) / 2

    for element in INFO["filenames"]:

        @plot_scatter(
            filename=OUT_PATH / f"{element}_vacfs.json",
            title=f"{element} VACFs",
            x_label="Time / ps",
            y_label=(
                r"$\text{Velocity autocorrelation} / "
                r"\mathrm{\mathring{A}}^{2}\,\mathrm{fs}^{-2}$"
            ),
            show_line=True,
            show_markers=False,
            hovertemplate=(
                "<b>Time: </b>%{x:.3f} ps<br>"
                "<b>Velocity autocorrelation: </b>%{y:.3g} Å²/fs²<br>"
                "<b>Temperature: </b>%{meta.temperature:g} K"
                "<extra>%{fullData.name}</extra>"
            ),
        )
        def curves(element=element):
            """Return mean curves for the selected element."""
            return {
                f"{model_name}, {temperature:g} K": (
                    (results["times"] / 1000).tolist(),
                    (np.nanmean(values, axis=0) * plot_window).tolist(),
                )
                for model_name in MODELS
                for temperature, values in results[model_name].get(element, {}).items()
            }

        curves()
        filename = OUT_PATH / f"{element}_vacfs.json"
        figure = json.loads(filename.read_text())
        for trace in figure["data"]:
            if "temperature" in trace.get("meta", {}):
                continue
            model_name, temperature = trace["name"].rsplit(", ", 1)
            trace["name"] = model_name
            trace["legendgroup"] = model_name
            trace["meta"] = {"temperature": float(temperature.removesuffix(" K"))}
        filename.write_text(json.dumps(figure))

    return results


@pytest.fixture(scope="session")
def diffusion_constants(vacfs: dict) -> dict:
    """
    Integrate VACFs and fit Arrhenius parameters for each element.

    Parameters
    ----------
    vacfs
        Shared lag times and raw VACFs by model, element, and temperature.

    Returns
    -------
    dict
        Diffusion coefficients in m²/s, uncertainties, and fits by model and element.
    """
    results = {model_name: {} for model_name in ("ref", *MODELS)}
    if vacfs["times"] is not None:
        phase = np.clip(
            (vacfs["times"][None, :] - VACF_TAPER_STARTS[:, None])
            / (VACF_TAPER_END - VACF_TAPER_STARTS[:, None]),
            0,
            1,
        )
        windows = (1 + np.cos(np.pi * phase)) / 2

    for label, temperatures, references in zip(
        INFO["filenames"],
        INFO["temperatures"],
        INFO["diffusion_constants"],
        strict=True,
    ):
        diffusion = np.asarray(references)
        fit = np.polyfit(1 / np.asarray(temperatures), np.log(diffusion), 1)
        results["ref"][label] = {
            "diffusion": diffusion,
            "fit": fit,
            "D0": float(np.exp(fit[1])),
            "E0": float(-kB * fit[0]),
        }

    for model_name in MODELS:
        for label, temperatures in zip(
            INFO["filenames"], INFO["temperatures"], strict=True
        ):
            if not vacfs[model_name].get(label):
                continue
            diffusion = np.full(len(temperatures), np.nan)
            diffusion_error = np.full(len(temperatures), np.nan)
            taper_sensitivity = np.full(len(temperatures), np.nan)
            for t, temperature in enumerate(temperatures):
                values = vacfs[model_name][label].get(temperature)
                if values is None or not np.isfinite(values).all():
                    continue
                samples = (
                    trapezoid(
                        values[None, :, :] * windows[:, None, :],
                        vacfs["times"],
                        axis=-1,
                    )
                    / 3
                    * 1e-5  # Conversion: 1 A^2/fs = 1e-5 m^2/s
                )
                means = samples.mean(axis=-1)
                diffusion[t] = np.median(means)
                taper_sensitivity[t] = (
                    np.ptp(means) / abs(diffusion[t]) if diffusion[t] != 0 else np.inf
                )
                median_samples = samples[np.argsort(means)[len(means) // 2]]
                diffusion_error[t] = (
                    2 * median_samples.std(ddof=1) / np.sqrt(len(median_samples))
                )
                if taper_sensitivity[t] > TAPER_SENSITIVITY_THRESHOLD:
                    warn(
                        f"Unstable taper estimate for {model_name}/{label}/"
                        f"{temperature:g}K: {taper_sensitivity[t]:.1%}",
                        stacklevel=2,
                    )
            accepted = np.isfinite(diffusion) & (
                taper_sensitivity <= TAPER_SENSITIVITY_THRESHOLD
            )
            valid = accepted & (diffusion > 0)
            valid_temperatures = np.asarray(temperatures)[valid]
            fit = (
                np.polyfit(1 / valid_temperatures, np.log(diffusion[valid]), 1)
                if len(np.unique(valid_temperatures)) >= 2
                else None
            )
            results[model_name][label] = {
                "diffusion": diffusion,
                "diffusion_error": diffusion_error,
                "taper_sensitivity": taper_sensitivity,
                "accepted": accepted,
                "fit": fit,
                "D0": float(np.exp(fit[1])) if fit is not None else None,
                "E0": float(-kB * fit[0]) if fit is not None else None,
            }

    return results


@pytest.fixture(scope="session")
def diffusion_plots(diffusion_constants: dict) -> None:
    """
    Plot diffusion coefficients and precomputed Arrhenius fits per element.

    Parameters
    ----------
    diffusion_constants
        Diffusion coefficients, uncertainties, and fitted D0 and E0 values.
    """
    results = diffusion_constants

    for element, temperatures in zip(
        INFO["filenames"], INFO["temperatures"], strict=True
    ):

        @plot_scatter(
            filename=OUT_PATH / f"{element}_diffusion.json",
            title=f"{element} self-diffusion",
            x_label="Temperature / K",
            y_label=(
                r"$\text{Diffusion constant} / "
                r"10^{-9}\,\mathrm{m}^{2}\,\mathrm{s}^{-1}$"
            ),
            show_line=False,
            hovertemplate=(
                "<b>Temperature: </b>%{x:.0f} K<br>"
                "<b>Diffusion constant: </b>%{y:.3f} × 10⁻⁹ m²/s"
                "<extra>%{fullData.name}</extra>"
            ),
        )
        def curves(element=element, temperatures=temperatures):
            """Return the reference and model diffusion curves for this element."""
            return {
                model_name: (
                    list(temperatures),
                    (values[element]["diffusion"] * 1e9).tolist(),
                )
                for model_name, values in results.items()
                if element in values
            }

        curves()
        filename = OUT_PATH / f"{element}_diffusion.json"
        figure = json.loads(filename.read_text())
        points = [trace for trace in figure["data"] if trace["mode"] == "markers"]
        colors = {}
        for i, trace in enumerate(points):
            color = qualitative.Plotly[i % len(qualitative.Plotly)]
            colors[trace["name"]] = color
            trace.setdefault("marker", {})["color"] = color
            trace["legendgroup"] = trace["name"]
        for trace in figure["data"]:
            if trace["mode"] == "lines" and trace["name"] in colors:
                trace["line"]["color"] = colors[trace["name"]]
        for model_name, values in results.items():
            if element not in values or values[element]["fit"] is None:
                continue
            name = "Reference" if model_name == "ref" else model_name
            valid = np.isfinite(values[element]["diffusion"]) & (
                values[element]["diffusion"] > 0
            )
            if model_name != "ref":
                valid &= values[element]["accepted"]
            valid_temperatures = np.asarray(temperatures)[valid]
            fit_temperatures = np.linspace(
                valid_temperatures.min(), valid_temperatures.max(), 100
            )
            parameters = (
                f"D<sub>0</sub> = {values[element]['D0']:.3g} m²/s, "
                f"E<sub>0</sub> = {values[element]['E0']:.3f} eV"
            )
            figure["data"].append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "x": fit_temperatures.tolist(),
                    "y": (
                        values[element]["D0"]
                        * np.exp(-values[element]["E0"] / (kB * fit_temperatures))
                        * 1e9
                    ).tolist(),
                    "line": {"color": colors[name], "dash": "dash"},
                    "name": name,
                    "legendgroup": name,
                    "showlegend": False,
                    "hovertemplate": next(
                        trace["hovertemplate"]
                        for trace in points
                        if trace["name"] == name
                    ).replace("<extra>", f"<br>{parameters}<extra>"),
                }
            )
        filename.write_text(json.dumps(figure))
        errors = {}
        for model_name in MODELS:
            if element not in results[model_name]:
                continue
            errors[model_name] = [
                float(error) if np.isfinite(error) else None
                for error in results[model_name][element]["diffusion_error"]
            ]
        filename = OUT_PATH / f"{element}_diffusion_errors.json"
        errors = merge_saved_models(errors, filename)
        filename.write_text(json.dumps(errors, allow_nan=False))
        estimates = {
            model_name: {
                "temperatures": list(temperatures),
                "diffusion": [
                    float(value) if np.isfinite(value) else None
                    for value in values[element]["diffusion"]
                ],
                "taper_sensitivity": [
                    float(value) if np.isfinite(value) else None
                    for value in values[element]["taper_sensitivity"]
                ],
                "accepted": values[element]["accepted"].tolist(),
            }
            for model_name, values in results.items()
            if model_name != "ref" and element in values
        }
        filename = OUT_PATH / f"{element}_diffusion_estimates.json"
        estimates = merge_saved_models(estimates, filename)
        filename.write_text(json.dumps(estimates, allow_nan=False))


@pytest.fixture(scope="session")
def get_log_error(diffusion_constants: dict) -> dict[str, dict[str, float | None]]:
    """
    Calculate mean absolute logarithmic diffusion ratios for each element.

    Parameters
    ----------
    diffusion_constants
        Reference and predicted diffusion coefficients by model and element.

    Returns
    -------
    dict
        Mean absolute log errors by element and model, or None for invalid results.
    """
    results = {element: {} for element in INFO["filenames"]}
    for model_name in MODELS:
        if any(
            label not in diffusion_constants[model_name]
            or not diffusion_constants[model_name][label]["accepted"].all()
            or not (diffusion_constants[model_name][label]["diffusion"] > 0).all()
            for label in INFO["filenames"]
        ):
            for element in INFO["filenames"]:
                results[element][model_name] = None
            continue
        for label in INFO["filenames"]:
            reference = diffusion_constants["ref"][label]["diffusion"]
            predicted = diffusion_constants[model_name][label]["diffusion"]
            results[label][model_name] = float(
                np.mean(np.abs(np.log(predicted / reference)))
            )
    return results


@pytest.fixture(scope="session")
@build_table(
    filename=OUT_PATH / "metal_self_diffusion_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(
    get_log_error: dict[str, dict[str, float | None]],
) -> dict:
    """
    Build the aggregate diffusion error table.

    Parameters
    ----------
    get_log_error
        Mean absolute logarithmic diffusion ratios by element and model.

    Returns
    -------
    dict
        Metric values by metric name and model.
    """
    errors = {
        "Diffusion coefficient log error": get_log_error,
    }
    return {
        metric: {
            model_name: (
                float(np.mean([values[model_name] for values in elements.values()]))
                if all(values[model_name] is not None for values in elements.values())
                else None
            )
            for model_name in MODELS
        }
        for metric, elements in errors.items()
    }


def test_metal_self_diffusion(metrics: dict, diffusion_plots: None) -> None:
    """
    Run the VACF, diffusion, error, and metric-table fixture chain.

    Parameters
    ----------
    metrics
        Metrics produced by the complete analysis fixture chain.
    diffusion_plots
        Generated diffusion plots and saved estimates.
    """
