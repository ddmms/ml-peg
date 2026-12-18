"""Utility functions to process logs and compute thermodynamic properties."""

from __future__ import annotations

import json
from pathlib import Path
from warnings import warn

from ase.io import read, write
import numpy as np
import pytest
import red

from ml_peg.analysis.utils.decorators import build_table, plot_parity
from ml_peg.analysis.utils.thermodynamics import (
    density,
    evaporation_enthalpy,
    isothermal_compressibility,
    thermal_expansion,
)
from ml_peg.analysis.utils.utils import mae, maze

try:
    from tqdm.auto import tqdm as tqdm
except ModuleNotFoundError:
    tqdm = None

PROPERTIES = {
    "density": {
        "reference": "exp_density",
        "title": "Density",
        "unit": "g/L",
    },
    "compressibility": {
        "reference": "exp_compressibility",
        "title": "Isothermal compressibility",
        "unit": "1/GPa",
    },
    "alpha": {
        "reference": "exp_alpha",
        "title": "Thermal expansion coefficient",
        "unit": "1e-3/K",
    },
    "evaporation_enthalpy": {
        "reference": "exp_evaporation_enthalpy",
        "title": "Evaporation enthalpy",
        "unit": "kJ/mol",
    },
}


def read_properties_from_log(
    fname: Path,
    property_names: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, str | None]]:
    """
    Read multiple property time series and their units from a log file.

    Parameters
    ----------
    fname
        Path to the log file.
    property_names
        Names of the properties to extract.

    Returns
    -------
    dict[str, np.ndarray]
        Property names mapped to arrays of recorded values.
    dict[str, str | None]
        Property names mapped to their units.
    """
    values = {name: [] for name in property_names}
    units = dict.fromkeys(property_names)
    last_time_ps = -np.inf

    with open(fname) as lines:
        for line in lines:
            items = line.split()
            indices = {
                item[:-1]: i for i, item in enumerate(items) if item.endswith(":")
            }

            try:
                time_ps = float(items[indices["t"] + 1])
                # we disregard duplicate timesteps. As a NaN timestep
                # can bypass this check, we need to test for that as
                # well.
                if not np.isfinite(time_ps) or time_ps <= last_time_ps:
                    continue

                row = {name: float(items[indices[name] + 1]) for name in property_names}
            except (KeyError, ValueError, IndexError):
                continue

            if not all(np.isfinite(value) for value in row.values()):
                continue

            last_time_ps = time_ps

            for name, value in row.items():
                values[name].append(value)
                i = indices[name] + 2
                if i < len(items) and not items[i].endswith(":"):
                    units[name] = items[i]

    return {name: np.asarray(v) for name, v in values.items()}, units


def detect_equilibration_time(energy, density, time_ps, block_size):
    """
    Detect equilibration time using the RED window method.

    Determines the equilibration point according to the minimum of the squared
    standard error for block-averaged energy and density
    (Clark et al., J. Chem. Theory Comput. 2025,
    doi:10.1021/acs.jctc.4c01359).

    Parameters
    ----------
    energy
        Potential energy time series.
    density
        Density time series.
    time_ps
        Simulation time, in ps, corresponding to each logged sample.
    block_size
        Number of samples in each block used for equilibration detection.

    Returns
    -------
    float
        Estimated equilibration time in ps.
    """
    energy = np.asarray(energy)
    density = np.asarray(density)
    time_ps = np.asarray(time_ps)

    n = min(len(energy), len(density), len(time_ps)) // block_size
    if n < 2:
        raise ValueError("Trajectory is too short for equilibration detection.")

    energy_block = energy[: n * block_size].reshape(n, block_size).mean(axis=1)
    density_block = density[: n * block_size].reshape(n, block_size).mean(axis=1)

    energy_cut, _, _ = red.detect_equilibration_window(energy_block, method="min_sse")
    density_cut, _, _ = red.detect_equilibration_window(density_block, method="min_sse")

    energy_ps = float(time_ps[int(energy_cut) * block_size])
    density_ps = float(time_ps[int(density_cut) * block_size])
    cut_ps = max(energy_ps, density_ps, 250.0)

    if abs(energy_ps - density_ps) > 500.0:
        warn(
            "Energy and density equilibration cutoff times differ by more than 500 ps",
            stacklevel=2,
        )

    return cut_ps


def analyse_liquid(
    log_file_liq: Path,
    log_file_gas: Path,
    temperature: float,
    pressure: float,
    n_molecules: int,
    equil_time_ps: float | None,
    block_size: int,
) -> dict[str, tuple[float, float]]:
    """
    Analyse thermodynamic properties for one liquid simulation.

    Parameters
    ----------
    log_file_liq
        Path to the NPT liquid phase production log.
    log_file_gas
        Path to the NVT gas phase production log.
    temperature
        Simulation temperature in K.
    pressure
        Simulation pressure in bar.
    n_molecules
        Number of molecules in the liquid simulation cell.
    equil_time_ps
        Discard frames after this time, or estimate if None.
    block_size
        Number of logged samples in each statistical block.

    Returns
    -------
    dict[str, tuple[float, float]]
        Mean and standard error for each thermodynamic observable.
    """
    liq_values, liq_units = read_properties_from_log(
        log_file_liq,
        ["t", "density", "volume", "Epot", "Ekin"],
    )

    gas_values, gas_units = read_properties_from_log(
        log_file_gas,
        ["t", "Epot"],
    )

    if not liq_values["t"].size:
        raise ValueError("No valid liquid-phase samples.")

    if not gas_values["Epot"].size:
        raise ValueError("No valid gas-phase samples.")

    time_series = liq_values["t"]
    density_series = liq_values["density"]
    volume_series = liq_values["volume"]
    pot_energy_series = liq_values["Epot"]
    kin_energy_series = liq_values["Ekin"]

    pot_energy_series_gas = gas_values["Epot"]

    if equil_time_ps is None:
        teq_ps = detect_equilibration_time(
            pot_energy_series, density_series, time_series, block_size=100
        )
    else:
        teq_ps = equil_time_ps

    teq = int(np.searchsorted(time_series, teq_ps))
    teq_gas = int(np.searchsorted(gas_values["t"], teq_ps))

    if teq >= len(time_series) or teq_gas >= len(gas_values["t"]):
        raise ValueError("No samples remain after equilibration.")

    return {
        "density": density(
            density_series,
            block_size=block_size,
            teq=teq,
        ),
        "evaporation_enthalpy": evaporation_enthalpy(
            pot_energy_series,
            pot_energy_series_gas,
            volume_series,
            temperature=temperature,
            pressure=pressure,
            n_molecules=n_molecules,
            block_size=block_size,
            teq=teq,
            teq_gas=teq_gas,
        ),
        "compressibility": isothermal_compressibility(
            volume_series,
            temperature=temperature,
            block_size=block_size,
            teq=teq,
        ),
        "alpha": thermal_expansion(
            pot_energy_series,
            kin_energy_series,
            volume_series,
            temperature=temperature,
            pressure=pressure,
            block_size=block_size,
            teq=teq,
        ),
    }


def get_thermodynamic_property_labels(data_path):
    """
    Get labels for thermodynamic property systems.

    Parameters
    ----------
    data_path
        Path to the thermodynamic properties input data.

    Returns
    -------
    list[str]
        Labels identifying the available thermodynamic property systems.
    """
    return sorted(
        path.stem
        for path in (data_path / "equilibrated_structures_xyz").glob("*-liq.xyz")
    )


def _system_files(model_path: Path, label: str) -> tuple[Path, Path, Path, Path]:
    """
    Return the liquid and gas XYZ and log paths for a system.

    Parameters
    ----------
    model_path
        Path to the calculation outputs for the model.
    label
        Label identifying the liquid system.

    Returns
    -------
    tuple[Path, Path, Path, Path]
        Paths to the liquid XYZ, gas XYZ, liquid log and gas log files,
        respectively.
    """
    label_gas = label.removesuffix("-liq") + "-gas"
    return (
        model_path / f"{label}.xyz",
        model_path / f"{label_gas}.xyz",
        model_path / f"{label}.log",
        model_path / f"{label_gas}.log",
    )


def analyse_thermodynamic_properties(
    *,
    models,
    info,
    calc_path,
    out_path,
    block_size,
    equil_time_ps,
):
    """
    Analyse thermodynamic properties for all selected models and systems.

    Parameters
    ----------
    models
        Models to analyse.
    info
        Shared structure information, retained for compatibility. Individual
        model results are discovered independently of it.
    calc_path
        Path to the calculation outputs.
    out_path
        Path where analysed structures and results are written.
    block_size
        Size of blocks used for statistical error estimation.
    equil_time_ps
        Discard frames after this time, or estimate if None.

    Returns
    -------
    dict[str, dict]
        Analysed thermodynamic properties, reference values, and statistical
        uncertainties for each model.

    Notes
    -----
    Models need not have results for the same set of molecules.
    For example, if model A has results for molecules [1, 2, 3]
    and model B for [2, 3, 4], the parity plots use the union
    [1, 2, 3, 4], with predictions arranged as follows:

        Model A: [a1, a2, a3, nan]
        Model B: [nan, b2, b3, b4]

    Metrics are computed independently for each model using its
    own set of molecules and corresponding reference values.
    This allows the benchmark dataset to grow or shrink dynamically.
    """
    results = {
        property_name: {
            model_name: {
                "label": [],
                "ref": [],
                "value": [],
                "stderr": [],
            }
            for model_name in models
        }
        for property_name in PROPERTIES
    }

    model_iterator = models

    if tqdm is not None:
        model_iterator = tqdm(models, desc="Models", unit="model", position=0)

    for model_name in model_iterator:
        model_path = calc_path / model_name
        labels = sorted(path.stem for path in model_path.glob("*-liq.xyz"))

        label_iterator = labels

        if tqdm is not None:
            label_iterator = tqdm(
                labels, desc=f"{model_name}", unit="system", position=1, leave=False
            )

        for label in label_iterator:
            required_files = _system_files(model_path, label)
            xyz_file, xyz_gas_file, log_file, log_file_gas = required_files
            missing = [path.name for path in required_files if not path.is_file()]
            if missing:
                warn(
                    f"Skipping {model_name}, {label}: missing {', '.join(missing)}",
                    stacklevel=2,
                )
                continue
            failed = [
                path.with_suffix(".failed")
                for path in (log_file, log_file_gas)
                if path.with_suffix(".failed").is_file()
            ]
            if failed:
                warn(
                    f"Skipping {model_name}, {label}: "
                    f"failed simulation ({', '.join(p.name for p in failed)})",
                    stacklevel=2,
                )
                continue
            try:
                atoms = read(xyz_file)
                atoms_gas = read(xyz_gas_file)
            except Exception as exc:
                warn(
                    f"Skipping {model_name}, {label}: unreadable configuration ({exc})",
                    stacklevel=2,
                )
                continue

            try:
                temperature = float(atoms.info["exp_temperature"])
                pressure = float(atoms.info["exp_pressure"])
                n_molecules = float(atoms.info["n_molecules"])

                if not np.isfinite(temperature) or temperature <= 0:
                    raise ValueError("Invalid temperature")
                if not np.isfinite(pressure):
                    raise ValueError("Invalid pressure")
                if not n_molecules.is_integer() or n_molecules <= 0:
                    raise ValueError("Invalid number of molecules")

            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                warn(
                    f"Skipping {model_name}, {label}: "
                    f"invalid or missing metadata ({exc})",
                    stacklevel=2,
                )
                continue
            try:
                calculated = analyse_liquid(
                    log_file_liq=log_file,
                    log_file_gas=log_file_gas,
                    temperature=temperature,
                    pressure=pressure,
                    n_molecules=int(n_molecules),
                    block_size=block_size,
                    equil_time_ps=equil_time_ps,
                )
            except (ValueError, IndexError, OSError) as exc:
                warn(
                    f"Skipping {model_name}, {label}: {exc}",
                    stacklevel=2,
                )
                continue

            for property_name, (value, stderr) in calculated.items():
                reference_key = PROPERTIES[property_name]["reference"]
                reference = atoms.info.get(reference_key)
                model_results = results[property_name][model_name]
                model_results["label"].append(label)
                model_results["ref"].append(
                    np.nan if reference is None else float(reference)
                )
                model_results["value"].append(value)
                model_results["stderr"].append(stderr)

            structs_dir = out_path / model_name
            structs_dir.mkdir(parents=True, exist_ok=True)
            write(structs_dir / xyz_file.name, atoms)
            write(structs_dir / xyz_gas_file.name, atoms_gas)

    return results


def _prepare_parity_data(results, property_name, models, labels=None):
    """
    Prepare reference values and model predictions for parity plots.

    Parameters
    ----------
    results
        Thermodynamic properties indexed by property and model.
    property_name
        Property to plot.
    models
        Models to include in the plot.
    labels
        Ordered list of system labels. If None, use the sorted union
        of the labels available for all models.

    Returns
    -------
    dict[str, list]
        Reference values and model predictions arranged in the same
        system order, with missing predictions filled in with NaN.
    """
    property_results = results[property_name]
    models = list(models)
    available_labels = {
        label for model in models for label in property_results[model]["label"]
    }
    if labels is None:
        labels = sorted(available_labels)
    indices = {label: i for i, label in enumerate(labels)}
    if len(indices) != len(labels) or not available_labels <= indices.keys():
        raise ValueError("Shared plot labels do not match the available systems.")

    ref = [np.nan] * len(labels)
    aligned = {"ref": ref}
    for model in models:
        pred = [np.nan] * len(labels)
        data = property_results[model]
        for label, reference, value in zip(
            data["label"], data["ref"], data["value"], strict=True
        ):
            i = indices[label]
            pred[i] = value
            if np.isfinite(reference):
                if np.isfinite(ref[i]) and not np.isclose(ref[i], reference):
                    raise ValueError(
                        f"Inconsistent reference for {property_name}, {label}: "
                        f"{ref[i]} and {reference} ({model})"
                    )
                ref[i] = reference
        aligned[model] = pred

    return aligned


def property_fixture_factory(property_name: str, info, out_path, models):
    """
    Create a parity-plot fixture for a thermodynamic property.

    Parameters
    ----------
    property_name
        Name of the thermodynamic property.
    info
        Structure information for the benchmark systems.
    out_path
        Path where the parity plot data are written.
    models
        Models included in the benchmark.

    Returns
    -------
    pytest.FixtureDef
        Pytest fixture generating parity-plot results for the property.
    """
    prop = PROPERTIES[property_name]

    @pytest.fixture(name=f"{property_name}_results")
    @plot_parity(
        filename=out_path / f"figure_{property_name}.json",
        title=prop["title"],
        x_label=f"Reference {prop['title']} / ({prop['unit']})",
        y_label=f"Predicted {prop['title']} / ({prop['unit']})",
        hoverdata=lambda: {"Labels": info["filenames"]},
    )
    def _results(thermodynamic_properties) -> dict[str, list]:
        """
        Return parity-plot results for one thermodynamic property.

        Parameters
        ----------
        thermodynamic_properties
            Analysed thermodynamic properties for all models.

        Returns
        -------
        dict[str, list]
            Reference values and predicted values for each model.
        """
        return _prepare_parity_data(
            thermodynamic_properties, property_name, models, info["filenames"]
        )

    return _results


def md_completion_rate(model_path: Path) -> float:
    """
    Calculate the percentage of successfully completed MD systems.

    A system is considered attempted if at least one phase has a
    simulation log or a failure marker. Both phases must have logs
    and neither may have a failure marker for the system to be
    considered complete.

    Parameters
    ----------
    model_path
        Directory containing the simulation outputs for one model.

    Returns
    -------
    float
        Percentage of completed systems, or NaN if none were attempted.
    """
    phases = ("liq", "gas")

    attempted = {
        path.stem.removesuffix(f"-{phase}")
        for phase in phases
        for suffix in ("log", "failed")
        for path in model_path.glob(f"*-{phase}.{suffix}")
        if path.is_file()
    }

    if not attempted:
        return np.nan

    completed = sum(
        all(
            not (model_path / f"{cas}-{phase}.failed").exists()
            and has_usable_md_row(model_path / f"{cas}-{phase}.log", phase)
            for phase in phases
        )
        for cas in attempted
    )

    return 100.0 * completed / len(attempted)


def get_metrics_factory(models, calc_path):
    """
    Create the thermodynamic properties metrics fixture.

    Parameters
    ----------
    models
        Models included in the benchmark.
    calc_path
        Directory containing the calculation outputs.

    Returns
    -------
    Callable
        Pytest fixture computing thermodynamic property metrics.
    """

    @pytest.fixture
    def get_metrics(
        thermodynamic_properties,
    ) -> dict[str, dict[str, float]]:
        """
        Compute thermodynamic benchmark metrics.

        Parameters
        ----------
        thermodynamic_properties
            Analysed thermodynamic properties.

        Returns
        -------
        dict[str, dict[str, float]]
            MAE and MAZE values for each property and model.
        """
        results = _get_metrics(models, thermodynamic_properties)

        results["stability"] = {
            model: md_completion_rate(calc_path / model) for model in models
        }

        return results

    return get_metrics


def _get_metrics(
    models,
    thermodynamic_properties,
) -> dict[str, dict[str, float]]:
    """
    Compute thermodynamic benchmark metrics.

    Parameters
    ----------
    models
        The models to get the metrics of.

    thermodynamic_properties
        Analysed thermodynamic properties.

    Returns
    -------
    dict[str, dict[str, float]]
        MAE and MAZE values for each property and model.
    """
    results = {}

    for property_name in PROPERTIES:
        for model_name in models:
            data = thermodynamic_properties[property_name][model_name]
            ref = np.asarray(data["ref"], dtype=float)
            pred = np.asarray(data["value"], dtype=float)
            stderr = np.asarray(data["stderr"], dtype=float)
            mask = np.isfinite(ref)
            if not np.any(mask):
                results.setdefault(
                    f"{property_name}_MAE",
                    {},
                )[model_name] = np.nan
                results.setdefault(
                    f"{property_name}_MAZE",
                    {},
                )[model_name] = np.nan
                continue

            results.setdefault(
                f"{property_name}_MAE",
                {},
            )[model_name] = mae(
                ref[mask],
                pred[mask],
            )

            results.setdefault(
                f"{property_name}_MAZE",
                {},
            )[model_name] = maze(
                ref[mask],
                pred[mask],
                stderr[mask],
            )

    return results


def build_table_factory(
    out_path, default_tooltips, default_thresholds, d3_model_names, default_weights=None
):
    """
    Create the thermodynamic properties metrics table fixture.

    Parameters
    ----------
    out_path
        Path where the metrics table is written.
    default_tooltips
        Tooltips for the benchmark metrics.
    default_thresholds
        Thresholds for the benchmark metrics.
    d3_model_names
        Mapping of model names including dispersion corrections.
    default_weights
        Default weights for the benchmark metrics. Metrics with zero
        weight are reported but do not contribute to the benchmark score.

    Returns
    -------
    Callable
        Pytest fixture generating the metrics table.
    """

    @pytest.fixture
    @build_table(
        filename=out_path / "thermodynamic_properties_metrics_table.json",
        metric_tooltips=default_tooltips,
        thresholds=default_thresholds,
        mlip_name_map=d3_model_names,
        weights=default_weights,
    )
    def metrics(
        get_metrics: dict[str, dict[str, float]],
    ) -> dict[str, dict[str, float]]:
        """
        Return all benchmark metrics.

        Parameters
        ----------
        get_metrics
            Thermodynamic metrics for all models.

        Returns
        -------
        dict[str, dict[str, float]]
            Metric names and values for all models.
        """
        return get_metrics

    return metrics


def get_struct_info_thermodynamic_properties(calc_path, out_path):
    """
    Get structure information for the thermodynamic properties benchmark.

    Parameters
    ----------
    calc_path
        Path to the calculation outputs.
    out_path
        Path where structure information is written.

    Returns
    -------
    dict
        Structure information for the benchmark systems.
    """
    # Build the shared metadata from the union of complete staged systems,
    # independently of which models are selected for the current analysis.
    structures = {}
    model_paths = sorted(calc_path.iterdir()) if calc_path.is_dir() else []
    for model_path in model_paths:
        if not model_path.is_dir():
            continue
        for xyz_file in sorted(model_path.glob("*-liq.xyz")):
            label = xyz_file.stem
            if label in structures:
                continue

            if not all(path.is_file() for path in _system_files(model_path, label)):
                continue

            try:
                atoms = read(xyz_file)
                structures[label] = sorted(set(atoms.get_chemical_symbols()))
            except Exception as exc:
                warn(
                    f"Skipping unreadable configuration {xyz_file}: {exc}",
                    stacklevel=2,
                )

    if not structures and not any(calc_path.glob("*/*-*.failed")):
        pytest.skip(
            f"No complete thermodynamic property results in {calc_path}.",
            allow_module_level=True,
        )

    labels = sorted(structures)
    info = {
        "filenames": labels,
        "elements": [structures[label] for label in labels],
    }

    out_path.mkdir(parents=True, exist_ok=True)
    with (out_path / "info.json").open("w", encoding="utf8") as f:
        json.dump(info, f, indent=1)

    return info


def thermodynamic_properties_factory(models, info, calc_path, out_path):
    """
    Create the thermodynamic properties analysis fixture.

    Parameters
    ----------
    models
        Models included in the benchmark.
    info
        Structure information for the benchmark systems.
    calc_path
        Path to the calculation outputs.
    out_path
        Path where analysed results are written.

    Returns
    -------
    Callable
        Pytest fixture analysing thermodynamic properties.
    """

    @pytest.fixture
    def thermodynamic_properties(
        block_size: int,
        equil_time_ps: float | None,
    ) -> dict[str, dict]:
        """
        Analyse thermodynamic properties for all systems and models.

        Parameters
        ----------
        block_size
            The size of blocks used for error estimate.
        equil_time_ps
            Discard frames after this time, or estimate if None.

        Returns
        -------
        dict[str, dict]
            Reference values, predictions, and statistical uncertainties.
        """
        return analyse_thermodynamic_properties(
            models=models,
            info=info,
            calc_path=calc_path,
            out_path=out_path,
            block_size=block_size,
            equil_time_ps=equil_time_ps,
        )

    return thermodynamic_properties


def get_property_results_factory(models):
    """
    Create a thermodynamic property result extraction function.

    Parameters
    ----------
    models
        Models included in the benchmark.

    Returns
    -------
    Callable
        Function extracting parity-plot results for a property.
    """

    def get_property_results(
        results: dict[str, dict],
        property_name: str,
    ) -> dict[str, list]:
        """
        Extract parity-plot data for one property.

        Parameters
        ----------
        results
            Thermodynamic analysis results.
        property_name
            Name of the property to extract.

        Returns
        -------
        dict[str, list]
            Reference and predicted values for each model.
        """
        return _prepare_parity_data(results, property_name, models)

    return get_property_results


def detailed_results_factory(models, out_path):
    """
    Create the detailed thermodynamic results fixture.

    Parameters
    ----------
    models
        Models included in the benchmark.
    out_path
        Path where detailed result files are written.

    Returns
    -------
    Callable
        Pytest fixture writing detailed per-CAS results.
    """

    @pytest.fixture
    def detailed_results_output(
        thermodynamic_properties,
        detailed_results,
    ):
        """
        Write detailed per-CAS thermodynamic property results.

        Parameters
        ----------
        thermodynamic_properties
            Analysed thermodynamic properties for all models.
        detailed_results
            Whether to write detailed per-CAS results.
        """
        if not detailed_results:
            return

        for model_name in models:
            results = {}

            for property_name in PROPERTIES:
                model_results = thermodynamic_properties[property_name][model_name]

                labels = model_results["label"]
                values = model_results["value"]
                errors = model_results["stderr"]

                for label, value, error in zip(labels, values, errors, strict=True):
                    cas = label.removesuffix("-liq")

                    results.setdefault(cas, {})
                    results[cas][property_name] = float(value)
                    results[cas][f"{property_name}_err"] = float(error)

            model_dir = out_path / model_name
            model_dir.mkdir(parents=True, exist_ok=True)

            with open(
                model_dir / "detailed_results.json",
                "w",
                encoding="utf8",
            ) as f:
                json.dump(results, f, indent=2)

    return detailed_results_output


def has_usable_md_row(path: Path, phase: str) -> bool:
    """
    Check whether a simulation log contains at least one valid MD sample.

    A sample is considered valid if its timestamp and all properties
    required for the corresponding phase are present and finite.

    Parameters
    ----------
    path
        Path to the simulation log file.
    phase
        Simulation phase, either 'liq' or 'gas'.

    Returns
    -------
    bool
        True if the log contains at least one valid sample, False
        otherwise, including if the log file does not exist.
    """
    if not path.is_file():
        return False

    properties = (
        ["t", "density", "volume", "Epot", "Ekin"] if phase == "liq" else ["t", "Epot"]
    )

    values, _ = read_properties_from_log(path, properties)
    return bool(values["t"].size)
