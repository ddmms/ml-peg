"""Analyse NaCl solution densities using the liquid-density benchmark pattern."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from warnings import warn

from ase import units
from ase.io import Trajectory, write
import numpy as np
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_scatter
from ml_peg.analysis.utils.utils import (
    build_dispersion_name_map,
    clean_info,
    get_struct_info,
    load_metrics_config,
)
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "molecular_dynamics/nacl_water_density/outputs"
OUT_PATH = APP_ROOT / "data/molecular_dynamics/nacl_water_density"
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    Path(__file__).with_name("metrics.yml")
)
D3_MODEL_NAMES = build_dispersion_name_map()
NACL_PAIRS = (4, 8, 12, 16, 20)


def get_data_dir() -> Path:
    """
    Download the benchmark inputs through ML-PEG's standard data helper.

    Returns
    -------
    Path
        Directory containing equilibrated structures and experimental references.
    """
    return (
        download_s3_data(
            filename="nacl_water_density_v1.zip",
            key="inputs/molecular_dynamics/nacl_water_density/nacl_water_density_v1.zip",
        )
        / "nacl_water_density"
    )


def compute_density(
    filename: Path, equilibration_time_ps: float
) -> tuple[float, int, float]:
    """
    Average mass divided by volume after a cutoff in actual simulation time.

    Parameters
    ----------
    filename
        Thermodynamic log written by the NaCl calculation.
    equilibration_time_ps
        Discard records at or before this time; the initial frame is excluded.

    Returns
    -------
    tuple[float, int, float]
        Mean density in g/cm^3, retained sample count and final logged time in ps.
        The mean is NaN when there are no records after the cutoff.
    """
    if equilibration_time_ps < 0:
        raise ValueError("Equilibration time must be non-negative")
    with filename.open(encoding="utf8") as stream:
        columns = stream.readline().lstrip("#").split()
    data = np.loadtxt(filename, ndmin=2)
    if data.size == 0 or data.shape[1] != len(columns):
        raise ValueError(f"Invalid thermodynamic log: {filename}")
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite thermodynamic data: {filename}")
    times = data[:, columns.index("time_ps")]
    volumes = data[:, columns.index("volume_A3")]
    masses = data[:, columns.index("mass_amu")]
    if np.any(np.diff(times) <= 0) or np.any(volumes <= 0) or np.any(masses <= 0):
        raise ValueError(f"Invalid times, masses or volumes: {filename}")
    keep = times > equilibration_time_ps
    density = (1e24 / units.mol) * masses[keep] / volumes[keep]
    return (
        float(density.mean()) if density.size else float("nan"),
        int(density.size),
        float(times[-1]),
    )


def load_reference(
    filename: Path,
    labels: list[str],
    molalities: list[float],
) -> list[float]:
    """
    Load experimental densities independently of available model outputs.

    Parameters
    ----------
    filename
        CSV with filename, molality, density, temperature, pressure and source columns.
        Rows for concentrations outside the required benchmark set are ignored.
    labels
        Required configuration names in numerical concentration order.
    molalities
        Corresponding concentrations in mol/kg water.

    Returns
    -------
    list[float]
        Densities in g/cm^3; missing or blank values are NaN.
    """
    reference = dict.fromkeys(labels, float("nan"))
    concentrations = dict(zip(labels, molalities, strict=True))
    with filename.open(newline="", encoding="utf8") as stream:
        reader = csv.DictReader(stream)
        required = {
            "filename",
            "molality_mol_per_kg",
            "density_g_cm3",
            "temperature_K",
            "pressure_bar",
            "source",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing experimental reference columns in {filename}")
        seen = set()
        for row in reader:
            label = Path(row["filename"]).stem
            if label in seen:
                raise ValueError(f"Duplicate experimental label: {label}")
            seen.add(label)
            if label not in reference:
                continue
            if not np.isclose(float(row["molality_mol_per_kg"]), concentrations[label]):
                raise ValueError(f"Experimental molality disagrees with {label}")
            if not row["density_g_cm3"].strip():
                continue
            density = float(row["density_g_cm3"])
            if not np.isfinite(density) or density <= 0:
                raise ValueError(f"Invalid experimental density for {label}")
            if not row["source"].strip():
                raise ValueError(f"An experimental source is required for {label}")
            reference[label] = density
    return [reference[label] for label in labels]


def complete_mae(reference: list[float], prediction: list[float]) -> float:
    """
    Compute MAE only when every required concentration has both values.

    Parameters
    ----------
    reference
        Experimental densities in g/cm^3.
    prediction
        Predicted mean densities in the same concentration order.

    Returns
    -------
    float
        MAE in g/cm^3, or NaN if any required result is missing or failed.
    """
    ref, pred = np.asarray(reference), np.asarray(prediction)
    if ref.shape != pred.shape or ref.size == 0:
        raise ValueError(
            "Reference and prediction arrays must be non-empty and aligned"
        )
    if not np.isfinite(ref).all() or not np.isfinite(pred).all():
        return float("nan")
    return float(np.mean(np.abs(ref - pred)))


@pytest.fixture
def info(request: pytest.FixtureRequest) -> dict:
    """
    Save ordered concentration labels and element information for the app.

    Parameters
    ----------
    request
        Pytest configuration selecting the equilibrated input directory.

    Returns
    -------
    dict
        Standard structure information in numerical concentration order.
    """
    local_dir = request.config.getoption("--nacl-analysis-input-dir")
    input_dir = (
        Path(local_dir).resolve()
        if local_dir
        else get_data_dir() / "equilibrated_structures_xyz"
    )
    all_info = get_struct_info(
        calc_path=input_dir.parent,
        model_name=input_dir.name,
        glob_pattern="conc-*.extxyz",
        sort_key=lambda path: int(path.stem.removeprefix("conc-")),
        index=0,
        info_keys=["n_water", "n_nacl_pairs", "molality_mol_per_kg"],
        write_info=False,
        write_structs=False,
        out_path=OUT_PATH,
        include_filenames=True,
    )
    clean_info(all_info)
    labels = [f"conc-{pairs}" for pairs in NACL_PAIRS]
    missing = set(labels) - set(all_info["filenames"])
    if missing:
        raise ValueError(
            f"Required starting configurations are missing: {sorted(missing)}"
        )
    indices = [all_info["filenames"].index(label) for label in labels]
    return {key: [values[i] for i in indices] for key, values in all_info.items()}


def plot_densities(
    results: dict[str, list],
    labels: list[str],
    molalities: list[float],
    filename: Path,
) -> None:
    """
    Plot experimental and predicted densities against NaCl molality.

    Parameters
    ----------
    results
        Reference and model densities in concentration order.
    labels
        Starting-configuration labels in concentration order.
    molalities
        NaCl molalities in mol/kg water.
    filename
        Output figure JSON file.
    """
    plot_scatter(
        filename=filename,
        title="Densities",
        x_label="NaCl molality / mol kg⁻¹ water",
        y_label="Density / g cm⁻³",
        show_line=True,
        hovertemplate="<b>Molality: </b>%{x:.3f} mol/kg water<br>"
        "<b>Density: </b>%{y:.4f} g/cm³<br>",
    )(lambda: {name: [molalities, values] for name, values in results.items()})()
    # The shared structure callback uses the final customdata value as its key.
    figure = json.loads(filename.read_text())
    for trace in figure["data"]:
        if trace["name"] in MODELS:
            trace["customdata"] = [[f"{trace['name']}/{label}"] for label in labels]
    filename.write_text(json.dumps(figure))


@pytest.fixture
def nacl_water_density(info: dict, request: pytest.FixtureRequest) -> dict[str, list]:
    """
    Average densities, plot them against molality and save app structures.

    Parameters
    ----------
    info
        Ordered labels, molalities and element information.
    request
        Pytest configuration selecting references, run tag and averaging cutoff.

    Returns
    -------
    dict[str, list]
        Reference and predicted densities in g/cm^3, as in liquid_densities.
    """
    labels = info["filenames"]
    molalities = info["molality_mol_per_kg"]
    local_reference = request.config.getoption("--nacl-reference-file")
    reference_file = (
        Path(local_reference).resolve()
        if local_reference
        else get_data_dir() / "reference/experimental_densities.csv"
    )
    results = {"ref": load_reference(reference_file, labels, molalities)}
    with reference_file.open(newline="", encoding="utf8") as stream:
        reference_rows = [
            row
            for row in csv.DictReader(stream)
            if Path(row["filename"]).stem in labels
        ]
    provisional = any(
        row.get("provisional", "").lower() in {"true", "1", "yes"}
        for row in reference_rows
    )
    cutoff = request.config.getoption("--nacl-equilibration-ps")
    tag = request.config.getoption("--nacl-run-tag")
    if tag != "latest" and (Path(tag).name != tag or tag in {".", ".."}):
        raise ValueError("Run tag must be a directory name")
    assets, failures, runs, end_times, sample_counts = {}, {}, {}, {}, {}
    for model_name in MODELS:
        model_dir = CALC_PATH / model_name
        candidates = sorted(
            (path for path in model_dir.glob("*") if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
        )
        run_dir = candidates[-1] if tag == "latest" and candidates else model_dir / tag
        runs[model_name] = run_dir.name
        values = []
        for i, label in enumerate(labels):
            folder = run_dir / label
            value = float("nan")
            try:
                status = json.loads((folder / "status.json").read_text())
                if status["status"] != "passed":
                    raise ValueError("Calculation did not finish successfully")
                if not np.isclose(status["molality_mol_per_kg"], molalities[i]):
                    raise ValueError("Calculation concentration differs from input")
                value, samples, end_time = compute_density(folder / "md.log", cutoff)
                if not samples:
                    raise ValueError("No samples after the equilibration cutoff")
                with Trajectory(str(folder / "trajectory.traj")) as trajectory:
                    atoms = trajectory[-1]
                    expected_frames = (
                        status["completed_steps"] // status["log_interval"]
                        + 1
                        + bool(status["completed_steps"] % status["log_interval"])
                    )
                    if len(trajectory) != expected_frames:
                        raise ValueError(
                            "Trajectory frame count differs from MD status"
                        )
                if atoms.info["md_step"] != status["completed_steps"] or not np.isclose(
                    end_time,
                    status.get(
                        "completed_time_ps",
                        status["completed_steps"] * status["timestep_fs"] / 1000,
                    ),
                ):
                    raise ValueError("Trajectory/log endpoint differs from MD status")
                structures = OUT_PATH / model_name
                structures.mkdir(parents=True, exist_ok=True)
                display_atoms = atoms.copy()
                display_atoms.wrap()
                write(structures / f"{label}.xyz", display_atoms, format="extxyz")
                key = f"{model_name}/{label}"
                assets[key] = f"/assets/molecular_dynamics/nacl_water_density/{key}.xyz"
                end_times[key] = end_time
                sample_counts[key] = samples
            except (OSError, ValueError, KeyError, IndexError) as exc:
                value = float("nan")
                failures[f"{model_name}/{label}"] = str(exc)
                warn(f"{model_name}/{label}: {exc}", stacklevel=2)
            values.append(value)
        results[model_name] = values
    plot_densities(
        results, labels, molalities, OUT_PATH / "figure_nacl_water_density.json"
    )
    smoke = any(name.startswith("smoke-") for name in runs.values())
    info.update(
        structure_assets=assets,
        failures=failures,
        calculation_runs=runs,
        reference_file=str(reference_file),
        development_data=smoke or provisional,
        smoke_test_data=smoke,
        reference_provisional=provisional,
        reference_conditions=[
            {key: row[key] for key in ("filename", "temperature_K", "pressure_bar")}
            for row in reference_rows
        ],
        equilibration_time_ps=cutoff,
        end_times_ps=end_times,
        retained_samples=sample_counts,
    )
    (OUT_PATH / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Analysed {len(labels)} concentrations; app data: {OUT_PATH}")
    return results


@pytest.fixture
def get_mae(nacl_water_density: dict[str, list]) -> dict[str, float]:
    """
    Get mean absolute density error over all required concentrations.

    Parameters
    ----------
    nacl_water_density
        Reference and predicted mean densities in concentration order.

    Returns
    -------
    dict[str, float]
        MAE in g/cm^3; incomplete model/reference arrays propagate NaN.
    """
    return {
        model: complete_mae(nacl_water_density["ref"], nacl_water_density[model])
        for model in MODELS
    }


@pytest.fixture
@build_table(
    filename=OUT_PATH / "nacl_water_density_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
    mlip_name_map=D3_MODEL_NAMES,
)
def metrics(get_mae: dict[str, float]) -> dict[str, dict]:
    """
    Get density metrics and write the standard ML-PEG table.

    Parameters
    ----------
    get_mae
        Mean absolute density errors by model.

    Returns
    -------
    dict[str, dict]
        Density metric values in the standard table schema.
    """
    return {"MAE": get_mae}


@pytest.mark.framework("mace-polar-1")
def test_nacl_water_density(metrics: dict[str, dict]) -> None:
    """
    Run NaCl density analysis.

    Parameters
    ----------
    metrics
        Mean absolute errors and generated metric table.
    """
    assert "MAE" in metrics
