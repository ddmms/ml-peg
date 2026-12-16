"""Analyse aqueous NaCl density as a function of molality."""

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
    mae,
)
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.molecular_dynamics.nacl_water_density.calc_nacl_water_density import (
    LOG_INTERVAL,
    NACL_PAIRS,
    NUM_MD_STEPS,
    TIMESTEP,
    get_data_dir,
)
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
D3_MODEL_NAMES = build_dispersion_name_map()
CALC_PATH = CALCS_ROOT / "molecular_dynamics" / "nacl_water_density" / "outputs"
OUT_PATH = APP_ROOT / "data" / "molecular_dynamics" / "nacl_water_density"
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    Path(__file__).with_name("metrics.yml")
)


def load_reference(filename: Path, labels: list[str], molalities: list[float]):
    """
    Align experimental densities with the five input structures.

    Parameters
    ----------
    filename
        CSV from the input archive.
    labels
        Input filenames without extensions.
    molalities
        Expected molalities in mol/kg water.

    Returns
    -------
    list[float]
        Experimental densities in g/cm³, with NaN for missing measurements.
    """
    expected = dict(zip(labels, molalities, strict=True))
    densities = {}
    with filename.open(newline="", encoding="utf8") as stream:
        rows = csv.DictReader(stream)
        if not {"temperature_K", "pressure_bar"}.issubset(rows.fieldnames or ()):
            raise ValueError("Missing reference temperature or pressure")
        for row in rows:
            label = Path(row["filename"]).stem
            if label not in expected:
                continue
            if label in densities:
                raise ValueError(f"Duplicate experimental label: {label}")
            if not np.isclose(float(row["molality_mol_per_kg"]), expected[label]):
                raise ValueError(f"Experimental molality disagrees with {label}")
            if not row["density_g_cm3"].strip():
                densities[label] = np.nan
                continue
            value = float(row["density_g_cm3"])
            if not np.isfinite(value) or value <= 0 or not row["source"].strip():
                raise ValueError(f"Invalid experimental reference for {label}")
            densities[label] = value
    return [densities.get(label, np.nan) for label in labels]


def compute_density(filename: Path, equilibration_time_ps: float):
    """
    Average instantaneous densities strictly after the equilibration time.

    Parameters
    ----------
    filename
        Thermodynamic log with mass in amu and volume in Å³.
    equilibration_time_ps
        Exclude samples through this time in ps.

    Returns
    -------
    tuple[float, int, float]
        Mean density in g/cm³, number of retained samples and final time in ps.
    """
    if not np.isfinite(equilibration_time_ps) or equilibration_time_ps < 0:
        raise ValueError("Equilibration time must be non-negative")
    # Use mass and volume to avoid rounding the density before averaging.
    with filename.open(encoding="utf8") as stream:
        columns = stream.readline().lstrip("#").split()
        usecols = [columns.index(k) for k in ("time_ps", "mass_amu", "volume_A3")]
        data = np.loadtxt(stream, usecols=usecols, ndmin=2)
    times, masses, volumes = data.T
    if not data.size or not np.isfinite(data).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f"Invalid thermodynamic log: {filename}")
    if np.any(volumes <= 0) or np.any(masses <= 0):
        raise ValueError(f"Invalid mass or volume in {filename}")
    keep = times > equilibration_time_ps
    density = (1e24 / units.mol) * masses[keep] / volumes[keep]
    mean = float(density.mean()) if density.size else np.nan
    return mean, density.size, float(times[-1])


def read_result(model_dir, label, molality, cutoff, tag):
    """
    Read a density and the matching final frame, including older tagged runs.

    Parameters
    ----------
    model_dir
        Directory containing the model's results.
    label
        Concentration filename stem.
    molality
        Expected NaCl molality.
    cutoff
        Equilibration time in ps.
    tag
        Optional directory of a previously completed wall-time-limited run.

    Returns
    -------
    tuple
        Density, final structure, sample count and end time in ps.
    """
    if tag:
        # Original runs stopped between logging intervals and saved the endpoint.
        folder = model_dir / tag / label
        status = json.loads((folder / "status.json").read_text())
        if status["status"] != "passed" or not np.isclose(
            status["molality_mol_per_kg"], molality
        ):
            raise ValueError(f"Failed or mismatched calculation for {label}")
        steps, interval = status["completed_steps"], status["log_interval"]
        end = status.get("completed_time_ps", steps * status["timestep_fs"] / 1000)
        log_path, traj_path = folder / "md.log", folder / "trajectory.traj"
    else:
        steps, interval = NUM_MD_STEPS, LOG_INTERVAL
        end = steps * TIMESTEP / (1000 * units.fs)
        log_path = model_dir / f"{label}.log"
        traj_path = model_dir / f"{label}.traj"

    density, samples, time_ps = compute_density(log_path, cutoff)
    if not samples or not np.isclose(time_ps, end):
        raise ValueError(f"Missing production samples or inconsistent time for {label}")
    with Trajectory(traj_path) as trajectory:
        atoms = trajectory[-1]
        expected_frames = 1 + (steps + interval - 1) // interval
        if len(trajectory) != expected_frames or atoms.info["md_step"] != steps:
            raise ValueError(f"Incomplete trajectory for {label}")
    return density, atoms.copy(), samples, time_ps


@pytest.fixture
def info(request):
    """
    Read the structures and references once, independently of model outputs.

    Parameters
    ----------
    request
        Pytest request for optional local inputs.

    Returns
    -------
    tuple
        Ordered structure metadata and experimental densities.
    """
    local = request.config.getoption("--nacl-analysis-input-dir")
    reference = request.config.getoption("--nacl-reference-file")
    if not local or not reference:
        data = get_data_dir()
        local = local or data / "equilibrated_structures_xyz"
        reference = reference or data / "reference/experimental_densities.csv"
    inputs = Path(local)
    metadata = get_struct_info(
        calc_path=inputs.parent,
        model_name=inputs.name,
        glob_pattern="conc-*.extxyz",
        index=0,
        info_keys=["n_water", "n_nacl_pairs", "molality_mol_per_kg"],
        include_filenames=True,
        write_info=False,
        write_structs=False,
    )
    labels = [f"conc-{n}" for n in NACL_PAIRS]
    if missing := set(labels).difference(metadata["filenames"]):
        raise ValueError(f"Missing NaCl input structures: {sorted(missing)}")
    indices = [metadata["filenames"].index(label) for label in labels]
    ordered = {key: [values[i] for i in indices] for key, values in metadata.items()}
    clean_info(ordered)
    return ordered, load_reference(
        Path(reference), labels, ordered["molality_mol_per_kg"]
    )


@pytest.fixture
@plot_scatter(
    filename=OUT_PATH / "figure_nacl_water_density.json",
    title="Densities",
    x_label="NaCl molality / mol kg⁻¹ water",
    y_label="Density / g cm⁻³",
    show_line=True,
    hovertemplate="<b>Molality: </b>%{x:.3f} mol/kg water<br>"
    "<b>Density: </b>%{y:.4f} g/cm³<br>",
)
def nacl_water_density(info, request):
    """
    Collect density curves and export each model's final structures.

    Parameters
    ----------
    info
        Structure metadata and experimental densities.
    request
        Pytest request for a previous run and the equilibration cutoff.

    Returns
    -------
    dict
        Molalities and densities for the reference and each model.
    """
    metadata, reference = info
    labels, x = metadata["filenames"], metadata["molality_mol_per_kg"]
    results = {"ref": [x, reference]}
    cutoff = request.config.getoption("--nacl-equilibration-ps")
    tag = request.config.getoption("--nacl-run-tag")
    if tag and (Path(tag).name != tag or tag in {".", "..", "run_log"}):
        raise ValueError("Expected a single run directory name")

    failures, end_times, samples = {}, {}, {}
    for model_name in MODELS:
        model_dir = CALC_PATH / model_name
        if not (model_dir / (tag or "")).is_dir():
            results[model_name] = [x, [np.nan] * len(x)]
            continue
        structs_dir = OUT_PATH / model_name
        structs_dir.mkdir(parents=True, exist_ok=True)
        values = []
        for label, molality in zip(labels, x, strict=True):
            key = f"{model_name}/{label}"
            try:
                density, atoms, count, end = read_result(
                    model_dir, label, molality, cutoff, tag
                )
            except (OSError, ValueError, KeyError, IndexError) as exc:
                failures[key] = type(exc).__name__
                warn(f"{key}: {exc}", stacklevel=2)
                values.append(np.nan)
                continue
            values.append(density)
            end_times[key], samples[key] = end, count
            atoms.wrap()
            for field in ("source_trajectory", "source_topology", "source_cell_file"):
                if field in atoms.info:
                    atoms.info[field] = Path(atoms.info[field]).name
            write(structs_dir / f"{label}.xyz", atoms)
        results[model_name] = [x, values]

    if not end_times:
        pytest.skip("No valid NaCl results. For tagged runs specify --nacl-run-tag.")
    metadata.update(
        failures=failures,
        calculation_runs=dict.fromkeys(MODELS, tag),
        equilibration_time_ps=cutoff,
        end_times_ps=end_times,
        retained_samples=samples,
    )
    (OUT_PATH / "info.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return results


@pytest.fixture
def get_mae(nacl_water_density):
    """
    Compute MAE across all five required concentrations.

    Parameters
    ----------
    nacl_water_density
        Reference and model density curves.

    Returns
    -------
    dict
        Mean absolute density error per model in g/cm³.
    """
    reference = nacl_water_density["ref"][1]
    if not np.isfinite(reference).all():
        return dict.fromkeys(MODELS, np.nan)
    return {name: mae(reference, nacl_water_density[name][1]) for name in MODELS}


@pytest.fixture
@build_table(
    filename=OUT_PATH / "nacl_water_density_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    mlip_name_map=D3_MODEL_NAMES,
)
def metrics(get_mae):
    """
    Get density metrics.

    Parameters
    ----------
    get_mae
        Mean absolute errors by model.

    Returns
    -------
    dict
        Metrics for the standard ML-PEG table.
    """
    return {"MAE": get_mae}


def test_nacl_water_density(metrics):
    """
    Run NaCl density analysis.

    Parameters
    ----------
    metrics
        Density metrics for all models.
    """
    assert "MAE" in metrics
