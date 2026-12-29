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
from ml_peg.analysis.utils.run_log import completed_models, reference_path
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
    ATM,
    AU_TO_G_CM3,
    LOG_INTERVAL,
    NACL_PAIRS,
    NUM_MD_STEPS,
    TEMPERATURE_K,
    TIMESTEP,
    read_md_log,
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
        Experimental densities in g/cm³ in the required order.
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
            if not np.isclose(float(row["temperature_K"]), TEMPERATURE_K):
                raise ValueError(f"Expected {TEMPERATURE_K} K for {label}")
            # The experimental pressure is reported to two decimal places (1.01 bar).
            if not np.isclose(float(row["pressure_bar"]), ATM / units.bar, atol=0.005):
                raise ValueError(f"Expected 1 atm for {label}")
            if not (row["density_g_cm3"] or "").strip():
                raise ValueError(f"Missing density for {label}")
            value = float(row["density_g_cm3"])
            if (
                not np.isfinite(value)
                or value <= 0
                or not (row["source"] or "").strip()
            ):
                raise ValueError(f"Invalid experimental reference for {label}")
            densities[label] = value
    if missing := expected.keys() - densities.keys():
        raise ValueError(f"Missing experimental densities for {sorted(missing)}")
    return [densities[label] for label in labels]


def compute_density(filename: Path, equilibration_time_ps: float, steps=NUM_MD_STEPS):
    """
    Average the fixed production window on the validated MD sampling grid.

    Parameters
    ----------
    filename
        Thermodynamic log with mass in amu and volume in Å³.
    equilibration_time_ps
        Exclude samples through this time in ps.
    steps
        Last step recorded for this run, including any extra sampling.

    Returns
    -------
    tuple[float, int, float]
        Mean density in g/cm³, number of retained samples and final time in ps.
    """
    if steps < NUM_MD_STEPS:
        raise ValueError("Run ends before the required 1 ns")
    lines = filename.read_text(encoding="utf8").splitlines()
    data = read_md_log(lines, steps)
    first_step = round(equilibration_time_ps * 1000 * units.fs / TIMESTEP)
    keep = (data[:, 0] > first_step) & (data[:, 0] <= NUM_MD_STEPS)
    # Use mass and volume to avoid rounding the density before averaging.
    density = AU_TO_G_CM3 * data[keep, 6] / data[keep, 5]
    return float(density.mean()), density.size, float(data[-1, 1])


def read_result(model_dir, label, molality, cutoff, tag):
    """
    Read a density and the matching 1 ns frame, including older tagged runs.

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
        steps = status["completed_steps"]
        if (
            not isinstance(steps, int)
            or status["log_interval"] != LOG_INTERVAL
            or status["timestep_fs"] != TIMESTEP / units.fs
        ):
            raise ValueError(f"Inconsistent sampling protocol for {label}")
        end = steps * TIMESTEP / (1000 * units.fs)
        if not np.isclose(status.get("completed_time_ps", end), end, rtol=0, atol=5e-7):
            raise ValueError(f"Inconsistent end time for {label}")
        log_path, traj_path = folder / "md.log", folder / "trajectory.traj"
    else:
        steps = NUM_MD_STEPS
        log_path = model_dir / f"{label}.log"
        traj_path = model_dir / f"{label}.traj"

    density, samples, time_ps = compute_density(log_path, cutoff, steps)
    with Trajectory(traj_path) as trajectory:
        expected_frames = 1 + (steps + LOG_INTERVAL - 1) // LOG_INTERVAL
        if (
            len(trajectory) != expected_frames
            or trajectory[-1].info["md_step"] != steps
        ):
            raise ValueError(f"Incomplete trajectory for {label}")
        atoms = trajectory[NUM_MD_STEPS // LOG_INTERVAL]
        if atoms.info["md_step"] != NUM_MD_STEPS:
            raise ValueError(f"Missing 1 ns structure for {label}")
        atoms.info.pop("mtk", None)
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
    pattern = "conc-*.extxyz" if local else "conc-*.traj"
    if not local or not reference:
        mock = reference_path(CALC_PATH)
        local = local or mock
        reference = reference or mock / "experimental_densities.csv"
    inputs = Path(local)
    metadata = get_struct_info(
        calc_path=inputs.parent,
        model_name=inputs.name,
        glob_pattern=pattern,
        index=0,
        info_keys=["n_water", "n_nacl_pairs", "molality_mol_per_kg"],
        include_filenames=True,
        write_info=False,
        write_structs=False,
    )
    labels = [f"conc-{n}" for n in NACL_PAIRS]
    if missing := set(labels).difference(metadata["filenames"]):
        pytest.skip(
            f"Missing NaCl inputs {sorted(missing)}. Rerun the mock calculation."
        )
    indices = [metadata["filenames"].index(label) for label in labels]
    ordered = {key: [values[i] for i in indices] for key, values in metadata.items()}
    clean_info(ordered)
    try:
        values = load_reference(Path(reference), labels, ordered["molality_mol_per_kg"])
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
        pytest.skip(
            f"Invalid NaCl reference {reference}: {exc}. "
            "Restore the experimental CSV or rerun the mock calculation."
        )
    return ordered, values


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
        Pytest request for a previous run and the fixed equilibration cutoff.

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
    # Legacy tags have their own status files, independent of later untagged runs.
    models = (
        [name for name in MODELS if (CALC_PATH / name / tag).is_dir()]
        if tag
        else completed_models(CALC_PATH, MODELS)
    )
    for model_name in models:
        model_dir = CALC_PATH / model_name
        structs_dir = OUT_PATH / model_name
        structs_dir.mkdir(parents=True, exist_ok=True)
        values = []
        for label, molality in zip(labels, x, strict=True):
            key = f"{model_name}/{label}"
            try:
                density, atoms, count, end = read_result(
                    model_dir, label, molality, cutoff, tag
                )
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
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
        calculation_runs=dict.fromkeys(models, tag),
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
    return {
        name: mae(reference, nacl_water_density[name][1])
        for name in MODELS
        if name in nacl_water_density
    }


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
