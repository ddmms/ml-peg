"""Analysis of metal water interfaces benchmark."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import pickle
import re
from warnings import warn

from ase.io import read
import pytest

from ml_peg.analysis.surfaces.copper_water_interface.density_profile import (
    compute_density_profiles,
)
from ml_peg.analysis.utils import aml_md_analysis as aml
from ml_peg.analysis.utils import md_water_analysis as md
from ml_peg.analysis.utils.decorators import build_table, cell_to_bar
from ml_peg.analysis.utils.utils import (
    build_dispersion_name_map,
    load_metrics_config,
    write_struct_info,
)
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.surfaces.metal_water_interfaces.calc_metal_water_interfaces import (
    EQUIL_STEPS,
    REFERENCE_FILES,
    RUN_STEPS,
    SYSTEMS,
    TRAJ_EVERY,
)
from ml_peg.calcs.utils.run_log import case_state, read_cases
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
DISPERSION_NAME_MAP = build_dispersion_name_map(MODELS)
CALC_PATH = CALCS_ROOT / "surfaces" / "metal_water_interfaces" / "outputs"
OUT_PATH = APP_ROOT / "data" / "surfaces" / "metal_water_interfaces"
RDF_CURVE_PATH = OUT_PATH / "rdf_curves"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)

# Production steps of a complete run: its first step, then every stored frame
PRODUCTION_STEPS = list(range(EQUIL_STEPS, EQUIL_STEPS + RUN_STEPS + 1, TRAJ_EVERY))

# SHA-256 prefixes of the published reference files, checked before they are read
REFERENCE_SHA256 = {
    "Ag111/init.xyz": "936d22b056e33e4369f5634f5b8697ac",
    "Ag111/init.pdb": "6252eea127f60a9eb1670c52c8d8ae37",
    "Ag111/rdf_reference.pkl": "c3cf3aad3226a6e514cdb1d51d5cf93a",
    "Ag111/density_profile_reference.pkl": "4eb510b62caa2f8ab7d4e9d4529fb96d",
    "Au111/init.xyz": "e468388f0794963d809c9942bde44cb5",
    "Au111/init.pdb": "7fc177748bd079d1f984fdae807ae599",
    "Au111/rdf_reference.pkl": "86e3f5cf043be304da51186f19ce1983",
    "Au111/density_profile_reference.pkl": "dcec31eda492f93b7fffa4b0d00b89f6",
    "Pd111/init.xyz": "6678d6107031b4efebf1c1953e4628df",
    "Pd111/init.pdb": "f1268a91ac17ab36839151dcb6702dbb",
    "Pd111/rdf_reference.pkl": "00a8fbad1dac36776b961f39f3fd08a7",
    "Pd111/density_profile_reference.pkl": "dc29a967e44b1c96c31c10fb5acf1b67",
    "Pt111/init.xyz": "56cee02f1585871fa1cba58898d843b0",
    "Pt111/init.pdb": "997b52a6ff50c72a9393b7970848ec5c",
    "Pt111/rdf_reference.pkl": "c2600aa1e5a181903719236ec801bcdc",
    "Pt111/density_profile_reference.pkl": "dff8b5091cddbaf970c27190bc86ec5f",
    "Rh111/init.xyz": "61464edfe0567eadcfdf2aac0670c034",
    "Rh111/init.pdb": "1725a747aa76f84cc4c3a22bbf7d519b",
    "Rh111/rdf_reference.pkl": "92010e47a87e45511eb9f37b091e1d5a",
    "Rh111/density_profile_reference.pkl": "a5c716b656a602738bc58d5369e9d3e5",
}

# Outcome of one model's MD on one surface. Unavailable runs cannot be judged:
# never run, running or interrupted, stale, or the calculator could not be set up.
STABLE, UNSTABLE, UNAVAILABLE = "stable", "unstable", "unavailable"
# Curves of runs that are not stable: NaN scores if unstable, blank if unavailable
NOT_SCORED = {UNSTABLE: md.FAILED, UNAVAILABLE: None}


def case_states(model: str) -> dict[str, str]:
    """
    Get the logged state of a model's calculation on each surface.

    Parameters
    ----------
    model
        Name of the model.

    Returns
    -------
    dict[str, str]
        State of each surface's run, or "missing" if none was logged.
    """
    states = dict.fromkeys(SYSTEMS, "missing")
    for run in read_cases(CALC_PATH, model).values():
        if (system := run.get("params", {}).get("system")) in states:
            states[system] = case_state(run)
    return states


def require_references(system: str) -> Path:
    """
    Check the references the mock calculation staged for a surface.

    Parameters
    ----------
    system
        Name of the metal surface.

    Returns
    -------
    Path
        Directory holding the surface's references.
    """
    data_path = CALC_PATH / system / "mock"
    if (state := case_states("mock")[system]) != "completed":
        pytest.skip(
            f"The mock calculation for {system} is {state}: run the "
            "metal_water_interfaces calculation, which stages the references"
        )
    for name in REFERENCE_FILES:
        path = data_path / name
        if not path.is_file():
            pytest.skip(f"{path} is missing: rerun the mock calculation")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not digest.startswith(REFERENCE_SHA256[f"{system}/{name}"]):
            raise ValueError(f"{path} does not match the published reference")
    return data_path


def production_steps(trajectory: Path) -> list[int]:
    """
    Get the steps of the frames in a Janus trajectory, from their comment lines.

    Parameters
    ----------
    trajectory
        Production trajectory in extended XYZ format.

    Returns
    -------
    list[int]
        Step of each frame, in file order, or empty if any frame is incomplete or
        has a position that is not a finite number.
    """
    data = trajectory.read_bytes()
    steps = [int(step) for step in re.findall(rb" step=(\d+)\s", data)]
    lines = data.split(b"\n")
    try:
        lines_per_frame = int(lines[0]) + 2
        # Every frame must be whole, so a truncated last frame cannot pass
        if len(lines) - 1 != len(steps) * lines_per_frame:
            return []
        for start in range(0, len(lines) - 1, lines_per_frame):
            for line in lines[start + 2 : start + lines_per_frame]:
                xyz = [float(x) for x in line.split()[1:4]]
                if len(xyz) != 3 or not all(map(math.isfinite, xyz)):
                    return []
    except (ValueError, IndexError):
        return []
    return steps


def run_statuses() -> dict[str, dict[str, str]]:
    """
    Classify each model's MD on each surface from its run log and outputs.

    A run is unstable only if it is logged as failed and its MD started
    (``md-failed`` exists). A run is stable if it is logged as completed, or has no
    log (results from before run logging) and no marker, and its trajectory holds
    every production step. Anything else is unavailable.

    Returns
    -------
    dict[str, dict[str, str]]
        Status of each model on each surface.
    """
    statuses = {}
    for model in MODELS:
        statuses[model] = {}
        for system, state in case_states(model).items():
            model_dir = CALC_PATH / system / model
            trajectory = model_dir / "md-traj.extxyz"
            started = (model_dir / "md-failed").exists()
            if started and state == "failed":
                status = UNSTABLE
            elif (
                not started
                and state in ("completed", "missing")
                and trajectory.is_file()
                and production_steps(trajectory) == PRODUCTION_STEPS
            ):
                status = STABLE
            else:
                status = UNAVAILABLE
            if status == UNSTABLE:
                warn(f"MD of {model} on {system} failed", stacklevel=2)
            statuses[model][system] = status
    return statuses


def merge_systems(per_system: dict[str, dict]) -> dict[str, dict | str | None]:
    """
    Combine per-surface curves, labelling each curve with its surface.

    A model with an unavailable run on any surface is left blank (None). One whose
    MD failed on any surface is marked failed, so its scores are NaN.

    Parameters
    ----------
    per_system
        Curves for the reference and all models, keyed by surface.

    Returns
    -------
    dict[str, dict | str | None]
        Curves for the reference and all models, keyed by e.g. ``"Pt111 O-H"``.
    """
    merged = {}
    for system, created in per_system.items():
        for name, curves in created.items():
            if curves is None or (name in merged and merged[name] is None):
                merged[name] = None
            elif curves == md.FAILED or merged.get(name) == md.FAILED:
                merged[name] = md.FAILED
            else:
                merged.setdefault(name, {}).update(
                    {f"{system} {key}": curve for key, curve in curves.items()}
                )
    return merged


def stable_runs(statuses: dict[str, dict[str, str]]) -> dict[str, float | None]:
    """
    Get the percentage of surfaces on which each model's MD completed.

    Parameters
    ----------
    statuses
        Status of each model on each surface.

    Returns
    -------
    dict[str, float | None]
        Percentage of stable runs, or None if any run cannot be judged.
    """
    return {
        model: None
        if UNAVAILABLE in by_system.values()
        else 100 * list(by_system.values()).count(STABLE) / len(by_system)
        for model, by_system in statuses.items()
    }


@pytest.fixture
def statuses() -> dict[str, dict[str, str]]:
    """
    Classify each model's MD on each surface.

    Returns
    -------
    dict[str, dict[str, str]]
        Status of each model on each surface.
    """
    return run_statuses()


def create_density_profiles(
    system: str, statuses: dict[str, dict[str, str]]
) -> dict[str, dict | str | None]:
    """
    Load a surface's reference density profiles and compute them for all models.

    Parameters
    ----------
    system
        Name of the metal surface.
    statuses
        Status of each model on each surface.

    Returns
    -------
    dict[str, dict | str | None]
        O and H density profiles for the reference and all models.
    """
    data_path = require_references(system)
    info = read(data_path / "init.xyz").info
    with open(data_path / "density_profile_reference.pkl", "rb") as f_in:
        profiles = {"ref": pickle.load(f_in)}

    for model_name in MODELS:
        status = statuses[model_name][system]
        profiles[model_name] = NOT_SCORED.get(status)
        if status == STABLE:
            profiles[model_name] = compute_density_profiles(
                read(CALC_PATH / system / model_name / "md-traj.extxyz", ":"),
                surface_idx_1=info["top_layer_start"],
                surface_idx_2=info["top_layer_stop"],
            )
    return profiles


def create_rdfs(
    system: str, statuses: dict[str, dict[str, str]]
) -> dict[str, dict | str | None]:
    """
    Load a surface's reference RDFs and compute them for models whose MD completed.

    Parameters
    ----------
    system
        Name of the metal surface.
    statuses
        Status of each model on each surface.

    Returns
    -------
    dict[str, dict | str | None]
        RDFs for the reference and all models.
    """
    stable = [model for model in MODELS if statuses[model][system] == STABLE]
    rdfs = md.create_rdfs(
        stable,
        require_references(system),
        CALC_PATH / system,
        RDF_CURVE_PATH / system,
        expected_frames=len(PRODUCTION_STEPS),
    )
    for model_name in MODELS:
        if (status := statuses[model_name][system]) != STABLE:
            rdfs[model_name] = NOT_SCORED[status]
    return rdfs


# ----------------------+----------------------+---------------------- #
# ----------------------+-------- RDF ---------+---------------------- #
# ----------------------+----------------------+---------------------- #


@pytest.fixture
def created_rdfs(statuses: dict[str, dict[str, str]]) -> dict[str, dict]:
    """
    Create RDFs for all systems and models.

    Parameters
    ----------
    statuses
        Status of each model on each surface.

    Returns
    -------
    dict[str, dict]
        Dictionary of RDFs for all models, labelled by system and pair.
    """
    return merge_systems({system: create_rdfs(system, statuses) for system in SYSTEMS})


@pytest.fixture
def rdf_scores(created_rdfs: dict[str, dict]) -> dict[str, list]:
    """
    Get per-pair RDF scores for all models.

    Parameters
    ----------
    created_rdfs
        Created RDFs for all models.

    Returns
    -------
    dict[str, list]
        Dictionary of per-pair RDF scores for all models.
    """
    return md.property_scores(
        created_rdfs,
        MODELS,
        errors_fn=aml.compute_all_errors,
        ref_key=lambda m: "ref",
    )


@pytest.fixture
def mean_rdf_score(rdf_scores: dict[str, list]) -> dict[str, float]:
    """
    Get Mean RDF score for all models.

    Parameters
    ----------
    rdf_scores
        Per-pair RDF scores for all models.

    Returns
    -------
    dict[str, float]
        Dictionary of Mean RDF scores for all models.
    """
    return md.mean_score(rdf_scores, MODELS)


@pytest.fixture
@cell_to_bar(
    filename=OUT_PATH / "rdf_score_bar.json",
    x_label="System and pair",
    y_label="RDF Score",
)
def build_rdf_interactive_data(
    rdf_scores: dict[str, list], created_rdfs: dict[str, dict]
) -> dict:
    """
    Build interactive data structure for RDF bar plot.

    Parameters
    ----------
    rdf_scores
        Per-pair RDF scores for all models.
    created_rdfs
        Created RDFs for all models.

    Returns
    -------
    dict
        Interactive data structure for RDF bar plot.
    """
    return md.build_bar_data(
        rdf_scores,
        created_rdfs,
        MODELS,
        metric_key="rdf_score",
        metric_label="RDF Score",
        ylabel="g(r)",
        xlabel="Distance (nm)",
        errors_fn=aml.compute_all_errors,
        ref_key=lambda m: "ref",
    )


# ----------------------+----------------------+---------------------- #
# ----------------------+------ Density -------+---------------------- #
# ----------------------+----------------------+---------------------- #


@pytest.fixture
def created_density(statuses: dict[str, dict[str, str]]) -> dict[str, dict]:
    """
    Create O and H density profiles for all systems and models.

    Parameters
    ----------
    statuses
        Status of each model on each surface.

    Returns
    -------
    dict[str, dict]
        Dictionary of density profiles for all models, labelled by system and element.
    """
    return merge_systems(
        {system: create_density_profiles(system, statuses) for system in SYSTEMS}
    )


@pytest.fixture
def density_scores(created_density: dict[str, dict]) -> dict[str, list]:
    """
    Get per-element density profile scores for all models.

    Parameters
    ----------
    created_density
        Created density profiles for all models.

    Returns
    -------
    dict[str, list]
        Dictionary of per-element density scores for all models.
    """
    return md.property_scores(
        created_density,
        MODELS,
        errors_fn=aml.compute_all_errors,
        ref_key=lambda m: "ref",
    )


@pytest.fixture
def mean_density_score(density_scores: dict[str, list]) -> dict[str, float]:
    """
    Get Mean density profile score for all models.

    Parameters
    ----------
    density_scores
        Per-element density scores for all models.

    Returns
    -------
    dict[str, float]
        Dictionary of Mean density scores for all models.
    """
    return md.mean_score(density_scores, MODELS)


@pytest.fixture
@cell_to_bar(
    filename=OUT_PATH / "density_score_bar.json",
    x_label="System and element",
    y_label="Density Score",
)
def build_density_interactive_data(
    density_scores: dict[str, list], created_density: dict[str, dict]
) -> dict:
    """
    Build interactive data structure for density profile bar plot.

    Parameters
    ----------
    density_scores
        Per-element density scores for all models.
    created_density
        Created density profiles for all models.

    Returns
    -------
    dict
        Interactive data structure for density profile bar plot.
    """
    return md.build_bar_data(
        density_scores,
        created_density,
        MODELS,
        metric_key="density_score",
        metric_label="Density Score",
        ylabel="Density",
        xlabel="z from surface (Å)",
        errors_fn=aml.compute_all_errors,
        ref_key=lambda m: "ref",
        xlim=[-2, 35],
    )


# ----------------------+----------------------+---------------------- #
# ----------------------+------- Metrics ------+---------------------- #
# ----------------------+----------------------+---------------------- #


@pytest.fixture
@build_table(
    filename=OUT_PATH / "metal_water_interfaces_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
    mlip_name_map=DISPERSION_NAME_MAP,
)
def metrics(
    mean_density_score: dict[str, float],
    mean_rdf_score: dict[str, float],
    statuses: dict[str, dict[str, str]],
) -> dict[str, dict]:
    """
    Get all metrics.

    Parameters
    ----------
    mean_density_score
        Mean density profile score for all models.
    mean_rdf_score
        Mean RDF score for all models.
    statuses
        Status of each model on each surface.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    return {
        "density_score": mean_density_score,
        "rdf_score": mean_rdf_score,
        "stable_runs": stable_runs(statuses),
    }


def test_metal_water_interfaces(
    metrics: dict[str, dict],
    build_rdf_interactive_data: dict,
    build_density_interactive_data: dict,
) -> None:
    """
    Run metal_water_interfaces tests.

    Parameters
    ----------
    metrics
        All metal_water_interfaces metrics.
    build_rdf_interactive_data
        Interactive data for RDF bar plot.
    build_density_interactive_data
        Interactive data for density profile bar plot.
    """
    # Save elemental info for element filtering (see developer guide: filter).
    write_struct_info(
        data_path=[require_references(system) / "init.xyz" for system in SYSTEMS],
        out_path=OUT_PATH,
        index=0,
    )
