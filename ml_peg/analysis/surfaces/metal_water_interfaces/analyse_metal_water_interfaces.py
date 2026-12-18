"""Analysis of metal water interfaces benchmark."""

from __future__ import annotations

from pathlib import Path
import pickle
from warnings import warn

from ase.io import read
import pytest

from ml_peg.analysis.surfaces.copper_water_interface.density_profile import (
    compute_density_profiles,
    read_production_frames,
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
    RUN_STEPS,
    SYSTEMS,
    TRAJ_EVERY,
)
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

# Staged by the calc, one directory per system.
DATA_PATH = CALC_PATH / "references"
# Production frames of a complete run, including the one at its first step
EXPECTED_FRAMES = RUN_STEPS // TRAJ_EVERY + 1


def merge_systems(per_system: dict[str, dict]) -> dict[str, dict]:
    """
    Combine per-system curves, keeping only the systems each model completed.

    Each model is scored against its own reference (``ref_<model>``), restricted to
    the systems it completed. A model that completed none is marked failed.

    Parameters
    ----------
    per_system
        Curves for the reference and all models, keyed by system.

    Returns
    -------
    dict[str, dict]
        Curves keyed by e.g. ``"Pt111 O-H"``, plus a reference for each model.
    """
    merged = {"ref": {}}
    for system, created in per_system.items():
        ref = {f"{system} {key}": curve for key, curve in created["ref"].items()}
        merged["ref"].update(ref)
        for name in MODELS:
            if created[name] == md.FAILED:
                warn(f"{name} failed on {system}", stacklevel=2)
                continue
            merged.setdefault(name, {}).update(
                {f"{system} {key}": curve for key, curve in created[name].items()}
            )
            merged.setdefault(f"ref_{name}", {}).update(ref)
    for name in MODELS:
        merged.setdefault(name, md.FAILED)
        merged.setdefault(f"ref_{name}", merged["ref"])
    return merged


def stable_runs(per_system: dict[str, dict]) -> dict[str, float | None]:
    """
    Get the percentage of systems whose MD each model completed.

    Parameters
    ----------
    per_system
        Curves for the reference and all models, keyed by system.

    Returns
    -------
    dict[str, float | None]
        Percentage of completed runs, or None for a model never run.
    """
    results = {}
    for name in MODELS:
        if not any((CALC_PATH / system / name).exists() for system in per_system):
            results[name] = None
            continue
        done = sum(created[name] != md.FAILED for created in per_system.values())
        results[name] = 100 * done / len(per_system)
    return results


def create_density_profiles(system: str) -> dict[str, dict]:
    """
    Load the reference density profiles of a system and compute them for all models.

    Parameters
    ----------
    system
        Name of the metal surface.

    Returns
    -------
    dict[str, dict]
        O and H density profiles for the reference and all models.
    """
    data_path = DATA_PATH / system
    md.require_reference_data(data_path)
    info = read(data_path / "init.xyz").info
    with open(data_path / "density_profile_reference.pkl", "rb") as f_in:
        profiles = {"ref": pickle.load(f_in)}

    for model_name in MODELS:
        frames = read_production_frames(
            CALC_PATH / system / model_name, EXPECTED_FRAMES
        )
        profiles[model_name] = (
            compute_density_profiles(
                frames,
                surface_idx_1=info["top_layer_start"],
                surface_idx_2=info["top_layer_stop"],
            )
            if frames
            else md.FAILED
        )
    return profiles


# ----------------------+----------------------+---------------------- #
# ----------------------+-------- RDF ---------+---------------------- #
# ----------------------+----------------------+---------------------- #


@pytest.fixture
def created_rdfs() -> dict[str, dict]:
    """
    Create RDFs for all systems and models.

    Returns
    -------
    dict[str, dict]
        Dictionary of RDFs for all models, labelled by system and pair.
    """
    return merge_systems(
        {
            system: md.create_rdfs(
                MODELS,
                DATA_PATH / system,
                CALC_PATH / system,
                RDF_CURVE_PATH / system,
                expected_frames=EXPECTED_FRAMES,
            )
            for system in SYSTEMS
        }
    )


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
        ref_key=lambda m: f"ref_{m}",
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
        ref_key=lambda m: f"ref_{m}",
        xlim=[0, 0.6],
    )


# ----------------------+----------------------+---------------------- #
# ----------------------+------ Density -------+---------------------- #
# ----------------------+----------------------+---------------------- #


@pytest.fixture
def density_per_system() -> dict[str, dict]:
    """
    Create O and H density profiles for all systems and models.

    Returns
    -------
    dict[str, dict]
        Density profiles for the reference and all models, keyed by system.
    """
    return {system: create_density_profiles(system) for system in SYSTEMS}


@pytest.fixture
def created_density(density_per_system: dict[str, dict]) -> dict[str, dict]:
    """
    Merge the density profiles of all systems.

    Parameters
    ----------
    density_per_system
        Density profiles for the reference and all models, keyed by system.

    Returns
    -------
    dict[str, dict]
        Dictionary of density profiles for all models, labelled by system and element.
    """
    return merge_systems(density_per_system)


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
        ref_key=lambda m: f"ref_{m}",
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
        ref_key=lambda m: f"ref_{m}",
        xlim=[0, 35],
    )


# ----------------------+----------------------+---------------------- #
# ----------------------+------- Metrics ------+---------------------- #
# ----------------------+----------------------+---------------------- #


@pytest.fixture
@build_table(
    filename=OUT_PATH / "metal_water_interfaces_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    mlip_name_map=DISPERSION_NAME_MAP,
)
def metrics(
    mean_density_score: dict[str, float],
    mean_rdf_score: dict[str, float],
    density_per_system: dict[str, dict],
) -> dict[str, dict]:
    """
    Get all metrics.

    Parameters
    ----------
    mean_density_score
        Mean density profile score for all models.
    mean_rdf_score
        Mean RDF score for all models.
    density_per_system
        Density profiles for the reference and all models, keyed by system.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    return {
        "density_score": mean_density_score,
        "rdf_score": mean_rdf_score,
        "stable_runs": stable_runs(density_per_system),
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
        data_path=[DATA_PATH / system / "init.xyz" for system in SYSTEMS],
        out_path=OUT_PATH,
        index=0,
    )
