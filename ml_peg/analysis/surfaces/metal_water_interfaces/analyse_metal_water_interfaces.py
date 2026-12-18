"""Analysis of metal water interfaces benchmark."""

from __future__ import annotations

import hashlib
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
    REFERENCE_FILES,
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

# SHA-256 prefixes of the published reference pickles, checked before unpickling
REFERENCE_SHA256 = {
    "Ag111/rdf_reference.pkl": "c3cf3aad3226a6e514cdb1d51d5cf93a",
    "Ag111/density_profile_reference.pkl": "4eb510b62caa2f8ab7d4e9d4529fb96d",
    "Au111/rdf_reference.pkl": "86e3f5cf043be304da51186f19ce1983",
    "Au111/density_profile_reference.pkl": "dcec31eda492f93b7fffa4b0d00b89f6",
    "Pd111/rdf_reference.pkl": "00a8fbad1dac36776b961f39f3fd08a7",
    "Pd111/density_profile_reference.pkl": "dc29a967e44b1c96c31c10fb5acf1b67",
    "Pt111/rdf_reference.pkl": "c2600aa1e5a181903719236ec801bcdc",
    "Pt111/density_profile_reference.pkl": "dff8b5091cddbaf970c27190bc86ec5f",
    "Rh111/rdf_reference.pkl": "92010e47a87e45511eb9f37b091e1d5a",
    "Rh111/density_profile_reference.pkl": "a5c716b656a602738bc58d5369e9d3e5",
}


def require_references(system: str) -> Path:
    """
    Check a system's staged references, skipping if any is missing.

    Parameters
    ----------
    system
        Name of the metal surface.

    Returns
    -------
    Path
        Directory holding the system's references.
    """
    data_path = DATA_PATH / system
    for name in REFERENCE_FILES:
        path = data_path / name
        if not path.is_file():
            pytest.skip(
                f"{path} is missing: run the metal_water_interfaces calculation, "
                "which stages the references"
            )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not digest.startswith(REFERENCE_SHA256.get(f"{system}/{name}", "")):
            raise ValueError(f"{path} does not match the published reference")
    return data_path


def merge_systems(per_system: dict[str, dict]) -> dict[str, dict]:
    """
    Combine per-system curves, labelling each curve with its system.

    A model that failed on any system is marked failed, so its scores are NaN.

    Parameters
    ----------
    per_system
        Curves for the reference and all models, keyed by system.

    Returns
    -------
    dict[str, dict]
        Curves for the reference and all models, keyed by e.g. ``"Pt111 O-H"``.
    """
    merged = {}
    for system, created in per_system.items():
        for name, curves in created.items():
            if curves == md.FAILED:
                warn(f"{name} failed on {system}", stacklevel=2)
            if curves == md.FAILED or merged.get(name) == md.FAILED:
                merged[name] = md.FAILED
            else:
                merged.setdefault(name, {}).update(
                    {f"{system} {key}": curve for key, curve in curves.items()}
                )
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
    data_path = require_references(system)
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
                require_references(system),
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
