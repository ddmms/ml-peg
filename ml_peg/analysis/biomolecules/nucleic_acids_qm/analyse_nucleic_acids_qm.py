"""
Analyse the nucleic-acid QM benchmark.

Interaction energies: E_int = E(complex) - sum of E(fragment), with the fragments
frozen at their geometry in the complex. Relative energies: E_rel = E(conformer) -
E(reference conformer) of the same group. The reference conformers themselves are not
scored. A point whose energies are not all available is NaN for that model.

One metric per subset: the mean absolute error (kcal/mol) against the reference.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ase import units
from ase.io import read
import numpy as np
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_parity
from ml_peg.analysis.utils.utils import (
    build_dispersion_name_map,
    load_metrics_config,
    mae,
    write_struct_info,
)
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)
DISPERSION_NAME_MAP = build_dispersion_name_map()

# Model energies are in eV, references in kcal/mol
EV_TO_KCAL = units.mol / units.kcal

CALC_PATH = CALCS_ROOT / "biomolecules" / "nucleic_acids_qm" / "outputs"
OUT_PATH = APP_ROOT / "data" / "biomolecules" / "nucleic_acids_qm"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)

# Subset name in the data and output files -> label in metric names and plot titles
SUBSETS = {
    "base_stacking": "Base stacking",
    "base_pairing": "Base pairing",
    "phosphate_pi": "Phosphate-pi",
    "base_phosphate": "Base-phosphate",
    "sugar_pucker": "Sugar pucker",
    "backbone": "Backbone",
}

# Subsets of relative (conformational) energies; the others are interaction energies
RELATIVE_SUBSETS = ("sugar_pucker", "backbone")


def read_subset(model_name: str, subset: str) -> dict[str, dict]:
    """
    Read the model energies of one subset, grouped by benchmark point.

    Parameters
    ----------
    model_name
        Model whose outputs are read.
    subset
        Subset name, as in the file name of the outputs.

    Returns
    -------
    dict[str, dict]
        For each point, its frames' info by role (``complex``, ``fragment_N`` or
        ``conformer``). Empty if the outputs do not exist.
    """
    path = CALC_PATH / model_name / f"{subset}.xyz"
    if not path.exists():
        return {}
    points = defaultdict(dict)
    for atoms in read(path, index=":"):
        points[atoms.info["point_id"]][atoms.info["role"]] = atoms.info
    return dict(points)


def get_points(subset: str) -> list[dict]:
    """
    Get the scored points of a subset, with their reference values.

    The mock calculation is always complete, so its outputs define the points.

    Parameters
    ----------
    subset
        Subset name.

    Returns
    -------
    list[dict]
        Scored points in file order, each with ``point_id``, ``kind``, ``ref``,
        ``fragments`` (roles of the fragments, interaction energies only) and
        ``reference_conformer`` (relative energies only).
    """
    points = []
    for point_id, frames in read_subset("mock", subset).items():
        # The reference value is stored on the complex or the conformer frame
        main = frames.get("complex") or frames["conformer"]
        reference_conformer = main.get("reference_conformer")
        # A zero conformer is needed for the other points of its group, but its
        # own relative energy is zero by definition: do not score it
        if main["kind"] == "relative" and reference_conformer == point_id:
            continue
        points.append(
            {
                "point_id": point_id,
                "kind": main["kind"],
                "ref": float(main["ref_kcal_mol"]),
                # Every fragment the complex needs, so that a fragment missing from
                # a model's outputs makes the point NaN instead of a wrong sum
                "fragments": sorted(role for role in frames if role.startswith("frag")),
                "reference_conformer": reference_conformer,
            }
        )
    return points


if not (CALC_PATH / "mock").exists():
    pytest.skip(
        f"{CALC_PATH / 'mock'} does not exist. Please run mock calculation.",
        allow_module_level=True,
    )

# Points and their hover labels, read once from the mock outputs
POINTS = {subset: get_points(subset) for subset in SUBSETS}
LABELS = {
    subset: [point["point_id"] for point in points] for subset, points in POINTS.items()
}


def predict(point: dict, frames: dict[str, dict]) -> float:
    """
    Get the predicted interaction or relative energy of one point.

    Parameters
    ----------
    point
        Point, as returned by ``get_points``.
    frames
        Info of every frame of the subset for one model, by point and role.

    Returns
    -------
    float
        Predicted energy in kcal/mol, or NaN if an energy is missing.
    """
    own = frames.get(point["point_id"], {})
    try:
        if point["kind"] == "interaction":
            # Complex minus all of its fragments (two, or three for two
            # base-phosphate complexes)
            energy = own["complex"]["model_energy"] - sum(
                own[role]["model_energy"] for role in point["fragments"]
            )
        else:
            # Conformer minus the zero conformer of its group
            zero = frames[point["reference_conformer"]]["conformer"]
            energy = own["conformer"]["model_energy"] - zero["model_energy"]
    except KeyError:
        # A frame is missing from the model outputs
        return np.nan
    # A failed frame has model_energy NaN, which carries through to here
    return float(energy) * EV_TO_KCAL


def subset_energies(subset: str) -> dict[str, list]:
    """
    Get reference and predicted energies of one subset for all models.

    Parameters
    ----------
    subset
        Subset name.

    Returns
    -------
    dict[str, list]
        Reference energies (``ref``) and each model's predictions, in kcal/mol.
    """
    points = POINTS[subset]
    results = {"ref": [point["ref"] for point in points]}
    for model_name in MODELS:
        frames = read_subset(model_name, subset)
        results[model_name] = [predict(point, frames) for point in points]
    return results


def parity_kwargs(subset: str) -> dict:
    """
    Get the arguments of the parity plot of one subset.

    Parameters
    ----------
    subset
        Subset name.

    Returns
    -------
    dict
        Keyword arguments for ``plot_parity``.
    """
    kind = "relative" if subset in RELATIVE_SUBSETS else "interaction"
    return {
        "filename": OUT_PATH / f"figure_{subset}.json",
        "title": SUBSETS[subset],
        "x_label": f"Reference {kind} energy / kcal/mol",
        "y_label": f"Predicted {kind} energy / kcal/mol",
        "hoverdata": {"Point": LABELS[subset]},
    }


# One fixture per subset: each returns the energies and, through the decorator,
# writes the parity plot shown in the app when the subset's column is clicked


@pytest.fixture
@plot_parity(**parity_kwargs("base_stacking"))
def base_stacking_energies() -> dict[str, list]:
    """
    Get base stacking interaction energies.

    Returns
    -------
    dict[str, list]
        Reference and predicted energies.
    """
    return subset_energies("base_stacking")


@pytest.fixture
@plot_parity(**parity_kwargs("base_pairing"))
def base_pairing_energies() -> dict[str, list]:
    """
    Get base pairing interaction energies.

    Returns
    -------
    dict[str, list]
        Reference and predicted energies.
    """
    return subset_energies("base_pairing")


@pytest.fixture
@plot_parity(**parity_kwargs("phosphate_pi"))
def phosphate_pi_energies() -> dict[str, list]:
    """
    Get phosphate-pi interaction energies.

    Returns
    -------
    dict[str, list]
        Reference and predicted energies.
    """
    return subset_energies("phosphate_pi")


@pytest.fixture
@plot_parity(**parity_kwargs("base_phosphate"))
def base_phosphate_energies() -> dict[str, list]:
    """
    Get base-phosphate interaction energies.

    Returns
    -------
    dict[str, list]
        Reference and predicted energies.
    """
    return subset_energies("base_phosphate")


@pytest.fixture
@plot_parity(**parity_kwargs("sugar_pucker"))
def sugar_pucker_energies() -> dict[str, list]:
    """
    Get sugar-pucker relative energies.

    Returns
    -------
    dict[str, list]
        Reference and predicted energies.
    """
    return subset_energies("sugar_pucker")


@pytest.fixture
@plot_parity(**parity_kwargs("backbone"))
def backbone_energies() -> dict[str, list]:
    """
    Get backbone relative energies.

    Returns
    -------
    dict[str, list]
        Reference and predicted energies.
    """
    return subset_energies("backbone")


@pytest.fixture
@build_table(
    filename=OUT_PATH / "nucleic_acids_qm_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    mlip_name_map=DISPERSION_NAME_MAP,
)
def metrics(
    base_stacking_energies: dict[str, list],
    base_pairing_energies: dict[str, list],
    phosphate_pi_energies: dict[str, list],
    base_phosphate_energies: dict[str, list],
    sugar_pucker_energies: dict[str, list],
    backbone_energies: dict[str, list],
) -> dict[str, dict]:
    """
    Get the MAE of each subset.

    Parameters
    ----------
    base_stacking_energies
        Base stacking energies.
    base_pairing_energies
        Base pairing energies.
    phosphate_pi_energies
        Phosphate-pi energies.
    base_phosphate_energies
        Base-phosphate energies.
    sugar_pucker_energies
        Sugar-pucker energies.
    backbone_energies
        Backbone energies.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    energies = {
        "base_stacking": base_stacking_energies,
        "base_pairing": base_pairing_energies,
        "phosphate_pi": phosphate_pi_energies,
        "base_phosphate": base_phosphate_energies,
        "sugar_pucker": sugar_pucker_energies,
        "backbone": backbone_energies,
    }
    # Metric names must match the keys of metrics.yml and the app's column names
    return {
        f"{SUBSETS[subset]} MAE": {
            model_name: mae(values["ref"], values[model_name]) for model_name in MODELS
        }
        for subset, values in energies.items()
    }


def test_nucleic_acids_qm(metrics: dict[str, dict]) -> None:
    """
    Run the nucleic-acid QM analysis.

    Parameters
    ----------
    metrics
        All benchmark metric names and dictionary of values for each model.
    """
    # Record which elements the benchmark contains, used by the app's model filter
    write_struct_info(
        data_path=sorted((CALC_PATH / "mock").glob("*.xyz")),
        out_path=OUT_PATH,
    )
