"""
Analyse the nucleic-acid QM benchmark.

Interaction energies: E_int = E(complex) - sum of E(fragment), with the fragments
frozen at their geometry in the complex. Relative energies: E_rel = E(conformer) -
E(reference conformer) of the same group. The reference conformers themselves are not
scored. A point whose energies are not all available is NaN for that model.

The points, their references and the frames each needs are read from the outputs of
the mock calculation, which also record the number of points in each subset and of
fragments in each complex. If a frame is missing from them, the analysis is skipped, so
an incomplete reference calculation is never scored over fewer points. Only models
whose calculations completed are scored, and an output file that cannot be read makes
that model's subset NaN rather than stopping the analysis.

One metric per subset, the mean absolute error (kcal/mol) against the reference. The
base-phosphate and backbone subsets each have a second metric for their points whose
reference is MP2 only (MP2/aug-cc-pVDZ and MP2/CBS), so that each metric has a single
level of theory.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from warnings import warn

from ase import Atoms, units
from ase.io import read, write
import numpy as np
import pytest

from ml_peg.analysis.utils.decorators import (
    build_table,
    plot_density_scatter,
    plot_parity,
)
from ml_peg.analysis.utils.run_log import completed_models, reference_path
from ml_peg.analysis.utils.utils import (
    build_dispersion_name_map,
    count_valid,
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

# Subsets, as named in the data and output files
SUBSETS = (
    "base_stacking",
    "base_pairing",
    "phosphate_pi",
    "base_phosphate",
    "sugar_pucker",
    "backbone",
)

# Metric sets: key (used in figure and fixture names) -> subset, label in metric names
# and plot titles, and which references they take: "mp2" only points whose reference
# is MP2 without a CCSD(T) correction, "high" all others, None every point
METRIC_SETS = {
    "base_stacking": ("base_stacking", "Base stacking", None),
    "base_pairing": ("base_pairing", "Base pairing", None),
    "phosphate_pi": ("phosphate_pi", "Phosphate-pi", None),
    "base_phosphate": ("base_phosphate", "Base-phosphate", "high"),
    "base_phosphate_mp2": ("base_phosphate", "Base-phosphate (MP2)", "mp2"),
    "sugar_pucker": ("sugar_pucker", "Sugar pucker", None),
    "backbone": ("backbone", "Backbone", "high"),
    "backbone_mp2": ("backbone", "Backbone (MP2/CBS)", "mp2"),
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
        ``conformer``). Empty if the outputs do not exist or cannot be read, so that
        every point of the subset is NaN for this model.
    """
    path = CALC_PATH / model_name / f"{subset}.xyz"
    if not path.exists():
        return {}
    try:
        frames = read(path, index=":")
    except Exception as exc:
        # An empty or truncated file (e.g. from an interrupted run) must not stop
        # the analysis of the other models
        warn(f"{model_name}: cannot read {path}: {exc}", stacklevel=1)
        return {}
    points = defaultdict(dict)
    for atoms in frames:
        points[atoms.info["point_id"]][atoms.info["role"]] = atoms.info
    return dict(points)


def is_mp2_only(level: str) -> bool:
    """
    Check whether a reference is MP2 without a CCSD(T) correction.

    Parameters
    ----------
    level
        Level of theory of the reference, as recorded in the outputs.

    Returns
    -------
    bool
        True for MP2 references (e.g. "MP2/aug-cc-pVDZ", or "MP2(T,Q)" extrapolated to
        the CBS limit), False for CBS(T) and CCSD(T) references.
    """
    return level.startswith("MP2") and "+dCCSD(T)" not in level.replace(" ", "")


def read_references() -> dict[str, dict[str, dict]]:
    """
    Read the reference outputs and check that they hold every frame.

    Every frame records the number of points in its subset, and every complex its
    number of fragments, so a point, fragment or reference conformer missing from the
    mock outputs is found without the input data. Skips the analysis if any is missing
    or a file cannot be read.

    Returns
    -------
    dict[str, dict[str, dict]]
        For each subset, the info of its reference frames grouped by point and role.
    """
    references = {}
    for subset in SUBSETS:
        path = REF_PATH / f"{subset}.xyz"
        try:
            frames = read(path, index=":")
        except Exception as exc:
            pytest.skip(
                f"Cannot read {path} ({exc}). Please re-run mock calculation.",
                allow_module_level=True,
            )
        if not frames:
            pytest.skip(
                f"{path} contains no frames. Please re-run mock calculation.",
                allow_module_level=True,
            )
        points = defaultdict(dict)
        for atoms in frames:
            points[atoms.info["point_id"]][atoms.info["role"]] = atoms.info

        missing = []
        expected = {int(atoms.info["n_points"]) for atoms in frames}
        if expected != {len(points)}:
            missing.append(f"{max(expected) - len(points)} points")
        for point_id, roles in points.items():
            if "complex" in roles:
                n_fragments = int(roles["complex"]["n_fragments"])
                found = [role for role in roles if role.startswith("fragment")]
                if len(found) != n_fragments:
                    missing.append(f"fragments of {point_id}")
            elif "conformer" in roles:
                zero = roles["conformer"]["reference_conformer"]
                if "conformer" not in points.get(zero, {}):
                    missing.append(f"reference conformer {zero}")
            else:
                missing.append(f"complex or conformer of {point_id}")
        if missing:
            pytest.skip(
                f"{path} is missing {', '.join(missing[:3])}"
                f"{' and more' if len(missing) > 3 else ''}. "
                "Please re-run mock calculation.",
                allow_module_level=True,
            )
        references[subset] = dict(points)
    return references


def get_points(points_info: dict[str, dict], references: str | None) -> list[dict]:
    """
    Get the scored points of a metric set, with their reference values.

    Parameters
    ----------
    points_info
        Reference frames of the subset, grouped by point and role.
    references
        "mp2" for only the points with MP2 references, "high" for all others, or
        None for every point.

    Returns
    -------
    list[dict]
        Scored points in file order, each with ``point_id``, ``kind``, ``ref``,
        ``fragments`` (roles of the fragments, interaction energies only) and
        ``reference_conformer`` (relative energies only).
    """
    points = []
    for point_id, frames in points_info.items():
        # The reference value is stored on the complex or the conformer frame
        main = frames.get("complex") or frames["conformer"]
        reference_conformer = main.get("reference_conformer")
        # A zero conformer is needed for the other points of its group, but its
        # own relative energy is zero by definition: do not score it
        if main["kind"] == "relative" and reference_conformer == point_id:
            continue
        if references is not None and (references == "mp2") != is_mp2_only(
            main["level_of_theory"]
        ):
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


# Skips the analysis if the mock calculation is missing, did not complete, or is stale
REF_PATH = reference_path(CALC_PATH)

# Points and their hover labels, read once from the mock outputs, after checking that
# they hold every frame
REFERENCES = read_references()
POINTS = {
    key: get_points(REFERENCES[subset], references)
    for key, (subset, _, references) in METRIC_SETS.items()
}
LABELS = {
    key: [point["point_id"] for point in points] for key, points in POINTS.items()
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


def subset_energies(key: str) -> dict[str, list]:
    """
    Get reference and predicted energies of one metric set for all models.

    Parameters
    ----------
    key
        Metric set, a key of ``METRIC_SETS``.

    Returns
    -------
    dict[str, list]
        Reference energies (``ref``) and each model's predictions, in kcal/mol.
        Models whose calculations failed or were interrupted have no predictions,
        so are not scored.
    """
    points = POINTS[key]
    subset = METRIC_SETS[key][0]
    results = {"ref": [point["ref"] for point in points]} | {
        model_name: [] for model_name in MODELS
    }
    # Outputs left by a failed or interrupted run may be stale or partial
    for model_name in completed_models(CALC_PATH, MODELS):
        frames = read_subset(model_name, subset)
        results[model_name] = [predict(point, frames) for point in points]
    return results


def plot_kwargs(key: str) -> dict:
    """
    Get the arguments shared by the parity and density plots of one metric set.

    Parameters
    ----------
    key
        Metric set, a key of ``METRIC_SETS``.

    Returns
    -------
    dict
        Keyword arguments for ``plot_parity`` and ``plot_density_scatter``.
    """
    subset, label, _ = METRIC_SETS[key]
    kind = "relative" if subset in RELATIVE_SUBSETS else "interaction"
    return {
        "filename": OUT_PATH / f"figure_{key}.json",
        "title": label,
        "x_label": f"Reference {kind} energy / kcal/mol",
        "y_label": f"Predicted {kind} energy / kcal/mol",
    }


def parity_kwargs(key: str) -> dict:
    """
    Get the arguments of the parity plot of one metric set.

    Parameters
    ----------
    key
        Metric set, a key of ``METRIC_SETS``.

    Returns
    -------
    dict
        Keyword arguments for ``plot_parity``.
    """
    # The app finds the structure of a clicked point from its last hover value
    return plot_kwargs(key) | {"hoverdata": {"Point": LABELS[key]}}


def density_kwargs(key: str) -> dict:
    """
    Get the arguments of the density plot of one metric set.

    Parameters
    ----------
    key
        Metric set, a key of ``METRIC_SETS``.

    Returns
    -------
    dict
        Keyword arguments for ``plot_density_scatter``.
    """
    # The app finds the structure of a clicked point from its last hover value
    return plot_kwargs(key) | {
        "annotation_metadata": {"n_points": "Points"},
        "point_metadata": {"point": "Point"},
    }


def density_inputs(key: str, energies: dict[str, list]) -> dict[str, dict]:
    """
    Get the density plot data of one metric set.

    Parameters
    ----------
    key
        Metric set, a key of ``METRIC_SETS``.
    energies
        Reference and predicted energies, as returned by ``subset_energies``.

    Returns
    -------
    dict[str, dict]
        Energies, number of valid points and point IDs for each model. Models without
        any valid prediction are left out, so have no plot.
    """
    return {
        model_name: {
            "ref": energies["ref"],
            "pred": energies[model_name],
            "meta": {"n_points": count_valid(energies[model_name])},
            "point_meta": {"point": LABELS[key]},
        }
        for model_name in MODELS
        if count_valid(energies[model_name])
    }


def write_structures() -> None:
    """
    Write the structure of every scored point, shown in the app for a clicked point.

    Geometries are not relaxed, so are the same for every model and are written once,
    from the mock outputs: the complex for interaction energies, and the conformer for
    relative energies.
    """
    structs_path = OUT_PATH / "structures"
    structs_path.mkdir(parents=True, exist_ok=True)
    scored = {label for labels in LABELS.values() for label in labels}
    for subset in SUBSETS:
        for atoms in read(REF_PATH / f"{subset}.xyz", index=":"):
            point_id = atoms.info["point_id"]
            if point_id in scored and atoms.info["role"] in ("complex", "conformer"):
                write(
                    structs_path / f"{point_id}.xyz",
                    Atoms(atoms.symbols, positions=atoms.positions),
                )


# One fixture per metric set returns its energies. Small sets have a parity plot of all
# models, written by the decorator. Sets with hundreds of points or more, which would be
# unreadable with every model at once, have a density plot of each model instead


@pytest.fixture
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
    Get base-phosphate interaction energies with CBS(T) references.

    Returns
    -------
    dict[str, list]
        Reference and predicted energies.
    """
    return subset_energies("base_phosphate")


@pytest.fixture
@plot_parity(**parity_kwargs("base_phosphate_mp2"))
def base_phosphate_mp2_energies() -> dict[str, list]:
    """
    Get base-phosphate interaction energies with MP2/aug-cc-pVDZ references.

    Returns
    -------
    dict[str, list]
        Reference and predicted energies.
    """
    return subset_energies("base_phosphate_mp2")


@pytest.fixture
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
    Get backbone relative energies with CBS(T) references.

    Returns
    -------
    dict[str, list]
        Reference and predicted energies.
    """
    return subset_energies("backbone")


@pytest.fixture
@plot_parity(**parity_kwargs("backbone_mp2"))
def backbone_mp2_energies() -> dict[str, list]:
    """
    Get backbone relative energies with MP2/CBS references.

    Returns
    -------
    dict[str, list]
        Reference and predicted energies.
    """
    return subset_energies("backbone_mp2")


@pytest.fixture
@plot_density_scatter(**density_kwargs("base_stacking"))
def base_stacking_density(
    base_stacking_energies: dict[str, list],
) -> dict[str, dict]:
    """
    Get the density plot data of the base stacking interaction energies.

    Parameters
    ----------
    base_stacking_energies
        Reference and predicted energies.

    Returns
    -------
    dict[str, dict]
        Density plot data for each model.
    """
    return density_inputs("base_stacking", base_stacking_energies)


@pytest.fixture
@plot_density_scatter(**density_kwargs("phosphate_pi"))
def phosphate_pi_density(
    phosphate_pi_energies: dict[str, list],
) -> dict[str, dict]:
    """
    Get the density plot data of the phosphate-pi interaction energies.

    Parameters
    ----------
    phosphate_pi_energies
        Reference and predicted energies.

    Returns
    -------
    dict[str, dict]
        Density plot data for each model.
    """
    return density_inputs("phosphate_pi", phosphate_pi_energies)


@pytest.fixture
@plot_density_scatter(**density_kwargs("sugar_pucker"))
def sugar_pucker_density(
    sugar_pucker_energies: dict[str, list],
) -> dict[str, dict]:
    """
    Get the density plot data of the sugar-pucker relative energies.

    Parameters
    ----------
    sugar_pucker_energies
        Reference and predicted energies.

    Returns
    -------
    dict[str, dict]
        Density plot data for each model.
    """
    return density_inputs("sugar_pucker", sugar_pucker_energies)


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
    base_phosphate_mp2_energies: dict[str, list],
    sugar_pucker_energies: dict[str, list],
    backbone_energies: dict[str, list],
    backbone_mp2_energies: dict[str, list],
) -> dict[str, dict]:
    """
    Get the MAE of each metric set.

    Parameters
    ----------
    base_stacking_energies
        Base stacking interaction energies.
    base_pairing_energies
        Base pairing interaction energies.
    phosphate_pi_energies
        Phosphate-pi interaction energies.
    base_phosphate_energies
        Base-phosphate interaction energies with CBS(T) references.
    base_phosphate_mp2_energies
        Base-phosphate interaction energies with MP2/aug-cc-pVDZ references.
    sugar_pucker_energies
        Sugar-pucker relative energies.
    backbone_energies
        Backbone relative energies with CBS(T) references.
    backbone_mp2_energies
        Backbone relative energies with MP2/CBS references.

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
        "base_phosphate_mp2": base_phosphate_mp2_energies,
        "sugar_pucker": sugar_pucker_energies,
        "backbone": backbone_energies,
        "backbone_mp2": backbone_mp2_energies,
    }
    # Metric names must match the keys of metrics.yml and the app's column names
    return {
        f"{METRIC_SETS[key][1]} MAE": {
            model_name: mae(values["ref"], values[model_name]) for model_name in MODELS
        }
        for key, values in energies.items()
    }


def test_nucleic_acids_qm(
    metrics: dict[str, dict],
    base_stacking_density: dict[str, dict],
    phosphate_pi_density: dict[str, dict],
    sugar_pucker_density: dict[str, dict],
) -> None:
    """
    Run the nucleic-acid QM analysis.

    Parameters
    ----------
    metrics
        All benchmark metric names and dictionary of values for each model.
    base_stacking_density
        Density plot data of the base stacking energies.
    phosphate_pi_density
        Density plot data of the phosphate-pi energies.
    sugar_pucker_density
        Density plot data of the sugar-pucker energies.
    """
    write_structures()
    # Record which elements the benchmark contains, used by the app's model filter
    write_struct_info(
        data_path=sorted(REF_PATH.glob("*.xyz")),
        out_path=OUT_PATH,
    )
