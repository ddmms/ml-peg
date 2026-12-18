"""Analyse the WBM materials-discovery benchmark."""

from __future__ import annotations

from pathlib import Path
from warnings import warn

from ase import Atoms
from ase.io import iread, read
import numpy as np
import pytest
from scipy.optimize import linprog
from sklearn.metrics import f1_score, precision_score

from ml_peg.analysis.utils.decorators import build_table, plot_density_scatter
from ml_peg.analysis.utils.run_log import completed_models, reference_path
from ml_peg.analysis.utils.utils import dump_json, load_metrics_config
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.bulk_crystal.materials_discovery.prepare_inputs import N_STRUCTURES
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "bulk_crystal" / "materials_discovery" / "outputs"
OUT_PATH = APP_ROOT / "data" / "bulk_crystal" / "materials_discovery"

# Exclude larger errors from the refit, but score them in full (eV/atom).
FAILURE_PENALTY = 5.0
# Models need more than this many times as many relaxed structures as there are elements
# in them, as the energy offsets of the elements would otherwise fit their errors
MIN_STRUCTURES_PER_OFFSET = 10

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)


def load_energies(model_name: str, reference: dict[str, Atoms]) -> np.ndarray | None:
    """
    Get the energies of the structures relaxed by a model.

    Parameters
    ----------
    model_name
        Name of the model.
    reference
        Benchmark inputs by WBM ID, in sample order.

    Returns
    -------
    np.ndarray | None
        Total energy (eV) of each structure, ``nan`` where the relaxation failed, or
        ``None`` if the model was not run or its outputs are not readable or complete.
    """
    path = CALC_PATH / model_name / "structures.extxyz"
    if not path.is_file():
        return None
    try:
        energies = {}
        for atoms in iread(path, index=":"):
            mat_id = atoms.info["mat_id"]
            if mat_id in energies:
                raise ValueError(f"Duplicate structure {mat_id}")
            ref = reference[mat_id]
            if not np.array_equal(atoms.numbers, ref.numbers) or any(
                atoms.info[key] != ref.info[key]
                for key in ("dft_energy", "e_above_hull")
            ):
                raise ValueError(f"Mismatched benchmark inputs for {mat_id}")
            energies[mat_id] = atoms.get_potential_energy()
        return np.array([energies[mat_id] for mat_id in reference], dtype=float)
    # ASE raises many types of errors for truncated files, and structures are missing in
    # the outputs of earlier inputs
    except Exception as exc:
        warn(f"Skipping incomplete outputs of {model_name}: {exc!r}", stacklevel=2)
        return None


def remove_element_offsets(
    errors: np.ndarray, fractions: np.ndarray
) -> tuple[np.ndarray | None, int]:
    """
    Remove the energy offset of each element from the energy errors of a model.

    The zero of energy of each element depends on the DFT settings of the training
    data, such as the pseudopotentials, so the energies of most models are not directly
    comparable with those of the Materials Project. The offsets minimise the mean
    absolute error, as least squares would mainly fit the few structures with large
    errors.

    Parameters
    ----------
    errors
        Energy error of each structure (eV/atom), ``nan`` where the relaxation failed.
    fractions
        Atomic fraction of each element (columns) in each structure (rows).

    Returns
    -------
    tuple[np.ndarray | None, int]
        Corrected errors in eV/atom (NaN for failures) and failure count. If too
        few structures remain to fit offsets, only the failure count is known.
    """
    valid = np.isfinite(errors)
    errors = np.where(valid, errors, np.nan)
    n_failed = int((~valid).sum())
    residuals = None
    # Solve the dual of least absolute deviations. One equality per element
    # instead of per structure. Its shadow prices are the fitted offsets.
    for _ in range(2):
        design = fractions[valid]
        if len(design) <= MIN_STRUCTURES_PER_OFFSET * design.any(axis=0).sum():
            break  # Keep the first fit if too few inliers remain for a refit.
        # Bound extreme coefficients for the solver only. Score the actual errors.
        costs = errors[valid].clip(-1e10, 1e10)
        fit = linprog(
            costs, A_eq=design.T, b_eq=np.zeros(design.shape[1]), bounds=(-1, 1)
        )
        if not fit.success:
            raise RuntimeError(f"Element offset fit failed: {fit.message}")
        residuals = errors - fractions @ fit.eqlin.marginals
        outliers = np.abs(residuals) > FAILURE_PENALTY
        if not outliers.any():
            break
        valid &= ~outliers
    return residuals, n_failed


def discovery_metrics(e_hull_ref: np.ndarray, e_hull_pred: np.ndarray) -> dict:
    """
    Get the stability classification and regression metrics.

    Materials on or below the hull are stable. Failed relaxations count as
    predicted unstable and contribute FAILURE_PENALTY to the MAE.

    Parameters
    ----------
    e_hull_ref
        Reference energies above the hull (eV/atom).
    e_hull_pred
        Predicted energies above the hull (eV/atom), ``nan`` for failed relaxations.

    Returns
    -------
    dict
        F1 score and discovery acceleration factor (DAF) of the stable class, MAE
        of the energy above the hull (meV/atom) and share of failed relaxations (%).
        F1 and DAF are undefined without a usable offset fit.
    """
    failed = ~np.isfinite(e_hull_pred)
    metrics = dict.fromkeys(DEFAULT_THRESHOLDS, np.nan)
    metrics["Failed relaxations"] = float(100 * failed.mean())
    errors = np.where(failed, FAILURE_PENALTY, np.abs(e_hull_pred - e_hull_ref))
    metrics["Energy above hull MAE"] = float(1000 * errors.mean())
    if failed.all():
        return metrics
    stable_ref = e_hull_ref <= 0
    stable_pred = ~failed & (e_hull_pred <= 0)
    precision = precision_score(stable_ref, stable_pred, zero_division=np.nan)
    metrics["Stability F1"] = float(f1_score(stable_ref, stable_pred, zero_division=0))
    metrics["DAF"] = (
        float(precision / stable_ref.mean()) if stable_ref.any() else np.nan
    )
    return metrics


def evaluate_models() -> tuple[dict, dict]:
    """
    Shift each PBE hull distance by the model's energy error per atom.

    This keeps the MP hull and energy corrections fixed for every model.

    Returns
    -------
    tuple[dict, dict]
        Model scores and parity-plot samples, both keyed by model.
    """
    path = reference_path(CALC_PATH) / "structures.extxyz"
    try:
        structures = read(path, index=":")
        mat_ids = [atoms.info["mat_id"] for atoms in structures]
        reference = dict(zip(mat_ids, structures, strict=True))
        e_dft = np.array([atoms.info["dft_energy"] for atoms in structures], float)
        ref = np.array([atoms.info["e_above_hull"] for atoms in structures], float)
    except Exception as exc:
        pytest.skip(f"Cannot read {path}: {exc}. Rerun mock.")
    n_atoms = np.array([len(atoms) for atoms in structures])
    if not (len(reference) == len(n_atoms) == N_STRUCTURES and n_atoms.all()):
        pytest.skip(
            f"Expected {N_STRUCTURES} distinct structures in {path}. Rerun mock."
        )
    if e_dft.ndim != 1 or ref.ndim != 1 or not np.isfinite([e_dft, ref]).all():
        pytest.skip(f"Invalid reference energies in {path}. Rerun mock.")
    elements = [sorted(set(atoms.get_chemical_symbols())) for atoms in structures]
    dump_json({"mat_id": mat_ids, "elements": elements}, OUT_PATH / "info.json")
    counts = np.array(
        [np.bincount(atoms.numbers, minlength=119) for atoms in structures]
    )
    fractions = counts[:, counts.any(axis=0)] / n_atoms[:, None]

    scores, plots = {}, {}
    for model in completed_models(CALC_PATH, MODELS):
        energies = load_energies(model, reference)
        if energies is None:
            continue
        errors, failed = remove_element_offsets((energies - e_dft) / n_atoms, fractions)
        if errors is None:
            # An underdetermined fit is not a failure of every relaxation.
            scores[model] = {"Failed relaxations": 100 * failed / len(ref)}
            if failed == len(ref):
                scores[model]["Energy above hull MAE"] = 1000 * FAILURE_PENALTY
            continue
        pred = ref + errors
        scores[model] = discovery_metrics(ref, pred)
        plots[model] = {
            "ref": 1000 * ref,
            "pred": 1000 * pred,
            "point_meta": {"mat_id": mat_ids},
            "meta": {"failed": failed},
        }
    return scores, plots


@build_table(
    filename=OUT_PATH / "materials_discovery_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(scores: dict) -> dict[str, dict]:
    """
    Group model scores by metric for the dashboard.

    Parameters
    ----------
    scores
        Available metrics by model.

    Returns
    -------
    dict[str, dict]
        Per-model values for each metric.
    """
    return {
        name: {model: values.get(name) for model, values in scores.items()}
        for name in DEFAULT_THRESHOLDS
    }


@plot_density_scatter(
    filename=OUT_PATH / "figure_e_hull_density.json",
    title="Energy above the hull",
    x_label="PBE energy above hull (meV/atom)",
    y_label="Predicted energy above hull (meV/atom)",
    point_metadata={"mat_id": "WBM ID"},
    annotation_metadata={"failed": "Failed relaxations"},
)
def e_hull_density(plots: dict) -> dict:
    """
    Write one parity trace per model with fitted offsets.

    Parameters
    ----------
    plots
        Hull distances in meV/atom, WBM IDs and failure counts.

    Returns
    -------
    dict
        Per-model data for the density plot.
    """
    return plots


@pytest.mark.test_suite("matbench-discovery")
def test_materials_discovery() -> None:
    """Score each model and write its parity plot."""
    scores, plots = evaluate_models()
    metrics(scores)
    e_hull_density(plots)
