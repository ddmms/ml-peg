"""Analyse the WBM materials-discovery benchmark."""

from __future__ import annotations

from pathlib import Path
from warnings import warn

from ase import Atoms
from ase.io import read
import numpy as np
import pytest
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import f1_score, precision_score

from ml_peg.analysis.utils.decorators import build_table, plot_density_scatter
from ml_peg.analysis.utils.utils import get_struct_info, load_metrics_config
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "bulk_crystal" / "materials_discovery" / "outputs"
OUT_PATH = APP_ROOT / "data" / "bulk_crystal" / "materials_discovery"

# Energy errors above this (eV/atom) count as failures, as in Matbench Discovery
MAX_ERROR = 5.0
# Models need more than this many times as many relaxed structures as there are elements
# in them, as the energy offsets of the elements would otherwise fit their errors
MIN_STRUCTURES_PER_OFFSET = 10

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)


def load_reference() -> list[Atoms]:
    """
    Get the unrelaxed structures and PBE reference from the mock calculation outputs.

    The mock outputs hold every structure, independently of the outputs of the models.

    Returns
    -------
    list[Atoms]
        Structures, with ``mat_id``, ``dft_energy`` and ``e_above_hull`` in ``info``.
    """
    path = CALC_PATH / "mock" / "structures.extxyz"
    if not path.exists():
        pytest.skip(f"Mock calculation outputs not found: {path}")
    return read(path, index=":")


def load_energies(model_name: str, mat_ids: list[str]) -> np.ndarray | None:
    """
    Get the energies of the structures relaxed by a model.

    Parameters
    ----------
    model_name
        Name of the model.
    mat_ids
        Structures to get the energies of.

    Returns
    -------
    np.ndarray | None
        Total energy (eV) of each structure, ``nan`` where the relaxation failed, or
        ``None`` if the model was not run or its outputs are not readable or complete.
    """
    path = CALC_PATH / model_name / "structures.extxyz"
    if not path.exists():
        return None
    try:
        energies = {
            atoms.info["mat_id"]: atoms.info["mlip_energy"]
            for atoms in read(path, index=":")
        }
        return np.array([energies[mat_id] for mat_id in mat_ids])
    # ASE raises many types of errors for truncated files, and structures are missing in
    # the outputs of earlier inputs
    except Exception as exc:
        warn(f"Skipping incomplete outputs of {model_name}: {exc!r}", stacklevel=2)
        return None


def remove_element_offsets(errors: np.ndarray, fractions: np.ndarray) -> np.ndarray:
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
    np.ndarray
        Errors without the offsets (eV/atom), ``nan`` where the relaxation failed or
        the error is above ``MAX_ERROR``. All ``nan`` if there are too few structures
        left to fit the offsets.
    """
    # The fit fails for astronomical errors, which some models give
    errors = np.where(np.abs(errors) < 1e10, errors, np.nan)
    regressor = QuantileRegressor(quantile=0.5, alpha=0, fit_intercept=False)
    # The second fit leaves out the structures with errors above MAX_ERROR in the first
    for _ in range(2):
        fitted = np.isfinite(errors)
        n_elements = fractions[fitted].any(axis=0).sum()
        if fitted.sum() <= MIN_STRUCTURES_PER_OFFSET * n_elements:
            return np.full_like(errors, np.nan)
        regressor.fit(fractions[fitted], errors[fitted])
        residuals = errors - regressor.predict(fractions)
        errors[np.abs(residuals) > MAX_ERROR] = np.nan
    return errors - regressor.predict(fractions)


def discovery_metrics(e_hull_ref: np.ndarray, e_hull_pred: np.ndarray) -> dict:
    """
    Get the stability classification and regression metrics.

    Materials on or below the hull are stable. Failed relaxations count as
    predicted unstable and are left out of the MAE.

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
        All but the last are ``nan`` if every relaxation failed.
    """
    failed = np.isnan(e_hull_pred)
    metrics = dict.fromkeys(DEFAULT_THRESHOLDS, np.nan)
    metrics["Failed relaxations"] = float(100 * failed.mean())
    if failed.all():
        return metrics
    stable_ref = e_hull_ref <= 0
    stable_pred = e_hull_pred <= 0
    precision = precision_score(stable_ref, stable_pred, zero_division=np.nan)
    metrics["Stability F1"] = float(f1_score(stable_ref, stable_pred, zero_division=0))
    metrics["DAF"] = float(precision / stable_ref.mean())
    metrics["Energy above hull MAE"] = float(
        1000 * np.nanmean(np.abs(e_hull_pred - e_hull_ref))
    )
    return metrics


@pytest.fixture(scope="module")
def hull_distances() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Get the reference and predicted energies above the hull of all models run.

    The prediction shifts the PBE energy above the hull by the error of the model
    energy of the relaxed structure, so the hull and the energy corrections of the
    reference apply to both.

    Returns
    -------
    dict[str, tuple[np.ndarray, np.ndarray]]
        Reference and predicted energies above the hull (eV/atom) of each model, with
        ``nan`` where the relaxation failed.
    """
    structures = load_reference()
    mat_ids = [atoms.info["mat_id"] for atoms in structures]
    n_atoms = np.array([len(atoms) for atoms in structures])
    e_dft = np.array([atoms.info["dft_energy"] for atoms in structures])
    e_hull_ref = np.array([atoms.info["e_above_hull"] for atoms in structures])
    counts = np.array(
        [np.bincount(atoms.numbers, minlength=119) for atoms in structures]
    )
    fractions = counts[:, counts.any(axis=0)] / n_atoms[:, None]

    results = {}
    for model in MODELS:
        if (e_model := load_energies(model, mat_ids)) is None:
            continue
        errors = remove_element_offsets((e_model - e_dft) / n_atoms, fractions)
        results[model] = e_hull_ref, e_hull_ref + errors
    return results


@pytest.fixture
@build_table(
    filename=OUT_PATH / "materials_discovery_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(
    hull_distances: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, dict]:
    """
    Get all materials-discovery metrics.

    Parameters
    ----------
    hull_distances
        Reference and predicted energies above the hull of each model.

    Returns
    -------
    dict[str, dict]
        Metric values of each model, by metric name.
    """
    model_metrics = {
        model: discovery_metrics(*values) for model, values in hull_distances.items()
    }
    return {
        name: {model: values[name] for model, values in model_metrics.items()}
        for name in DEFAULT_THRESHOLDS
    }


@pytest.fixture
@plot_density_scatter(
    filename=OUT_PATH / "figure_e_hull_density.json",
    title="Energy above the hull",
    x_label="PBE energy above hull (meV/atom)",
    y_label="Predicted energy above hull (meV/atom)",
)
def e_hull_density(
    hull_distances: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, dict]:
    """
    Get the density-scatter inputs for the energy above the hull.

    Parameters
    ----------
    hull_distances
        Reference and predicted energies above the hull of each model.

    Returns
    -------
    dict[str, dict]
        Reference and predicted values (meV/atom) of each model. The plot drops
        failed relaxations.
    """
    return {
        model: {"ref": 1000 * ref, "pred": 1000 * pred}
        for model, (ref, pred) in hull_distances.items()
    }


def test_materials_discovery(
    metrics: dict[str, dict], e_hull_density: dict[str, dict]
) -> None:
    """
    Run the materials-discovery analysis.

    Parameters
    ----------
    metrics
        All metric names and values for all models.
    e_hull_density
        Density scatter of the energy above the hull (side effect only).
    """
    get_struct_info(
        calc_path=CALC_PATH,
        glob_pattern="structures.extxyz",
        info_keys=["mat_id"],
        write_structs=False,
        out_path=OUT_PATH,
    )
