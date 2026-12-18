"""Analyse the WBM materials-discovery benchmark."""

from __future__ import annotations

from pathlib import Path
import warnings
from warnings import warn

from ase import Atoms
from ase.io import iread, read
from ase.utils import atoms_to_spglib_cell
import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor
import pytest
from scipy.optimize import linprog
from sklearn.metrics import f1_score, precision_score
import spglib

from ml_peg.analysis.utils.decorators import build_table, plot_density_scatter
from ml_peg.analysis.utils.run_log import completed_models, reference_path
from ml_peg.analysis.utils.utils import dump_json, load_metrics_config
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.bulk_crystal.materials_discovery.prepare_inputs import (
    N_STRUCTURES,
    RELAXED_ARCHIVE_NAME,
)
from ml_peg.calcs.utils.utils import download_s3_data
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

SYMPREC = 1e-2  # Å
# Normalised RMSD at and beyond which a structure scores 0 in the RMSD AUC
RMSD_CUTOFF = 0.05
# Atomic positions are compared without rescaling the cells, as in Matbench Discovery
MATCHER = StructureMatcher(stol=1.0, scale=False)
# Cells whose reduced lattice lengths differ from PBE by more than this factor are far
# beyond the matcher's length tolerance (ltol = 0.2), and blown-up, collapsed or
# squashed cells crash it
MAX_LENGTH_RATIO = 2

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)


def load_outputs(model_name: str, reference: dict[str, Atoms]) -> list[Atoms] | None:
    """
    Get the structures relaxed by a model.

    Parameters
    ----------
    model_name
        Name of the model.
    reference
        Benchmark inputs by WBM ID, in sample order.

    Returns
    -------
    list[Atoms] | None
        Relaxed structures in sample order, with a total energy (eV) that is ``nan``
        where the relaxation failed, or ``None`` if the model was not run or its outputs
        are not readable or complete.
    """
    path = CALC_PATH / model_name / "structures.extxyz"
    if not path.is_file():
        return None
    try:
        outputs = {}
        for atoms in iread(path, index=":"):
            mat_id = atoms.info["mat_id"]
            if mat_id in outputs:
                raise ValueError(f"Duplicate structure {mat_id}")
            ref = reference[mat_id]
            if not np.array_equal(atoms.numbers, ref.numbers) or any(
                atoms.info[key] != ref.info[key]
                for key in ("dft_energy", "e_above_hull")
            ):
                raise ValueError(f"Mismatched benchmark inputs for {mat_id}")
            atoms.get_potential_energy()  # Outputs without an energy are incomplete
            outputs[mat_id] = atoms
        return [outputs[mat_id] for mat_id in reference]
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
    metrics = dict.fromkeys(("Stability F1", "DAF"), np.nan)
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


def load_relaxed_reference(structures: list[Atoms]) -> list[Atoms]:
    """
    Download the PBE(+U) relaxed structures.

    Parameters
    ----------
    structures
        Unrelaxed benchmark structures, in sample order.

    Returns
    -------
    list[Atoms]
        Relaxed structures, in sample order.

    Raises
    ------
    ValueError
        If the archive holds other structures, compositions or another order than
        the sample.
    """
    path = download_s3_data(
        key=f"inputs/bulk_crystal/materials_discovery/{RELAXED_ARCHIVE_NAME}.zip",
        filename=f"{RELAXED_ARCHIVE_NAME}.zip",
    )
    relaxed = read(path / RELAXED_ARCHIVE_NAME / "relaxed.extxyz", index=":")
    if len(relaxed) != len(structures) or any(
        ref.info["mat_id"] != atoms.info["mat_id"]
        or not np.array_equal(np.sort(ref.numbers), np.sort(atoms.numbers))
        for ref, atoms in zip(relaxed, structures, strict=False)
    ):
        raise ValueError("The relaxed structures do not match the benchmark sample")
    return relaxed


def symmetry(atoms: Atoms) -> tuple[int, int]:
    """
    Get the space group and number of symmetry operations of a structure.

    Parameters
    ----------
    atoms
        Structure.

    Returns
    -------
    tuple[int, int]
        Space group number and number of symmetry operations at ``SYMPREC``, or
        ``(0, 0)`` if spglib fails (returning ``None`` or raising, depending on
        ``spglib.error.OLD_ERROR_HANDLING``).
    """
    try:
        with warnings.catch_warnings():
            # Deprecation of returning None on failure, handled with the exception
            warnings.simplefilter("ignore", DeprecationWarning)
            dataset = spglib.get_symmetry_dataset(
                atoms_to_spglib_cell(atoms), symprec=SYMPREC
            )
    except spglib.SpglibError:
        return 0, 0
    return (0, 0) if dataset is None else (dataset.number, len(dataset.rotations))


def comparable_lattices(pred: Atoms, ref: Atoms) -> bool:
    """
    Check whether two lattices are close enough to compare.

    Parameters
    ----------
    pred
        Structure relaxed by the model.
    ref
        PBE(+U) relaxed structure.

    Returns
    -------
    bool
        Whether the Minkowski-reduced lattice lengths agree within a factor of
        ``MAX_LENGTH_RATIO``.
    """
    # Reduced lattice vectors come sorted by length
    ratios = np.divide(
        *(atoms.cell.minkowski_reduce()[0].lengths() for atoms in (pred, ref))
    )
    return bool(np.all((1 / MAX_LENGTH_RATIO < ratios) & (ratios < MAX_LENGTH_RATIO)))


def structure_rmsd(pred: Atoms, ref: Atoms) -> float:
    """
    Get the RMSD of the atomic positions of a relaxed structure from the PBE(+U) one.

    Parameters
    ----------
    pred
        Structure relaxed by the model.
    ref
        PBE(+U) relaxed structure.

    Returns
    -------
    float
        RMSD normalised by ``(V / n) ** (1 / 3)``, or ``nan`` if the structures do
        not match.
    """
    rms = MATCHER.get_rms_dist(
        AseAtomsAdaptor.get_structure(pred), AseAtomsAdaptor.get_structure(ref)
    )
    return np.nan if rms is None else float(rms[0])


def geo_opt_metrics(
    rmsd: np.ndarray, sym_pred: np.ndarray, sym_ref: np.ndarray
) -> dict[str, float]:
    """
    Get the RMSD AUC and the changes of symmetry.

    Parameters
    ----------
    rmsd
        Normalised RMSD of each structure, ``nan`` if unmatched or failed.
    sym_pred
        Space group and number of symmetry operations of each relaxed structure, with
        space group 0 if unknown or failed.
    sym_ref
        The same for each PBE(+U) relaxed structure.

    Returns
    -------
    dict[str, float]
        RMSD AUC over all structures, where unmatched structures and failed
        relaxations score 0, and the percentages of structures whose space group is
        unchanged, or changed with fewer or more symmetry operations, out of those
        whose PBE(+U) symmetry is known. Failed relaxations and structures whose
        symmetry is unknown are in none of these three.
    """
    known = sym_ref[:, 0] > 0
    (spg_pred, n_ops_pred), (spg_ref, n_ops_ref) = sym_pred[known].T, sym_ref[known].T
    changed = (spg_pred > 0) & (spg_pred != spg_ref)
    return {
        "RMSD AUC": float(np.nan_to_num(np.clip(1 - rmsd / RMSD_CUTOFF, 0, 1)).mean()),
        "Symmetry match": float(100 * np.mean(spg_pred == spg_ref)),
        "Symmetry decrease": float(100 * np.mean(changed & (n_ops_pred < n_ops_ref))),
        "Symmetry increase": float(100 * np.mean(changed & (n_ops_pred > n_ops_ref))),
    }


def evaluate_models() -> tuple[dict, dict, dict]:
    """
    Score the energies and structures of each model's relaxations.

    Each PBE hull distance is shifted by the model's energy error per atom, which keeps
    the MP hull and energy corrections fixed for every model, and each relaxed
    structure is compared with the PBE(+U) one.

    Returns
    -------
    tuple[dict, dict, dict]
        Model scores and samples of the hull-distance and volume parity plots, all
        keyed by model.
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
    relaxed = load_relaxed_reference(structures)
    sym_ref = np.array([symmetry(atoms) for atoms in relaxed])
    volume_ref = np.array([atoms.get_volume() / len(atoms) for atoms in relaxed])

    scores, plots, volume_plots = {}, {}, {}
    for model in completed_models(CALC_PATH, MODELS):
        outputs = load_outputs(model, reference)
        if outputs is None:
            continue
        energies = np.array([atoms.get_potential_energy() for atoms in outputs])
        volume_pred = np.array([atoms.get_volume() for atoms in outputs]) / n_atoms
        # Singular cells crash spglib. Outputs with non-finite positions or cells have
        # no energy when read back, so they were skipped as incomplete
        relaxed_ok = np.isfinite(energies) & (volume_pred > 0)
        # Failed relaxations and far-off lattices are unmatched and not plotted
        rmsd, sym_pred = np.full(len(ref), np.nan), np.zeros((len(ref), 2), dtype=int)
        plotted = np.zeros(len(ref), dtype=bool)
        for idx in np.flatnonzero(relaxed_ok):
            sym_pred[idx] = symmetry(outputs[idx])
            plotted[idx] = comparable_lattices(outputs[idx], relaxed[idx])
            if plotted[idx]:
                rmsd[idx] = structure_rmsd(outputs[idx], relaxed[idx])
        geo_opt = geo_opt_metrics(rmsd, sym_pred, sym_ref)
        volume_plots[model] = {
            "ref": volume_ref[plotted],
            "pred": volume_pred[plotted],
            "point_meta": {"mat_id": np.array(mat_ids)[plotted].tolist()},
            "meta": {"omitted": int((~plotted).sum())},
        }
        errors, failed = remove_element_offsets((energies - e_dft) / n_atoms, fractions)
        if errors is None:
            # An underdetermined fit is not a failure of every relaxation.
            scores[model] = {"Failed relaxations": 100 * failed / len(ref)} | geo_opt
            if failed == len(ref):
                scores[model]["Energy above hull MAE"] = 1000 * FAILURE_PENALTY
            continue
        pred = ref + errors
        scores[model] = discovery_metrics(ref, pred) | geo_opt
        plots[model] = {
            "ref": 1000 * ref,
            "pred": 1000 * pred,
            "point_meta": {"mat_id": mat_ids},
            "meta": {"failed": failed},
        }
    return scores, plots, volume_plots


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


@plot_density_scatter(
    filename=OUT_PATH / "figure_volume_density.json",
    title="Volume of the relaxed structures",
    x_label="PBE volume (Å³/atom)",
    y_label="Predicted volume (Å³/atom)",
    point_metadata={"mat_id": "WBM ID"},
    annotation_metadata={"omitted": "Not shown"},
)
def volume_density(volume_plots: dict) -> dict:
    """
    Write one volume parity trace per model.

    Parameters
    ----------
    volume_plots
        PBE(+U) and predicted volumes per atom and WBM IDs, and the number of failed
        relaxations and lattices off by more than ``MAX_LENGTH_RATIO``, which are not
        shown.

    Returns
    -------
    dict
        Per-model data for the density plot.
    """
    return volume_plots


@pytest.mark.test_suite("matbench-discovery")
def test_materials_discovery() -> None:
    """Score each model and write its parity plots."""
    scores, plots, volume_plots = evaluate_models()
    metrics(scores)
    e_hull_density(plots)
    volume_density(volume_plots)
