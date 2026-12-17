"""
Analyse the Landscape17 stationary point results and emit metrics.

Reads the raw per-model outputs written by ``calc_stationary_points.py`` and
derives the quantities declared in ``metrics.yml``. Derived properties are
computed here rather than in the calculation, so the raw outputs stay reusable
if a metric is later redefined.

Distributions are summarised by percentile rather than by the fraction crossing
a threshold; see the calculation module's docstring for why.

Notes
-----
The mock outputs define the reference: which structures there are, their
order in every plot, and the DFT energies at the stationary points. They are
read through ``reference_path``, which skips the analysis, before anything is
written, unless the mock's run log says it completed at the current protocol.
Models whose run failed or was interrupted are not read (``completed_models``);
they score NaN, and the app reports why. Each model's outputs are matched to the
reference by structure id, and a model missing any structure of a kind, with a
file that cannot be read, or with a record lacking a field its metrics read,
scores NaN on every metric built on that kind (see ``records.py``). The mock
outputs are also checked against Landscape17's per-molecule counts, which the
log cannot see.

Where the model raised, the calculation records the stage in ``error`` and the
metrics that stage feeds are NaN for that model: an error is no result,
neither a success nor a failure of the model.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from warnings import warn

from ase import Atoms
from ase.io import write
import numpy as np
import pytest

from ml_peg.analysis.landscapes.stationary_points.hessian_metrics import (
    compare_hessians,
    hessian_failed,
    reaction_curvature,
    reaction_overlap,
    saddle_agreements,
    soft_mode_error,
    stiffness_vs_dft,
)
from ml_peg.analysis.landscapes.stationary_points.records import (
    LANDSCAPE17_MINIMA,
    LANDSCAPE17_TRANSITION_STATES,
    RELAXATION,
    SEARCH,
    check_reference_counts,
    complete_records,
    connectivity_fraction,
    converged_fraction,
    drift_metric,
    read_by_id,
    structure_id,
)
from ml_peg.analysis.utils.decorators import build_table, plot_parity, plot_violin
from ml_peg.analysis.utils.run_log import completed_models, reference_path
from ml_peg.analysis.utils.utils import (
    get_struct_info,
    load_metrics_config,
    rmse,
)
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

EV_TO_MEV = 1000.0

CALC_PATH = CALCS_ROOT / "landscapes" / "stationary_points" / "outputs"
OUT_PATH = APP_ROOT / "data" / "landscapes" / "stationary_points"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)
# What the drift metrics count a structure as when the protocol did not reach
# it, in Å: above their bad threshold, 0.34 Å, which caps every real drift, so a
# drift metric above 0.34 Å shows failures at a glance (see drift_summary).
FAILED_DRIFT = 0.5
# Saddles Connectivity preserved leaves out, as the landscape search does.
# Azobenzene's ts0_1_0 is one nitrogen inverting through a linear C-N=N, joining
# minima 0 and 1. It and its reaction mode are mirror-symmetric, so which minima
# a descent from it reaches is decided by numerical noise: two identical runs of
# mace-omol disagreed there. It still counts everywhere else.
UNCONNECTABLE_SADDLES = frozenset({("azobenzene", "ts0_1_0")})

POINTS_GLOB = "*_stationary_points.extxyz"
MINIMA_GLOB = "*_reconverged_minima.extxyz"
SADDLES_GLOB = "*_reconverged_saddles.extxyz"
HESSIANS_GLOB = "*_hessians.extxyz"

# How many records of each molecule the reference holds, per kind of output.
STATIONARY_POINT_COUNTS = {
    molecule: LANDSCAPE17_MINIMA[molecule] + count
    for molecule, count in LANDSCAPE17_TRANSITION_STATES.items()
}
REFERENCE_COUNTS = {
    POINTS_GLOB: STATIONARY_POINT_COUNTS,
    HESSIANS_GLOB: STATIONARY_POINT_COUNTS,
    MINIMA_GLOB: LANDSCAPE17_MINIMA,
    SADDLES_GLOB: LANDSCAPE17_TRANSITION_STATES,
}
# The stage whose errors void each reconvergence's coverage and drift. A saddle
# whose descents or endpoints raised still has its position, so only an error
# in the search itself voids these; its connection is voided apart (see
# ``connectivity_fraction``).
SEARCH_STAGE = {MINIMA_GLOB: RELAXATION, SADDLES_GLOB: SEARCH}
# Fields each kind of record must carry: those the metrics built on it read.
REQUIRED_FIELDS = {
    POINTS_GLOB: ("mlip_energy_ev", "mlip_forces"),
    HESSIANS_GLOB: ("kind", "failure"),
    MINIMA_GLOB: ("drift", "error"),
    SADDLES_GLOB: ("drift", "connectivity_preserved", "error"),
}

# The reference is read from the mock's outputs, once its run log says they
# are complete and from the current protocol. Resolved before anything below
# reads them or writes the app's assets, so that a failed, interrupted or
# outdated mock run skips the analysis rather than being scored against.
REFERENCE = reference_path(CALC_PATH)


def _mock_info(pattern: str, info_keys: list[str], write_out: bool = False) -> dict:
    """
    Get labels from the mock outputs.

    An unreadable mock file raises: it is a broken reference, not a model's
    failure.

    Parameters
    ----------
    pattern
        Glob matching the mock's files.
    info_keys
        Info keys to collect.
    write_out
        Whether to write the info and structures out for the app.

    Returns
    -------
    dict
        Struct info, one entry per structure under each key.
    """
    return get_struct_info(
        calc_path=REFERENCE.parent,
        model_name=REFERENCE.name,
        glob_pattern=pattern,
        info_keys=info_keys,
        write_info=write_out,
        write_structs=write_out,
        out_path=OUT_PATH,
    )


# Labels for the stationary points, read from the mock outputs so that hover
# data lines up with the per-structure value lists. Read here rather than in a
# fixture: ``plot_violin`` takes its hover data as a dict when the decorator is
# applied, at import. ``REFERENCE`` above has already skipped the analysis if
# the mock run is not complete.
INFO = _mock_info(POINTS_GLOB, ["molecule", "kind", "label"], write_out=True)
# The reconverged minima and saddles are separate sets, so they need their own
# labels rather than reusing the stationary points' above.
MINIMA_INFO = _mock_info(MINIMA_GLOB, ["molecule", "label"])
HESSIAN_INFO = _mock_info(HESSIANS_GLOB, ["molecule", "kind", "label"])
SADDLE_INFO = _mock_info(SADDLES_GLOB, ["molecule", "label", "connects"])


def _structure_ids(info: dict[str, list]) -> list[str]:
    """
    Get each structure's id: its molecule and label, joined.

    The label alone is not unique, since ``min00`` exists once per molecule.
    The id is the last hover entry of every figure whose points are structures,
    and the app opens the file ``structures`` wrote under it, so a click finds
    its structure however the plot filtered or ordered the points.

    Parameters
    ----------
    info
        Struct info carrying ``molecule`` and ``label``.

    Returns
    -------
    list[str]
        One id per structure, in the order of ``info``.
    """
    return [
        structure_id(molecule, label)
        for molecule, label in zip(info["molecule"], info["label"], strict=True)
    ]


@pytest.fixture
def structures() -> None:
    """
    Write each DFT stationary point to its own file for the app, named by its id.

    One copy serves every model and every figure whose points are structures:
    the energies are evaluated at these DFT geometries, and the minima and
    saddles in the drift plots are these structures before the model moved
    them. Read from the mock outputs, as for any structure that is the same for
    all models. ``get_struct_info`` can write one file per structure, but only
    named by an info key, and no key here is unique.
    """
    out_dir = OUT_PATH / "structures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, atoms in _reference(POINTS_GLOB).items():
        write(out_dir / f"{key}.xyz", atoms)


@cache
def _reference(pattern: str) -> dict[str, Atoms]:
    """
    Get the mock's records of one kind, which define the reference set.

    In the order ``get_struct_info`` read them, so values listed in this order
    line up with the hover data. Shared between callers, so never modified.

    Parameters
    ----------
    pattern
        Glob matching the output files.

    Returns
    -------
    dict[str, ase.atoms.Atoms]
        The records by structure id.

    Raises
    ------
    RuntimeError
        If a mock file cannot be read, or the mock outputs differ from
        Landscape17's counts: either is a broken reference, not a model's
        failure. Missing mock outputs skip the analysis instead.
    """
    records = read_by_id(REFERENCE, pattern)
    if records is None:
        raise RuntimeError(f"The mock outputs matching {pattern} cannot be read")
    if not records:
        pytest.skip(f"No mock outputs match {pattern}. Please run mock calculation.")
    check_reference_counts(
        records, REFERENCE_COUNTS[pattern], f"The mock outputs matching {pattern}"
    )
    return records


@cache
def _completed() -> frozenset[str]:
    """
    Get the models whose calculations completed, the only ones read.

    A model whose run failed or was interrupted has outputs that may mix two
    runs, or stop short; the app reports its state instead of a score.

    Returns
    -------
    frozenset[str]
        Their names.
    """
    return frozenset(completed_models(CALC_PATH, MODELS))


@cache
def _records(model_name: str, pattern: str) -> tuple[Atoms, ...] | None:
    """
    Get one model's records of one kind, in the reference's order.

    Shared between callers, so never modified.

    Parameters
    ----------
    model_name
        Model whose outputs to read.
    pattern
        Glob matching the output files.

    Returns
    -------
    tuple[ase.atoms.Atoms, ...] | None
        One record per reference structure; None if the model's run did not
        complete, a record is missing, lacks a field or holds an infinite value
        in one, or a file cannot be read.
    """
    if model_name not in _completed():
        return None
    return complete_records(
        read_by_id(CALC_PATH / model_name, pattern),
        list(_reference(pattern)),
        f"{model_name} {pattern}",
        REQUIRED_FIELDS[pattern],
    )


def _values(
    records: tuple[Atoms, ...] | None, pattern: str, value: Callable[[Atoms], float]
) -> list[float]:
    """
    Get one value per reference structure.

    Parameters
    ----------
    records
        A model's records, or None if they are incomplete.
    pattern
        Glob matching the output files, giving the number of reference
        structures.
    value
        Takes a record to its value.

    Returns
    -------
    list[float]
        One value per record; NaN for every structure if ``records`` is None.
    """
    if records is None:
        return [np.nan] * len(_reference(pattern))
    return [value(atoms) for atoms in records]


def _pooled_force_rmse(records: Sequence[Atoms]) -> float:
    """
    Get the force RMSE over every component of a set of DFT stationary points.

    Parameters
    ----------
    records
        Records carrying the model's forces in ``mlip_forces``.

    Returns
    -------
    float
        RMSE in meV/Å.
    """
    predicted = np.concatenate([a.arrays["mlip_forces"].ravel() for a in records])
    return rmse(np.zeros_like(predicted), predicted) * EV_TO_MEV


def _per_model(
    pattern: str, summarise: Callable[[tuple[Atoms, ...]], float]
) -> dict[str, float]:
    """
    Get one number per model from its records of one kind.

    Parameters
    ----------
    pattern
        Glob matching the output files.
    summarise
        Takes a model's complete records to its number.

    Returns
    -------
    dict[str, float]
        The number for each model; NaN for one whose records are incomplete.
    """
    results = {}
    for model_name in MODELS:
        records = _records(model_name, pattern)
        results[model_name] = np.nan if records is None else summarise(records)
    return results


def _load_hessians(path: Path) -> dict[str, np.ndarray]:
    """
    Read one molecule's saved Hessians, keyed by structure label.

    Parameters
    ----------
    path
        A ``*_hessians.npz`` file written by the calculation.

    Returns
    -------
    dict[str, numpy.ndarray]
        The matrices by label; empty, with a warning, if the file is missing or
        unreadable, so every structure in it counts as failed rather than
        stopping the analysis.
    """
    if not path.exists():
        warn(f"{path} is missing", stacklevel=2)
        return {}
    try:
        with np.load(path) as archive:
            return {label: archive[label] for label in archive.files}
    except Exception as exc:
        warn(f"Could not read {path}: {exc}", stacklevel=2)
        return {}


@cache
def _hessian_records(model_name: str) -> tuple[Atoms, ...] | None:
    """
    Get one model's Hessian comparison at each reference structure.

    The calculation saves the raw Cartesian Hessians, the model's and the
    reference's, by structure label; the comparison is made here, so that it can
    change without rerunning the calculation. A structure the calculation
    recorded as failed, one without both matrices, or one whose matrices cannot
    be compared keeps no eigenvalues, which ``hessian_failed`` reports as a
    failure.

    Parameters
    ----------
    model_name
        Model whose outputs to read.

    Returns
    -------
    tuple[ase.atoms.Atoms, ...] | None
        One structure per reference stationary point, in the reference's order,
        carrying the comparison in its info; None if any record is missing or
        unreadable.
    """
    records = _records(model_name, HESSIANS_GLOB)
    if records is None:
        return None
    directory = CALC_PATH / model_name
    matrices: dict[str, tuple[dict, dict]] = {}
    compared = []
    for record in records:
        molecule, label = record.info["molecule"], record.info["label"]
        if molecule not in matrices:
            matrices[molecule] = (
                _load_hessians(directory / f"{molecule}_model_hessians.npz"),
                _load_hessians(directory / f"{molecule}_reference_hessians.npz"),
            )
        model, reference = matrices[molecule]
        atoms = record.copy()
        if record.info["failure"] == "none" and label in model and label in reference:
            try:
                comparison = compare_hessians(reference[label], model[label], atoms)
            except Exception as exc:
                # A matrix with a NaN in it, say: the structure then counts
                # as failed, like one whose matrices were never saved.
                warn(
                    f"{model_name} {molecule} {label}: "
                    f"could not compare Hessians: {exc}",
                    stacklevel=2,
                )
            else:
                atoms.info.update(comparison)
        compared.append(atoms)
    return tuple(compared)


def _relative_energies(frames: Sequence[Atoms], key: str) -> np.ndarray:
    """
    Get one method's energies per atom within each molecule, from its mean.

    Each method is referenced to its own mean, so an overall offset cancels.
    The mean rather than the lowest structure, because the lowest is not a
    neutral choice: when a model badly over-stabilises one structure, that
    structure becomes its zero and every other energy is then measured from
    the model's worst error. A mean over tens of structures barely moves, so
    the mistake stays where it happened. It is also the constant shift that
    minimises the error, so no model is penalised for an arbitrary choice.

    Energies are divided by atom count so that the six molecules, 9 to 24
    atoms, contribute on the same scale rather than the largest dominating a
    pooled error.

    Parameters
    ----------
    frames
        Frames carrying ``molecule`` and the energy under ``key``.
    key
        Info key of the energy in eV: ``ref_energy_ev`` or ``mlip_energy_ev``.

    Returns
    -------
    numpy.ndarray
        Relative energies in meV/atom, aligned with ``frames``.
    """
    energies = np.array([a.info[key] for a in frames], dtype=float)
    molecules = np.array([a.info["molecule"] for a in frames])
    natoms = np.array([len(a) for a in frames], dtype=float)

    relative = np.empty(len(frames))
    for molecule in np.unique(molecules):
        mask = molecules == molecule
        relative[mask] = energies[mask] - energies[mask].mean()
    return relative / natoms * EV_TO_MEV


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_stationary_energies.json",
    title="Stationary point energies",
    x_label="Reference energy / meV/atom",
    y_label="Predicted energy / meV/atom",
    hoverdata={
        "Molecule": INFO["molecule"],
        "Kind": INFO["kind"],
        "Label": INFO["label"],
        "Structure": _structure_ids(INFO),
    },
)
def stationary_energies() -> dict[str, list]:
    """
    Get relative energies at the DFT minima and transition states.

    The DFT energies are read from the mock outputs, so a model with missing
    structures cannot change the reference the others are scored against.

    Returns
    -------
    dict[str, list]
        Reference and predicted relative energies in meV/atom; NaN throughout
        for a model whose records are incomplete.
    """
    reference = _relative_energies(
        tuple(_reference(POINTS_GLOB).values()), "ref_energy_ev"
    )
    results: dict[str, list] = {"ref": list(reference)}
    for model_name in MODELS:
        records = _records(model_name, POINTS_GLOB)
        results[model_name] = (
            [np.nan] * len(reference)
            if records is None
            else list(_relative_energies(records, "mlip_energy_ev"))
        )
    return results


@pytest.fixture
@plot_violin(
    filename=OUT_PATH / "figure_residual_forces.json",
    title="Residual force at the DFT stationary points",
    y_label="RMS residual force / meV/Å",
    hoverdata={
        "Molecule": INFO["molecule"],
        "Kind": INFO["kind"],
        "Label": INFO["label"],
    },
)
def residual_forces() -> dict[str, list]:
    """
    Get the model's own force at each reference stationary point.

    DFT forces are zero at these geometries to within the reference's
    convergence (an RMS of 2.6 meV/Å), so there is no reference to compare
    against: what the model reports is a residual, saying
    how far the DFT structure is from being stationary under the model.

    One value per structure, the RMS over its force components, which against a
    reference of zeros is that structure's RMSE. ``Force RMSE`` pools every
    component instead.

    Returns
    -------
    dict[str, list]
        Per-structure RMS force in meV/Å.
    """
    return {
        model_name: _values(
            _records(model_name, POINTS_GLOB),
            POINTS_GLOB,
            lambda a: float(np.sqrt(np.mean(a.arrays["mlip_forces"] ** 2))) * EV_TO_MEV,
        )
        for model_name in MODELS
    }


@pytest.fixture
def get_energy_rmse(stationary_energies: dict[str, list]) -> dict[str, float]:
    """
    Get the energy RMSE at the stationary points.

    Parameters
    ----------
    stationary_energies
        Reference and predicted relative energies.

    Returns
    -------
    dict[str, float]
        RMSE in meV/atom for each model.
    """
    reference = np.array(stationary_energies["ref"], dtype=float)
    return {
        model_name: rmse(reference, np.array(stationary_energies[model_name]))
        for model_name in MODELS
    }


@pytest.fixture
def get_force_rmse(residual_forces: dict[str, list]) -> dict[str, float]:
    """
    Get the force RMSE over every component at the stationary points.

    DFT's force is zero at each of these geometries to within convergence, so
    the error is the model's own force. Pooled over every component of every
    structure rather than averaged over the per-structure values: a structure
    of ethanol has 27 components and one of azobenzene 72, so averaging per
    structure would weight the small molecules more heavily than their share of
    the data.

    Parameters
    ----------
    residual_forces
        Per-structure RMS forces. Requested so that their violin is written;
        the RMSE itself is pooled from the components.

    Returns
    -------
    dict[str, float]
        RMSE in meV/Å for each model.
    """
    return _per_model(POINTS_GLOB, _pooled_force_rmse)


@pytest.fixture
@plot_violin(
    filename=OUT_PATH / "figure_minima_drift.json",
    title="How far a reference minimum moves when relaxed",
    y_label="RMSD from the DFT minimum / Å",
    hoverdata={
        "Molecule": MINIMA_INFO["molecule"],
        "Label": MINIMA_INFO["label"],
        "Structure": _structure_ids(MINIMA_INFO),
    },
)
def minima_drift() -> dict[str, list]:
    """
    Get the distance each reference minimum travels under the model.

    A relaxation that did not end at a minimum contributes NaN rather than a
    distance: how far it got is not a measurement of where the model's minimum
    is. The drift metrics count it as ``FAILED_DRIFT`` (see
    ``_summarise_drift``); the violin plot leaves it out.

    Returns
    -------
    dict[str, list]
        Per-structure drift in Å, NaN where the relaxation did not converge.
    """
    return {
        model_name: _values(
            _records(model_name, MINIMA_GLOB), MINIMA_GLOB, lambda a: a.info["drift"]
        )
        for model_name in MODELS
    }


@pytest.fixture
@plot_violin(
    filename=OUT_PATH / "figure_saddle_drift.json",
    title="How far a reference transition state moves when reconverged",
    y_label="RMSD from the DFT saddle / Å",
    hoverdata={
        "Molecule": SADDLE_INFO["molecule"],
        "Label": SADDLE_INFO["label"],
        "Connects": SADDLE_INFO["connects"],
        "Structure": _structure_ids(SADDLE_INFO),
    },
)
def saddle_drift() -> dict[str, list]:
    """
    Get the distance each reference saddle travels under the model.

    A search that did not converge contributes NaN, which the drift metrics
    count as ``FAILED_DRIFT``, as for the minima.

    Returns
    -------
    dict[str, list]
        Per-structure drift in Å, NaN where the search did not converge.
    """
    return {
        model_name: _values(
            _records(model_name, SADDLES_GLOB), SADDLES_GLOB, lambda a: a.info["drift"]
        )
        for model_name in MODELS
    }


def _summarise_over_all(values: dict[str, list], statistic) -> dict[str, float]:
    """
    Summarise every structure, so a single missing value voids the result.

    The counterpart to ``_summarise_over_reached``. The two differ only in what
    they do with a structure that produced no value, and that difference is the
    reason both exist: here a missing value makes the whole metric NaN.

    Parameters
    ----------
    values
        Per-structure values for each model.
    statistic
        ``numpy.median`` or ``_p90``.

    Returns
    -------
    dict[str, float]
        One number per model, NaN if any value is NaN.
    """
    return {
        model_name: float(statistic(np.asarray(values[model_name], dtype=float)))
        for model_name in MODELS
    }


def _summarise_over_reached(values: dict[str, list], statistic) -> dict[str, float]:
    """
    Summarise only the structures that produced a value.

    The counterpart to ``_summarise_over_all``: here a structure without a value
    is left out rather than voiding the metric. It serves only where that cannot
    flatter the Score: Soft mode curvature error, whose structures all have a
    value unless the Hessian failed, which voids the metric anyway, and Reaction
    mode overlap, which is not scored because its column would flatter a model
    with the reaction mode at few saddles. A model whose records are incomplete has
    no value anywhere, and so still gets NaN.

    Parameters
    ----------
    values
        Per-structure values for each model.
    statistic
        ``numpy.median`` or ``_p90``.

    Returns
    -------
    dict[str, float]
        One number per model over the finite entries.
    """
    results = {}
    for model_name in MODELS:
        finite = np.asarray(values[model_name], dtype=float)
        finite = finite[np.isfinite(finite)]
        results[model_name] = float(statistic(finite)) if finite.size else np.nan
    return results


def _p90(values: np.ndarray) -> float:
    """
    Get the 90th percentile, the edge of a distribution's tail.

    Parameters
    ----------
    values
        Per-structure values.

    Returns
    -------
    float
        The value 90% of the structures fall at or below.
    """
    return float(np.percentile(values, 90))


def _summarise_drift(
    pattern: str,
    statistic: Callable[[np.ndarray], float],
    metric: str,
) -> dict[str, float]:
    """
    Summarise each model's drift over every reference structure.

    Through ``drift_metric``: each drift capped at the metric's bad threshold,
    and a structure the protocol did not reach counted as ``FAILED_DRIFT``. A
    model whose records are incomplete still gets NaN, as everywhere else, and
    so does one that raised in the relaxation or search: that structure has no
    drift, and no failure either. The per-structure drift fixtures are requested
    by the callers only so that their violins are written.

    Parameters
    ----------
    pattern
        The glob of the records the drift comes from.
    statistic
        ``numpy.median`` or ``_p90``.
    metric
        The metric's name in ``metrics.yml``, whose bad threshold is the cap.

    Returns
    -------
    dict[str, float]
        One number per model, in Å.
    """
    cap = DEFAULT_THRESHOLDS[metric]["bad"]
    return _per_model(
        pattern,
        lambda records: drift_metric(
            records, SEARCH_STAGE[pattern], statistic, cap, FAILED_DRIFT
        ),
    )


@pytest.fixture
def get_minima_converged() -> dict[str, float]:
    """
    Get the fraction of reference minima whose relaxation ends at a minimum.

    A relaxation that does not end there records no drift: scipy did not report
    convergence (the iteration limit, or a line search that could go no
    further), or the model does not hold the end point as a minimum (see
    ``is_minimum``), as where a hole in the model has pulled two atoms onto each
    other. The drift metrics count each such minimum as ``FAILED_DRIFT``; this
    says how many there are. A relaxation the model raised in is neither, and
    voids the fraction.

    Returns
    -------
    dict[str, float]
        Fraction for each model; NaN for one that raised in a relaxation.
    """
    return _per_model(
        MINIMA_GLOB, lambda records: converged_fraction(records, RELAXATION)
    )


@pytest.fixture
def get_minima_drift_median(minima_drift: dict[str, list]) -> dict[str, float]:
    """
    Get the median distance a reference minimum travels.

    Parameters
    ----------
    minima_drift
        Per-structure drift for each model.

    Returns
    -------
    dict[str, float]
        Median in Å over every reference minimum (see ``_summarise_drift``).
    """
    return _summarise_drift(MINIMA_GLOB, np.median, "Reconverged minima RMSD (median)")


@pytest.fixture
def get_minima_drift_p90(minima_drift: dict[str, list]) -> dict[str, float]:
    """
    Get the 90th percentile of the distance a reference minimum travels.

    Read against the median: well above it means a few minima moved a long way.

    Parameters
    ----------
    minima_drift
        Per-structure drift for each model.

    Returns
    -------
    dict[str, float]
        90th percentile in Å over every reference minimum.
    """
    return _summarise_drift(MINIMA_GLOB, _p90, "Reconverged minima RMSD (90th pct)")


@pytest.fixture
def get_saddles_converged() -> dict[str, float]:
    """
    Get the fraction of reference saddles the search reaches.

    The drift metrics count each saddle not reached as ``FAILED_DRIFT``; this
    says how many there are. A search the model raised in is neither, and voids
    the fraction.

    Returns
    -------
    dict[str, float]
        Fraction for each model; NaN for one that raised in a search.
    """
    return _per_model(SADDLES_GLOB, lambda records: converged_fraction(records, SEARCH))


@pytest.fixture
def get_saddle_drift_median(saddle_drift: dict[str, list]) -> dict[str, float]:
    """
    Get the median distance a reference saddle travels when reconverged.

    Parameters
    ----------
    saddle_drift
        Per-structure drift for each model.

    Returns
    -------
    dict[str, float]
        Median in Å over every reference saddle (see ``_summarise_drift``).
    """
    return _summarise_drift(SADDLES_GLOB, np.median, "Reconverged saddle RMSD (median)")


@pytest.fixture
def get_saddle_drift_p90(saddle_drift: dict[str, list]) -> dict[str, float]:
    """
    Get the 90th percentile of the distance a reference saddle travels.

    Read against the median: well above it means a few saddles landed a long
    way off.

    Parameters
    ----------
    saddle_drift
        Per-structure drift for each model.

    Returns
    -------
    dict[str, float]
        90th percentile in Å over every reference saddle.
    """
    return _summarise_drift(SADDLES_GLOB, _p90, "Reconverged saddle RMSD (90th pct)")


@pytest.fixture
def get_connectivity() -> dict[str, float]:
    """
    Get the fraction of reference saddles that join the same two minima.

    Over every reference saddle rather than only the reconverged ones, but for
    ``UNCONNECTABLE_SADDLES``. A saddle can sit in the right place and still
    rewire the network, which changes the kinetics the landscape implies while
    leaving every structure looking right.

    Returns
    -------
    dict[str, float]
        Fraction for each model.

    Raises
    ------
    RuntimeError
        If the reference lacks a saddle that is to be left out, as it would
        after a release that renumbers them.
    """
    reference = _reference(SADDLES_GLOB)
    missing = [s for s in UNCONNECTABLE_SADDLES if structure_id(*s) not in reference]
    if missing:
        raise RuntimeError(f"The reference saddles lack {missing}, to be left out.")
    return _per_model(
        SADDLES_GLOB,
        lambda records: connectivity_fraction(records, UNCONNECTABLE_SADDLES),
    )


@pytest.fixture
@plot_violin(
    filename=OUT_PATH / "figure_mode_overlaps.json",
    title="Agreement with the DFT normal modes",
    y_label="Median mode overlap (cosine)",
    hoverdata={
        "Molecule": HESSIAN_INFO["molecule"],
        "Kind": HESSIAN_INFO["kind"],
        "Label": HESSIAN_INFO["label"],
    },
)
def mode_overlaps() -> dict[str, list]:
    """
    Get how closely the model's normal modes match the DFT ones.

    One number per structure: the median over its 3N-6 modes, each matched to
    a DFT mode one to one. Both Hessians are taken at the same geometry, so
    this is a statement about the curvature the model assigns to the reference
    structure, not about where the model would put that structure.

    Returns
    -------
    dict[str, list]
        Per-structure median mode overlap, from 0 to 1.
    """
    return {
        model_name: _values(
            _hessian_records(model_name),
            HESSIANS_GLOB,
            lambda a: a.info.get("mode_overlap_median", np.nan),
        )
        for model_name in MODELS
    }


@pytest.fixture
@plot_violin(
    filename=OUT_PATH / "figure_reaction_coordinates.json",
    title="Agreement with the DFT reaction mode",
    y_label="Imaginary mode overlap (cosine)",
    hoverdata={
        "Molecule": HESSIAN_INFO["molecule"],
        "Kind": HESSIAN_INFO["kind"],
        "Label": HESSIAN_INFO["label"],
    },
)
def reaction_coordinate_overlaps() -> dict[str, list]:
    """
    Get whether the model agrees about the direction of each reaction.

    Only transition states have one, so minima contribute NaN and drop out of
    the plot, as do saddles where the model does not have the reaction mode. A
    sharper question than the average mode: a model can reproduce every
    ordinary vibration and still disagree about which way the reaction
    proceeds, and only this mode decides that.

    Returns
    -------
    dict[str, list]
        Per-structure reaction mode overlap, NaN at minima and where the model
        does not have the reaction mode.
    """
    return {
        model_name: _values(
            _hessian_records(model_name), HESSIANS_GLOB, reaction_overlap
        )
        for model_name in MODELS
    }


@pytest.fixture
@plot_violin(
    filename=OUT_PATH / "figure_soft_mode_error.json",
    title="Curvature error on the softest modes",
    y_label="Median absolute eigenvalue error / eV/Å²",
    hoverdata={
        "Molecule": HESSIAN_INFO["molecule"],
        "Kind": HESSIAN_INFO["kind"],
        "Label": HESSIAN_INFO["label"],
    },
)
def soft_mode_errors() -> dict[str, list]:
    """
    Get the curvature error on the soft modes of each structure.

    Returns
    -------
    dict[str, list]
        Per-structure median absolute error over the softest third, eV/A^2.
    """
    return {
        model_name: _values(
            _hessian_records(model_name), HESSIANS_GLOB, soft_mode_error
        )
        for model_name in MODELS
    }


@pytest.fixture
@plot_violin(
    filename=OUT_PATH / "figure_reaction_curvature.json",
    title="Curvature along the reaction coordinate",
    y_label="Model imaginary eigenvalue / DFT (1 = agreement)",
    hoverdata={
        "Molecule": HESSIAN_INFO["molecule"],
        "Kind": HESSIAN_INFO["kind"],
        "Label": HESSIAN_INFO["label"],
    },
)
def reaction_curvatures() -> dict[str, list]:
    """
    Get how the model's barrier curvature compares with DFT, saddle by saddle.

    Returns
    -------
    dict[str, list]
        Per-structure ratio, NaN where the model does not have the reaction
        mode.
    """
    return {
        model_name: _values(
            _hessian_records(model_name), HESSIANS_GLOB, reaction_curvature
        )
        for model_name in MODELS
    }


@pytest.fixture
def failed_hessians() -> dict[str, bool]:
    """
    Get whether each model's Hessian failed on any structure.

    A failure voids all six Hessian metrics for that model, rather than leaving
    the structure out and scoring the model on the rest. A missing record counts
    as a failure.

    Returns
    -------
    dict[str, bool]
        True for a model with a Hessian the calculation recorded as failed, or
        with incomplete records.
    """
    results = {}
    for model_name in MODELS:
        records = _hessian_records(model_name)
        results[model_name] = records is None or any(hessian_failed(a) for a in records)
    return results


def _void_failed(
    summary: dict[str, float], failed_hessians: dict[str, bool]
) -> dict[str, float]:
    """
    Set a Hessian metric to NaN for every model whose Hessian failed anywhere.

    Parameters
    ----------
    summary
        One number per model.
    failed_hessians
        Whether each model's Hessian failed on any structure.

    Returns
    -------
    dict[str, float]
        ``summary``, with NaN for those models.
    """
    return {
        model_name: np.nan if failed_hessians[model_name] else value
        for model_name, value in summary.items()
    }


@pytest.fixture
def get_soft_mode_error(
    soft_mode_errors: dict[str, list], failed_hessians: dict[str, bool]
) -> dict[str, float]:
    """
    Get the median curvature error on the soft modes.

    Parameters
    ----------
    soft_mode_errors
        Per-structure soft mode error.
    failed_hessians
        Whether each model's Hessian failed on any structure.

    Returns
    -------
    dict[str, float]
        Median over structures, in eV/A^2; NaN for a model whose
        Hessian failed anywhere.
    """
    summary = _summarise_over_reached(soft_mode_errors, np.median)
    return _void_failed(summary, failed_hessians)


@pytest.fixture
def get_reaction_curvature(
    reaction_curvatures: dict[str, list], failed_hessians: dict[str, bool]
) -> dict[str, float]:
    """
    Get the median agreement of the curvature along the reaction coordinate.

    Over every reference saddle, through ``saddle_agreements``: each ratio is
    folded by ``ratio_agreement``, and a saddle where the model does not have
    the reaction mode counts as 0, so losing a barrier top never improves the
    number. ``Reaction modes present`` says how many such saddles there are. The
    violin plot keeps the raw ratios, which show whether a model errs sharp or
    flat.

    Parameters
    ----------
    reaction_curvatures
        Per-structure ratio.
    failed_hessians
        Whether each model's Hessian failed on any structure.

    Returns
    -------
    dict[str, float]
        Median of ``min(r, 1/r)``, 1 meaning agreement; NaN for a model whose
        Hessian failed anywhere.
    """
    results = {
        model_name: float(np.median(saddle_agreements(ratios, HESSIAN_INFO["kind"])))
        for model_name, ratios in reaction_curvatures.items()
    }
    return _void_failed(results, failed_hessians)


@pytest.fixture
def get_reaction_modes_present(
    reaction_curvatures: dict[str, list], failed_hessians: dict[str, bool]
) -> dict[str, float]:
    """
    Get the fraction of reference saddles where the model has a reaction mode.

    As ``has_reaction_mode`` defines it. Reaction mode curvature counts each
    saddle without it as 0, and Reaction mode overlap is taken over the saddles
    with it; this says how many there are. It is a snapshot, unlike ``Saddles
    converged``, which counts searches that walk from the DFT geometry to a
    saddle of the model's own, and the two can differ widely: on Landscape17 v3
    mace-mp-0a converges 66 of the 67 saddles but has the reaction mode at 2.

    Parameters
    ----------
    reaction_curvatures
        Per-structure ratio, finite exactly where the model has a reaction mode.
    failed_hessians
        Whether each model's Hessian failed on any structure.

    Returns
    -------
    dict[str, float]
        Fraction of the reference transition states; NaN for a model whose
        Hessian failed anywhere.
    """
    saddles = HESSIAN_INFO["kind"].count("transition_state")
    results = {
        model_name: float(np.isfinite(np.asarray(ratios, dtype=float)).sum() / saddles)
        for model_name, ratios in reaction_curvatures.items()
    }
    return _void_failed(results, failed_hessians)


@pytest.fixture
@plot_violin(
    filename=OUT_PATH / "figure_stiffness.json",
    title="Stiffness relative to DFT",
    y_label="Stiffness vs DFT / % (negative = softer)",
    hoverdata={
        "Molecule": HESSIAN_INFO["molecule"],
        "Kind": HESSIAN_INFO["kind"],
        "Label": HESSIAN_INFO["label"],
    },
)
def stiffness() -> dict[str, list]:
    """
    Get how much stiffer than DFT each structure's curvature is.

    Plotted signed rather than as its size, because the direction matters:
    on Landscape17 v3 the median structure is softer than DFT for every MACE
    model tested -- mace-mp-0a by 10%, the others by at most 0.24% -- but
    mace-mh-1-omol is stiffer at 45 of its 96 structures, and a plot of the size
    alone would hide which way each errs.

    Returns
    -------
    dict[str, list]
        Per-structure stiffness against DFT, in percent, negative meaning
        softer.
    """
    return {
        model_name: _values(
            _hessian_records(model_name), HESSIANS_GLOB, stiffness_vs_dft
        )
        for model_name in MODELS
    }


@pytest.fixture
def get_mode_overlap(
    mode_overlaps: dict[str, list], failed_hessians: dict[str, bool]
) -> dict[str, float]:
    """
    Get the median agreement with the DFT normal modes.

    Parameters
    ----------
    mode_overlaps
        Per-structure median mode overlap.
    failed_hessians
        Whether each model's Hessian failed on any structure.

    Returns
    -------
    dict[str, float]
        Median over structures, from 0 to 1; NaN for a model whose
        Hessian failed anywhere.
    """
    return _void_failed(_summarise_over_all(mode_overlaps, np.median), failed_hessians)


@pytest.fixture
def get_reaction_coordinate_overlap(
    reaction_coordinate_overlaps: dict[str, list],
    failed_hessians: dict[str, bool],
) -> dict[str, float]:
    """
    Get the median agreement with the DFT reaction coordinates.

    Over the saddles where the model has the reaction mode, the ones counted by
    ``Reaction modes present``.

    Parameters
    ----------
    reaction_coordinate_overlaps
        Per-structure reaction mode overlap, NaN at minima and where the model
        does not have the reaction mode.
    failed_hessians
        Whether each model's Hessian failed on any structure.

    Returns
    -------
    dict[str, float]
        Median over transition states, from 0 to 1; NaN for a model whose
        Hessian failed anywhere.
    """
    summary = _summarise_over_reached(reaction_coordinate_overlaps, np.median)
    return _void_failed(summary, failed_hessians)


@pytest.fixture
def get_stiffness_error(
    stiffness: dict[str, list], failed_hessians: dict[str, bool]
) -> dict[str, float]:
    """
    Get how far the model's overall stiffness is from DFT's.

    The median of the per-structure stiffness's size, so a model uniformly 6%
    soft scores 6 whichever way it errs; the plot keeps the sign. Reported apart from
    the mode overlaps on purpose: a model can have every mode direction right
    and still be systematically soft, and those are different failures.
    Matching modes by overlap rather than by eigenvalue is what keeps the two
    separable.

    Parameters
    ----------
    stiffness
        Per-structure stiffness against DFT, in percent.
    failed_hessians
        Whether each model's Hessian failed on any structure.

    Returns
    -------
    dict[str, float]
        Median absolute stiffness against DFT, in percent; NaN for a model whose
        Hessian failed anywhere.
    """
    results = {
        model_name: float(np.median(np.abs(np.asarray(values, dtype=float))))
        for model_name, values in stiffness.items()
    }
    return _void_failed(results, failed_hessians)


@pytest.fixture
@build_table(
    filename=OUT_PATH / "stationary_points_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(
    get_energy_rmse: dict[str, float],
    get_force_rmse: dict[str, float],
    get_minima_converged: dict[str, float],
    get_minima_drift_median: dict[str, float],
    get_minima_drift_p90: dict[str, float],
    get_saddles_converged: dict[str, float],
    get_saddle_drift_median: dict[str, float],
    get_saddle_drift_p90: dict[str, float],
    get_connectivity: dict[str, float],
    get_mode_overlap: dict[str, float],
    get_reaction_modes_present: dict[str, float],
    get_reaction_coordinate_overlap: dict[str, float],
    get_stiffness_error: dict[str, float],
    get_soft_mode_error: dict[str, float],
    get_reaction_curvature: dict[str, float],
    structures: None,
) -> dict[str, dict]:
    """
    Collect all metrics.

    Parameters
    ----------
    get_energy_rmse
        Energy RMSE at the stationary points.
    get_force_rmse
        Force RMSE at the stationary points.
    get_minima_converged
        Fraction of reference minima whose relaxation ends at a minimum.
    get_minima_drift_median
        Median distance a reference minimum travels.
    get_minima_drift_p90
        90th percentile of the distance a reference minimum travels.
    get_saddles_converged
        Fraction of reference saddles the search reaches.
    get_saddle_drift_median
        Median distance a reference saddle travels.
    get_saddle_drift_p90
        90th percentile of the distance a reference saddle travels.
    get_connectivity
        Fraction of reference saddles joining the same two minima.
    get_mode_overlap
        Median agreement with the DFT normal modes.
    get_reaction_modes_present
        Fraction of reference saddles where the model has a reaction mode.
    get_reaction_coordinate_overlap
        Median agreement with the DFT reaction coordinates.
    get_stiffness_error
        Median distance of the overall stiffness from DFT's, in percent.
    get_soft_mode_error
        Median curvature error on the soft modes.
    get_reaction_curvature
        Median curvature agreement along the reaction coordinate.
    structures
        Writes the structures the app opens when a point is clicked.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    return {
        "Energy RMSE": get_energy_rmse,
        "Force RMSE": get_force_rmse,
        "Minima converged": get_minima_converged,
        "Reconverged minima RMSD (median)": get_minima_drift_median,
        "Reconverged minima RMSD (90th pct)": get_minima_drift_p90,
        "Saddles converged": get_saddles_converged,
        "Reconverged saddle RMSD (median)": get_saddle_drift_median,
        "Reconverged saddle RMSD (90th pct)": get_saddle_drift_p90,
        "Connectivity preserved": get_connectivity,
        "Normal mode overlap": get_mode_overlap,
        "Reaction modes present": get_reaction_modes_present,
        "Reaction mode overlap": get_reaction_coordinate_overlap,
        "Stiffness error": get_stiffness_error,
        "Soft mode curvature error": get_soft_mode_error,
        "Reaction mode curvature": get_reaction_curvature,
    }


def test_stationary_points(metrics: dict[str, dict]) -> None:
    """
    Run the Landscape17 stationary point analysis.

    Parameters
    ----------
    metrics
        All benchmark metric names and dictionary of values for each model.
    """
    return
