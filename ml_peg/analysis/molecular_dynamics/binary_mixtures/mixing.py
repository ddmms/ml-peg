"""
Shared calculations for the binary mixtures benchmark.

Used by ``analyse_binary_mixtures.py`` (MLIPs) and by
``liquid_mixtures_inputs.summarise_sage`` in the separate input-generation
repository, https://github.com/fjclark/ml-peg-liquid-mixtures-input-generation
(the Sage reference runs), so both use the same estimators. That
repository imports this module, so treat its public names as an API. Nothing
here loads models or reads benchmark constants from the calc module.

Box means and their standard errors come from
:func:`ml_peg.analysis.utils.timeseries.estimate_mean`, applied to every logged
sample. Block averages are used only for the drift flag, never for
uncertainties.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ase import Atoms, units
from ase.neighborlist import natural_cutoffs, neighbor_list
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from scipy import constants, stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ml_peg.analysis.utils.timeseries import (
    MetricEstimate,
    TimeSeriesEstimate,
    estimate_mean,
)

PRESSURE_EV_PER_A3 = constants.atm * units.Pascal  # the barostat pressure
# Factors that convert from ASE units (eV, Å) by multiplication
EV_TO_KJ_PER_MOL = units.mol / units.kJ
A3_TO_CM3_PER_MOL = units.mol / (constants.centi * units.m) ** 3
N_BLOCKS = 10
MIN_N_EFF = 50
FRAME_EVERY_PS = 100.0
BOND_CUTOFF_MULT = 1.2
NEIGHBOUR_SHELL = 1.5  # like-neighbour cutoff, in mean intermolecular spacings
OBSERVABLES = ("h", "density", "v_molar")
# Slack on the logged run length (time_ps is written to 4 decimals)
TIME_TOL_PS = 1e-3
# Largest |x - n_a/N| from rounding boxes.csv x to 4 decimals (plus float slack)
X_ROUNDING_TOL = 5e-5 + 1e-12


@dataclass
class BoxResult:
    """
    Statistics of one production run.

    Attributes
    ----------
    estimates
        Mean and uncertainty of each observable in ``OBSERVABLES`` (see
        :func:`estimate_observables`; the density is M/⟨V⟩).
    p_drift
        Unadjusted p-value of the drift test per observable.
    run_ps
        Time of the last logged sample.
    missing
        Whether the run is missing or unfinished (all estimates are then NaN).
    """

    estimates: dict[str, TimeSeriesEstimate]
    p_drift: dict[str, float] = field(default_factory=dict)
    run_ps: float = np.nan
    missing: bool = False


def missing_box_result() -> BoxResult:
    """
    Get placeholder statistics for a missing or unfinished run.

    The NaN estimates carry through ``combine`` and the metrics, so anything
    that uses the box is NaN rather than scored on the other boxes.

    Returns
    -------
    BoxResult
        NaN estimates and drift p-values, marked as missing.
    """
    nan = TimeSeriesEstimate(mean=np.nan, sem=np.nan, n_eff=0.0, ci_95=np.nan)
    return BoxResult(
        estimates=dict.fromkeys(OBSERVABLES, nan),
        p_drift=dict.fromkeys(OBSERVABLES, np.nan),
        missing=True,
    )


def require_all(
    *metrics: dict[str, MetricEstimate],
) -> tuple[dict[str, MetricEstimate], ...]:
    """
    Make every metric NaN for a model that is missing any of them.

    Parameters
    ----------
    *metrics
        Estimates of each metric, keyed by model. All must have the same models.

    Returns
    -------
    tuple[dict[str, MetricEstimate], ...]
        The metrics in the order given, with incomplete models set to NaN.
    """
    # Models that are NaN in at least one metric
    incomplete = {
        model
        for metric in metrics
        for model, estimate in metric.items()
        if np.isnan(estimate.value)
    }
    # Blank those models in every metric, and keep the other models as they are
    blank = MetricEstimate(value=np.nan, note="a run needed for the score is missing")
    return tuple(
        {
            model: blank if model in incomplete else estimate
            for model, estimate in metric.items()
        }
        for metric in metrics
    )


def read_log(csv_path: Path) -> pd.DataFrame:
    """
    Read a scalar log, checking every value is numeric and samples are regular.

    The whole log is checked, equilibration too, because the convergence plots
    use it and combine boxes at matching times. A row cut off by a killed job
    makes the log invalid, so only finished runs should be read.

    Parameters
    ----------
    csv_path
        Scalar CSV written by the calc (or the Sage runner).

    Returns
    -------
    pd.DataFrame
        The log, with numeric columns.

    Raises
    ------
    FileNotFoundError
        If the file is missing.
    ValueError
        If the log is empty, has a missing or non-numeric value, or its times
        are not evenly spaced from the start (a gap, or a repeated or
        out-of-order time).
    """
    data = pd.read_csv(csv_path).apply(pd.to_numeric, errors="coerce")
    if len(data) < 2 or data.isna().to_numpy().any():
        raise ValueError(f"{csv_path} is empty, cut off or has non-numeric values")
    time_ps = data.time_ps.to_numpy()
    step = np.median(np.diff(time_ps))
    expected = time_ps[0] + step * np.arange(len(time_ps))
    if time_ps[0] > step + TIME_TOL_PS or not np.allclose(
        time_ps, expected, rtol=0, atol=TIME_TOL_PS
    ):
        raise ValueError(
            f"{csv_path} has gaps or repeated times: samples are not every "
            f"{step:g} ps from the start"
        )
    return data


def read_production(
    csv_path: Path,
    equilibration_ps: float,
    total_ps: float,
    allow_longer: bool = False,
) -> pd.DataFrame:
    """
    Read the production part of a finished run's scalar log.

    Parameters
    ----------
    csv_path
        Scalar CSV written by the calc (or the Sage runner).
    equilibration_ps
        Equilibration time to discard.
    total_ps
        Expected total run length.
    allow_longer
        Cut a longer run at ``total_ps`` instead of rejecting it. The Sage
        reference runs are longer than the protocol, so they use this.

    Returns
    -------
    pd.DataFrame
        Rows with ``equilibration_ps < time_ps <= total_ps``.

    Raises
    ------
    FileNotFoundError
        If the file is missing.
    ValueError
        If the log is invalid (see :func:`read_log`), or does not end at
        ``total_ps`` (or ends later without ``allow_longer``).
    """
    data = read_log(csv_path)
    time_ps = data.time_ps
    reached_ps = time_ps.iloc[-1]
    if reached_ps < total_ps - TIME_TOL_PS or (
        reached_ps > total_ps + TIME_TOL_PS and not allow_longer
    ):
        raise ValueError(
            f"{csv_path} is unfinished or too long: reached {reached_ps:g} of "
            f"{total_ps:g} ps"
        )
    window = (time_ps > equilibration_ps) & (time_ps <= total_ps + TIME_TOL_PS)
    return data[window].reset_index(drop=True)


def observables(prod: pd.DataFrame, n_molecules: int) -> dict[str, np.ndarray]:
    """
    Per-sample observables of a production run.

    Parameters
    ----------
    prod
        Production rows of the scalar log.
    n_molecules
        Number of molecules in the box.

    Returns
    -------
    dict[str, np.ndarray]
        ``h`` = (Epot + pV) per molecule in kJ/mol (kinetic energy cancels in
        ΔHmix), the instantaneous ``density`` in g/cm³ and ``v_molar`` in
        cm³/mol. The density estimate is not the mean of this density series
        (see :func:`estimate_observables`).
    """
    volume = prod.volume_A3.to_numpy()
    enthalpy = prod.epot_eV.to_numpy() + (PRESSURE_EV_PER_A3 * volume)
    return {
        "h": (enthalpy / n_molecules) * EV_TO_KJ_PER_MOL,
        "density": prod.density_g_cm3.to_numpy(),
        "v_molar": (volume / n_molecules) * A3_TO_CM3_PER_MOL,
    }


def drift_test(t: np.ndarray, y: np.ndarray) -> float:
    """
    Test block means for drift.

    Parameters
    ----------
    t
        Times in ps.
    y
        Values.

    Returns
    -------
    float
        P-value of a nonzero slope of the block means.
    """
    # Split the run into N_BLOCKS consecutive blocks and average each one
    block_t = np.array([b.mean() for b in np.array_split(t, N_BLOCKS)])
    block_y = np.array([b.mean() for b in np.array_split(y, N_BLOCKS)])
    # Drift: is the slope of a straight line through the block means nonzero?
    return float(stats.linregress(block_t, block_y).pvalue)


def density_from_volume(
    v_molar: TimeSeriesEstimate, mass_per_molecule: float
) -> TimeSeriesEstimate:
    """
    Get the density M/⟨V⟩ from the molar volume estimate.

    Parameters
    ----------
    v_molar
        Estimate of the volume per molecule in cm³/mol.
    mass_per_molecule
        Mass per molecule in g/mol (the mean over the components).

    Returns
    -------
    TimeSeriesEstimate
        Density in g/cm³. Its uncertainty comes from that of the volume by the
        delta method, with the same effective sample size.
    """
    density = mass_per_molecule / v_molar.mean
    # |dρ/dv| = m / v²
    scale = density / v_molar.mean
    return TimeSeriesEstimate(
        mean=density,
        sem=scale * v_molar.sem,
        n_eff=v_molar.n_eff,
        ci_95=scale * v_molar.ci_95,
        method=v_molar.method,
    )


def estimate_observables(
    prod: pd.DataFrame, n_molecules: int, label: str | None = None
) -> dict[str, TimeSeriesEstimate]:
    """
    Estimate the observables of a production run, with uncertainties.

    Parameters
    ----------
    prod
        Production rows of the scalar log.
    n_molecules
        Number of molecules in the box.
    label
        Label for warnings.

    Returns
    -------
    dict[str, TimeSeriesEstimate]
        Estimates keyed by the names in ``OBSERVABLES``. The density is M/⟨V⟩,
        from the same mean volume as V^E. The mean of the instantaneous
        density, ⟨M/V⟩, would be biased high by about κ_T·kT/⟨V⟩ (a
        finite-size effect of about 10⁻⁴ g/cm³ here).
    """
    series = observables(prod, n_molecules)
    estimates = {
        name: estimate_mean(
            series[name],
            min_n_eff=MIN_N_EFF,
            label=f"{label} {name}" if label else name,
        )
        for name in ("h", "v_molar")
    }
    # M/N is constant in a box; averaging over rows removes the rounding of
    # the logged density
    mass_per_molecule = float(np.mean(series["density"] * series["v_molar"]))
    estimates["density"] = density_from_volume(estimates["v_molar"], mass_per_molecule)
    return {name: estimates[name] for name in OBSERVABLES}


def box_result(
    prod: pd.DataFrame,
    n_molecules: int,
    label: str | None = None,
) -> BoxResult:
    """
    Means, uncertainties and convergence tests of one production run.

    Parameters
    ----------
    prod
        Production rows of the scalar log (from :func:`read_production`).
    n_molecules
        Number of molecules in the box.
    label
        Label for warnings.

    Returns
    -------
    BoxResult
        Statistics of the run.
    """
    t = prod.time_ps.to_numpy()
    result = BoxResult(
        estimates=estimate_observables(prod, n_molecules, label),
        run_ps=float(t[-1]),
    )
    for name, y in observables(prod, n_molecules).items():
        result.p_drift[name] = drift_test(t, y)
    return result


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """
    Holm-Bonferroni adjusted p-values.

    Parameters
    ----------
    pvalues
        Raw p-values.

    Returns
    -------
    np.ndarray
        Adjusted p-values in the original order. NaN p-values (failed tests)
        stay NaN and do not count towards the number of tests.
    """
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full_like(p, np.nan)
    finite = np.flatnonzero(np.isfinite(p))
    order = finite[np.argsort(p[finite])]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(order) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def mixture_box_id(system_id: str, x_box: float) -> str:
    """
    Name of the mixture box for a system and composition.

    Parameters
    ----------
    system_id
        System identifier.
    x_box
        Mole fraction of the first component, as in ``systems.csv``.

    Returns
    -------
    str
        Box identifier, e.g. ``methanol_water_x500``.
    """
    return f"{system_id}_x{round(x_box * 1000):03d}"


def mixing_matrix(
    systems: pd.DataFrame, boxes: pd.DataFrame, box_ids: Sequence[str]
) -> np.ndarray:
    """
    Linear map from box means to mixing properties.

    Row i gives property_mix - x·property_a - (1 - x)·property_b for row i of
    ``systems``, with x the exact composition of the mixture box. Applied to
    per-molecule enthalpies this is ΔHmix; applied to molar volumes it is V^E.

    x is computed from the molecule counts, not the rounded ``x`` column: the
    error from a wrong x is Δx·(h_a - h_b), and MLIP absolute energies make
    h_a - h_b ~10⁵-10⁶ kJ/mol, so 4-decimal rounding alone gives errors of
    tens of kJ/mol. The ``x`` column is still checked against the counts, to
    catch a mislabelled box or counts in the wrong order.

    Parameters
    ----------
    systems
        ``systems.csv`` (columns ``system_id``, ``a``, ``b``, ``x_box``).
    boxes
        ``boxes.csv`` (columns ``box_id``, ``kind``, ``smiles``, ``counts``,
        ``temperature`` and ``x``; ``smiles`` and ``counts`` are
        ``;``-separated in the same order, and ``x`` is rounded to 4
        decimals).
    box_ids
        Column order of the matrix.

    Returns
    -------
    np.ndarray
        Matrix with shape (len(systems), len(box_ids)).

    Raises
    ------
    ValueError
        If a mixture box's ``x`` does not match its counts.
    """
    column = {box_id: i for i, box_id in enumerate(box_ids)}
    by_id = boxes.set_index("box_id")
    pure = boxes[boxes.kind == "pure"].set_index(["smiles", "temperature"]).box_id
    matrix = np.zeros((len(systems), len(box_ids)))
    for i, system in enumerate(systems.itertuples()):
        mix_id = mixture_box_id(system.system_id, system.x_box)
        mix = by_id.loc[mix_id]
        counts = dict(
            zip(
                mix.smiles.split(";"),
                (int(c) for c in str(mix.counts).split(";")),
                strict=True,
            )
        )
        x = counts[system.a] / sum(counts.values())
        if abs(x - mix.x) > X_ROUNDING_TOL:
            raise ValueError(
                f"{mix_id}: x = {mix.x} but counts {mix.counts} give x = {x:.6f}"
            )
        matrix[i, column[mix_id]] += 1.0
        matrix[i, column[pure.loc[(system.a, mix.temperature)]]] -= x
        matrix[i, column[pure.loc[(system.b, mix.temperature)]]] -= 1.0 - x
    return matrix


def mix_product(mix: np.ndarray, values: np.ndarray) -> np.ndarray:
    """
    Multiply box values by a mixing matrix, skipping zero weights.

    Unlike ``mix @ values``, a NaN box only makes the rows that use it NaN
    (``0 * nan`` is NaN), as in ``combine``.

    Parameters
    ----------
    mix
        Mixing matrix, one row per point and one column per box.
    values
        Value of each box.

    Returns
    -------
    np.ndarray
        Value of each point.
    """
    return np.where(mix != 0, mix * values, 0.0).sum(axis=1)


def used_columns(
    mix: np.ndarray, box_ids: Sequence[str]
) -> tuple[np.ndarray, list[str]]:
    """
    Restrict a mixing matrix to the boxes that some point uses.

    Bootstrapping over unused boxes would let one of them (e.g. a missing box
    with NaN uncertainty) remove the confidence interval of a metric that does
    not depend on it.

    Parameters
    ----------
    mix
        Mixing matrix, one row per point and one column per box.
    box_ids
        Box of each column.

    Returns
    -------
    tuple[np.ndarray, list[str]]
        The matrix without all-zero columns, and the boxes of its columns.
    """
    used = np.any(mix != 0, axis=0)
    return mix[:, used], [box for box, u in zip(box_ids, used, strict=True) if u]


def combine(
    weights: Sequence[float], estimates: Sequence[TimeSeriesEstimate]
) -> TimeSeriesEstimate:
    """
    Estimate of a linear combination of independent box means.

    Parameters
    ----------
    weights
        Coefficient of each estimate (zeros are skipped).
    estimates
        Box estimates, in the same order.

    Returns
    -------
    TimeSeriesEstimate
        Combined mean, standard error (added in quadrature), the smallest
        effective sample size of the terms used, and ci_95 = 1.96 sem.
    """
    terms = [(w, e) for w, e in zip(weights, estimates, strict=True) if w != 0]
    mean = float(sum(w * e.mean for w, e in terms))
    sem = float(np.sqrt(sum((w * e.sem) ** 2 for w, e in terms)))
    # Normal 1.96 rather than estimate_mean's Student t: a sum of means has no
    # simple degrees of freedom, and the factors differ by ~2.5 % at MIN_N_EFF
    # (lower n_eff is flagged). Only plot error bars use ci_95; metrics use sem.
    return TimeSeriesEstimate(
        mean=mean,
        sem=sem,
        n_eff=float(min(e.n_eff for _, e in terms)),
        ci_95=1.96 * sem,
    )


def find_bonds(atoms: Atoms) -> np.ndarray:
    """
    Find the covalent bonds of a periodic box.

    Two atoms are bonded if they are closer than ``BOND_CUTOFF_MULT`` times the
    sum of their natural (covalent) radii.

    Parameters
    ----------
    atoms
        Periodic box.

    Returns
    -------
    np.ndarray
        Bonded atom pairs (i, j) with i < j, with shape (n_bonds, 2), sorted.
    """
    cutoffs = natural_cutoffs(atoms, mult=BOND_CUTOFF_MULT)
    i, j = neighbor_list("ij", atoms, cutoffs)
    pairs = np.column_stack((i, j))[i < j]
    # Sort, so the bonds of two frames can be compared with np.array_equal
    return np.unique(pairs, axis=0).reshape(-1, 2)


def find_molecules(atoms: Atoms) -> np.ndarray:
    """
    Label the covalently bonded molecules of a periodic box.

    Parameters
    ----------
    atoms
        Periodic box.

    Returns
    -------
    np.ndarray
        Molecule label of every atom. Labels are numbered in order of each
        molecule's lowest atom index.
    """
    i, j = find_bonds(atoms).T
    n_atoms = len(atoms)
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n_atoms, n_atoms))
    _, labels = connected_components(graph, directed=False)
    # Relabel so molecule k is the k-th to appear in atom order
    _, first = np.unique(labels, return_index=True)  # lowest atom of each molecule
    rank = np.empty_like(first)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[labels]


def same_molecules(reference: np.ndarray, labels: np.ndarray) -> bool:
    """
    Check whether two molecule labellings describe the same molecules.

    Parameters
    ----------
    reference
        Labels of the reference frame (from :func:`find_molecules`).
    labels
        Labels of another frame.

    Returns
    -------
    bool
        ``True`` if every molecule has exactly the same atoms.
    """
    return bool(np.array_equal(reference, labels))


def _minimum_image(vectors: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """
    Shift vectors to their nearest periodic copy.

    Rounding fractional coordinates gives the minimum image exactly for
    orthorhombic cells, such as the cubic benchmark boxes.

    Parameters
    ----------
    vectors
        Vectors with last dimension 3.
    cell
        Cell matrix, with the lattice vectors as rows.

    Returns
    -------
    np.ndarray
        Vectors of the same shape, each within half a box length per axis.
    """
    fractional = vectors @ np.linalg.inv(cell)
    return (fractional - np.round(fractional)) @ cell


def molecule_centres(atoms: Atoms, labels: np.ndarray) -> np.ndarray:
    """
    Calculate molecular centres of mass, unwrapped across periodic boundaries.

    Each molecule is made whole by taking every atom's minimum image relative
    to the molecule's first atom.

    Parameters
    ----------
    atoms
        Periodic box.
    labels
        Molecule label of every atom.

    Returns
    -------
    np.ndarray
        Centres with shape (n_molecules, 3).
    """
    positions = atoms.get_positions()
    masses = atoms.get_masses()
    _, first = np.unique(labels, return_index=True)  # first atom of each molecule
    # Each atom's position relative to its molecule's first atom, taking the
    # nearest periodic copy so that molecules split by the boundary are whole
    offsets = _minimum_image(positions - positions[first[labels]], atoms.cell.array)
    # Mass-weighted mean offset of each molecule's atoms
    weighted_sum = np.zeros((len(first), 3))
    np.add.at(weighted_sum, labels, masses[:, None] * offsets)
    molecule_mass = np.bincount(labels, weights=masses)
    return positions[first] + weighted_sum / molecule_mass[:, None]


def wrap_molecules(atoms: Atoms) -> Atoms:
    """
    Move whole molecules into the box, for viewing.

    MD leaves positions unwrapped, so molecules drift out of the box. Each
    molecule is made whole and shifted by lattice vectors so that its centre
    of mass is inside the box. Atoms of molecules on the boundary still poke
    out, but no molecule is split.

    Parameters
    ----------
    atoms
        Periodic box.

    Returns
    -------
    Atoms
        A copy with the new positions.
    """
    labels = find_molecules(atoms)
    cell = atoms.cell.array
    positions = atoms.get_positions()
    _, first = np.unique(labels, return_index=True)  # first atom of each molecule
    # Each atom at its nearest periodic copy to its molecule's first atom
    whole = positions[first[labels]] + _minimum_image(
        positions - positions[first[labels]], cell
    )
    centres = molecule_centres(atoms, labels)
    fractional = centres @ np.linalg.inv(cell)
    shifts = -np.floor(fractional) @ cell  # whole lattice vectors into the box
    wrapped = atoms.copy()
    wrapped.set_positions(whole + shifts[labels])
    return wrapped


def like_fraction(atoms: Atoms, labels: np.ndarray, is_a: np.ndarray) -> float:
    """
    Mean fraction of a molecule's neighbours that are the same component.

    Neighbours are molecules whose centres of mass are within
    ``NEIGHBOUR_SHELL`` mean intermolecular spacings, (V/N)^(1/3), so the
    cutoff scales with molecular size. Demixing raises the value above that of
    a well-mixed reference.

    Parameters
    ----------
    atoms
        Periodic box.
    labels
        Molecule label of every atom.
    is_a
        Whether each molecule is component a, with shape (n_molecules,).

    Returns
    -------
    float
        Like-neighbour fraction averaged over molecules with neighbours.
    """
    centres = molecule_centres(atoms, labels)
    n_molecules = len(centres)
    spacing = (atoms.get_volume() / n_molecules) ** (1 / 3)
    # Distances between every pair of centres, to the nearest periodic copy
    separations = centres[:, None, :] - centres[None, :, :]
    distances = np.linalg.norm(_minimum_image(separations, atoms.cell.array), axis=-1)
    # neighbours[i, j]: molecule j is within the cutoff of molecule i (i != j)
    neighbours = distances < NEIGHBOUR_SHELL * spacing
    np.fill_diagonal(neighbours, False)
    same_component = is_a[:, None] == is_a[None, :]
    n_neighbours = neighbours.sum(axis=1)
    n_like = (neighbours & same_component).sum(axis=1)
    has_neighbours = n_neighbours > 0
    return float(np.mean(n_like[has_neighbours] / n_neighbours[has_neighbours]))


def _smiles_formula(smiles: str) -> str:
    """
    Get the Hill formula of a molecule, as ASE writes it.

    Parameters
    ----------
    smiles
        SMILES of the molecule.

    Returns
    -------
    str
        Hill formula, e.g. ``C2H6O``.
    """
    return CalcMolFormula(Chem.MolFromSmiles(smiles))


def component_a_molecules(atoms: Atoms, labels: np.ndarray) -> np.ndarray:
    """
    Which molecules belong to component a, identified by chemical formula.

    Each molecule's formula is compared with those of ``smiles_a`` and
    ``smiles_b`` in ``atoms.info``, so the order of the molecules in the box
    does not matter.

    Parameters
    ----------
    atoms
        Mixture box, with ``smiles_a``, ``smiles_b``, ``n_a`` and ``n_b`` in
        ``atoms.info``.
    labels
        Molecule label of every atom.

    Returns
    -------
    np.ndarray
        Boolean array with shape (n_molecules,).

    Raises
    ------
    ValueError
        If the components share a formula, a molecule matches neither, or the
        molecule counts differ from ``n_a`` and ``n_b``.
    """
    formula_a = _smiles_formula(atoms.info["smiles_a"])
    formula_b = _smiles_formula(atoms.info["smiles_b"])
    if formula_a == formula_b:
        raise ValueError(f"Both components are {formula_a}, so cannot be told apart")
    formulas = np.array(
        [
            atoms[labels == label].get_chemical_formula(mode="hill")
            for label in range(labels.max() + 1)
        ]
    )
    unknown = set(formulas) - {formula_a, formula_b}
    if unknown:
        raise ValueError(f"Molecules match neither component: {sorted(unknown)}")
    is_a = formulas == formula_a
    counts = (int(is_a.sum()), int((~is_a).sum()))
    expected = (int(atoms.info["n_a"]), int(atoms.info["n_b"]))
    if counts != expected:
        raise ValueError(f"Found {counts} molecules of (a, b), expected {expected}")
    return is_a


def frame_checks(
    frames: Sequence[Atoms], reference: Atoms, mixture: bool
) -> tuple[bool, float]:
    """
    Reaction and demixing checks over a set of frames.

    Parameters
    ----------
    frames
        Frames to check (e.g. every 100 ps of production).
    reference
        Starting box whose molecules define the expected bonding, with the
        box metadata in ``info``.
    mixture
        Whether to compute the like-neighbour fraction.

    Returns
    -------
    tuple[bool, float]
        Whether any frame's covalent bonds differ from the reference (which
        also catches a ring that opens without splitting its molecule), and
        the mean like-neighbour fraction (NaN for pure boxes or no frames).
    """
    ref_bonds = find_bonds(reference)
    ref_labels = find_molecules(reference)
    is_a = component_a_molecules(reference, ref_labels) if mixture else None
    reacted = False
    fractions = []
    for frame in frames:
        reacted |= not np.array_equal(ref_bonds, find_bonds(frame))
        if mixture:
            fractions.append(like_fraction(frame, ref_labels, is_a))
    return reacted, float(np.mean(fractions)) if fractions else np.nan
