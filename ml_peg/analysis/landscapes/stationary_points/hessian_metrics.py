"""
Per-structure Hessian metrics for the Landscape17 stationary points.

Each function compares the model's Hessian eigenvalues with the reference's at
one DFT structure and returns one number; ``is_first_order`` and ``is_minimum``
are the rules the searches judge their own results by. They live apart from
``analyse_stationary_points.py`` because that module reads the calculation
outputs as soon as it is imported, and skips without them. These read nothing,
so their tests run anywhere, CI included.
"""

from __future__ import annotations

from collections.abc import Sequence

from ase import Atoms
import numpy as np
from scipy.optimize import linear_sum_assignment


def hessian_failed(atoms: Atoms) -> bool:
    """
    Get whether the model's Hessian here is missing or recorded as failed.

    ``calc_stationary_points.py`` records a failure on the structure, with its
    labels, and saves no matrix for it, so the analysis gives it no
    eigenvalues. The recorded failure is read as well, rather than inferred: a
    run interrupted between writing the records and the matrices leaves the
    earlier run's matrices beside them. The metrics below return NaN for such a
    structure rather than raising, and the analysis voids that model's Hessian
    metrics.

    Parameters
    ----------
    atoms
        A structure read from the Hessian outputs.

    Returns
    -------
    bool
        True if the structure records a failure or carries no model eigenvalues.
    """
    return (
        atoms.info.get("failure", "none") != "none"
        or "model_eigenvalues" not in atoms.info
    )


# A second downhill direction is allowed if it is at most this fraction as steep
# as the reaction mode: two orders of magnitude flatter. It is a tolerance for a
# nearly flat direction rather than a measured threshold: on Landscape17 v3 DFT
# has a single downhill direction at every saddle, and the allowance changes no
# count for the five MACE models tested. The nearest case, mace-mh-1-omol at
# azobenzene ts0_1_0, is 1/90 as steep, and fails it.
SECOND_DOWNHILL_FRACTION = 0.01


def has_reaction_mode(atoms: Atoms) -> bool:
    """
    Get whether the model curves like a first-order saddle along DFT's reaction.

    At the DFT geometry: downhill along the mode matched to DFT's reaction mode,
    and along no other direction more than ``SECOND_DOWNHILL_FRACTION`` as
    steep. Downhill along the matched mode alone is not enough, since a surface
    that curves downhill in several directions has that too: mace-mp-0a is
    downhill along it at all 67 reference saddles but has the reaction mode at
    2, with a second downhill direction typically 1.6 times flatter.

    Parameters
    ----------
    atoms
        A structure carrying its ``kind`` and the paired eigenvalues.

    Returns
    -------
    bool
        False at a minimum, and where the model's Hessian failed.
    """
    if atoms.info["kind"] != "transition_state" or hessian_failed(atoms):
        return False
    reference = np.asarray(atoms.info["reference_eigenvalues"], dtype=float)
    model = np.asarray(atoms.info["model_eigenvalues"], dtype=float)
    if reference[0] >= 0 or model[0] >= 0:
        return False
    return bool(np.all(model[1:] >= SECOND_DOWNHILL_FRACTION * model[0]))


# A structure is a first-order saddle when its lowest curvature, translation
# and rotation projected out, is below -REACTION_MODE eV/A^2 -- the floor
# topsearch's own check_valid_ts puts on a reaction mode -- and any second
# negative curvature is at most SECOND_MODE_RATIO of it; a minimum has no
# curvature below -REACTION_MODE at all. The rule Landscape17 was built with:
# two negative modes are one saddle when one dominates. mace-off-23-L's saddle at
# paracetamol ts0_1_0 has a second mode of -0.0008 against -0.458, a ratio of
# 0.002, and is accepted; mace-mh-1-omol's at malonaldehyde ts0_2_0, -0.013
# against -0.065, a ratio of 0.2, is not. It judges a structure a search has
# reached; has_reaction_mode asks something else, of the DFT geometry. It and
# SETTLED_FORCE below decide what the calculation records, so changing either
# means bumping CALC_VERSION in calc_stationary_points.py.
REACTION_MODE = 1e-3
SECOND_MODE_RATIO = 0.1


def is_first_order(curvatures: np.ndarray) -> bool:
    """
    Get whether a structure's curvatures make it a first-order saddle.

    Parameters
    ----------
    curvatures
        Its curvatures, translation and rotation projected out, ascending, in
        eV/Å².

    Returns
    -------
    bool
        True if the lowest is below ``-REACTION_MODE`` and the second is at
        least ``SECOND_MODE_RATIO`` of it.
    """
    lowest = curvatures[0]
    return bool(lowest < -REACTION_MODE and curvatures[1] >= SECOND_MODE_RATIO * lowest)


# A structure the model holds as a minimum has no atom with more than this
# force left, in eV/A (see ``is_minimum``): the tolerance the reference's
# transition states are converged to, and the saddle searches accept a saddle
# at. It judges where a relaxation ended, not how far it travelled. The MACE
# models end their reference minima with at most 5.3e-5 eV/A left, and a saddle
# endpoint that runs out of steps creeping along a soft torsion with up to
# 2.2e-4, while one whose atoms collapse onto each other carries more than
# 1 eV/A. A model run in float32 can stop with more: L-BFGS-B ends once the
# energy stops changing at that precision, which on molecules this size can
# leave 5e-3 to 2e-2 eV/A, so such a model may lose minima to its precision.
SETTLED_FORCE = 1e-2


def internal_curvatures(hessian: np.ndarray, atoms: Atoms) -> np.ndarray | None:
    """
    Get a structure's curvatures with translation and rotation projected out.

    Parameters
    ----------
    hessian
        The model's Cartesian Hessian at the structure, in eV/Å².
    atoms
        The structure.

    Returns
    -------
    numpy.ndarray | None
        Internal curvatures in eV/Å², ascending; None if the Hessian is not
        finite, as when the model could not evaluate the structure.
    """
    hessian = np.asarray(hessian, dtype=float)
    if not np.all(np.isfinite(hessian)):
        return None
    basis = internal_basis(atoms)
    return np.linalg.eigvalsh(basis.T @ (0.5 * (hessian + hessian.T)) @ basis)


def is_minimum(max_force: float, curvatures: np.ndarray | None) -> bool:
    """
    Get whether the model holds a structure as a minimum.

    topsearch's ``check_valid_minimum`` is not used. It looks at no force, and
    L-BFGS-B can report convergence with one left: on an atom it holds at a
    coordinate bound, whose outward force it projects away, or once the energy
    stops changing. At a bound the check accepts the structure without looking
    at all. Elsewhere it keeps translation and rotation in and ignores the six
    lowest eigenvalues, so a downhill direction as steep as -1 eV/Å² can hide
    among them once a little force lifts the rotations' curvatures off zero: a
    linear Ar3 chain under slight tension, nudged 1e-4 Å off its line, has two
    of -0.21 eV/Å² and passes it.

    A potential flat in every direction has no downhill direction either, but
    holds nothing in place: ml-peg's mock model, which is zero everywhere,
    would otherwise leave every reference minimum where it is, with no drift.

    Parameters
    ----------
    max_force
        Largest force on any atom, in eV/Å.
    curvatures
        Internal curvatures, ascending, in eV/Å², as ``internal_curvatures``
        gives them; None if the model's Hessian could not be taken.

    Returns
    -------
    bool
        True if no atom has more than ``SETTLED_FORCE`` left, no curvature is
        below ``-REACTION_MODE``, and some curvature is above ``REACTION_MODE``.
    """
    return bool(
        max_force <= SETTLED_FORCE
        and curvatures is not None
        and curvatures[0] >= -REACTION_MODE
        and curvatures[-1] > REACTION_MODE
    )


def reaction_overlap(atoms: Atoms) -> float:
    """
    Get the overlap with the DFT reaction coordinate, where the model has it.

    Counted only where ``has_reaction_mode``. Without its downhill condition
    the overlap is taken against a mode the model considers uphill, which credits
    it for agreeing about a reaction it does not believe has a barrier: on
    mace-off-23-L, malonaldehyde ts2_2_0 overlaps 0.99997 while the model's
    lowest eigenvalue there is +0.060. Including such structures would barely
    move the number, but it would then describe saddles the model does not
    have.

    Parameters
    ----------
    atoms
        A structure carrying the overlap and the paired eigenvalues.

    Returns
    -------
    float
        The overlap, or NaN where the model does not have the reaction mode or
        its Hessian failed.
    """
    if not has_reaction_mode(atoms):
        return np.nan
    return float(atoms.info.get("reaction_coordinate_overlap", np.nan))


def stiffness_vs_dft(atoms: Atoms) -> float:
    """
    Get how much stiffer than DFT the model's curvature is overall, in percent.

    From one factor relating the model's eigenvalues to the reference's: the
    least-squares slope through the origin, which weights each mode by the
    square of its reference eigenvalue and so is a statement about the stiff
    modes: on this reference the eigenvalues span four orders of magnitude, and
    the ten stiffest modes of aspirin carry 76% of the fit.

    Weighting every mode equally instead was tried and is worse. The softest
    modes have reference eigenvalues near zero -- 1.6% of them below
    0.05 eV/A^2 -- so a small absolute error becomes an enormous ratio, and the
    resulting statistic is governed by where the cutoff is put rather than by
    the model: on mace-off-23-L, over the soft half it reads 1.15 with no floor
    and 1.02 with a floor of 2 eV/A^2, while the stiff half holds at 1.000 to
    0.999 throughout. The ratio-weighted version measures the cutoff; this one
    measures the model.

    Parameters
    ----------
    atoms
        A structure carrying paired reference and model eigenvalues.

    Returns
    -------
    float
        The slope's distance from 1, in percent: 0 is agreement, and -0.1
        means 0.1% softer than DFT. NaN where the model's Hessian failed.
    """
    if hessian_failed(atoms):
        return np.nan
    reference = np.asarray(atoms.info["reference_eigenvalues"], dtype=float)
    model = np.asarray(atoms.info["model_eigenvalues"], dtype=float)
    # Real modes only. At a saddle the negative eigenvalue is the reaction
    # coordinate, which has its own metric, and leaving it here would put one
    # mode in two. It makes no difference to the metric -- the median slope
    # agrees to six decimals either way and a single structure's to three, since
    # its weight is typically under 1e-6 of the stiffest mode's (2.3e-3 at most,
    # at azobenzene ts0_1_0) -- so this is about the metrics not overlapping,
    # not about the number.
    real = reference > 0
    reference, model = reference[real], model[real]
    slope = np.dot(reference, model) / np.dot(reference, reference)
    return float(100.0 * (slope - 1.0))


def soft_mode_error(atoms: Atoms) -> float:
    """
    Get the model's curvature error on the softest modes, in absolute terms.

    Absolute rather than relative, because a ratio is unusable here. The
    softest modes have reference eigenvalues near zero -- paracetamol min00's
    lowest is 0.0026 eV/A^2 -- so mace-off-23-L's error of 0.05 eV/A^2 there,
    0.03% of the stiffest curvature (154 eV/A^2), reads as a factor of 20.
    Averaging such ratios produces a number that tracks wherever the near-zero
    modes are cut off: on mace-off-23-L, 1.22 with no floor against 1.02 at
    2 eV/A^2, so the ratio's deviation from 1 shrinks elevenfold, while the
    absolute error moves only from 0.072 to 0.093, as the higher floor moves the
    softest third onto stiffer modes.

    The softest third is taken because that is where a landscape lives: the
    torsions that decide barrier heights and whether two minima are distinct,
    rather than the X-H stretches that dominate a least-squares slope.

    Parameters
    ----------
    atoms
        A structure carrying paired reference and model eigenvalues.

    Returns
    -------
    float
        Median absolute eigenvalue error over the softest third, in eV/A^2.
        NaN where the model's Hessian failed.
    """
    if hessian_failed(atoms):
        return np.nan
    reference = np.asarray(atoms.info["reference_eigenvalues"], dtype=float)
    model = np.asarray(atoms.info["model_eigenvalues"], dtype=float)
    positive = reference > 0
    reference, model = reference[positive], model[positive]
    if reference.size < 3:
        return np.nan
    cutoff = np.percentile(reference, 33)
    softest = reference < cutoff
    if not softest.any():
        # Ties at the bottom put the 33rd percentile on the lowest value, so
        # the strict comparison selects nothing; take the tied modes instead.
        softest = reference <= cutoff
    return float(np.median(np.abs(model - reference)[softest]))


def reaction_curvature(atoms: Atoms) -> float:
    """
    Get how steeply the model falls away from the barrier top, against DFT.

    The negative eigenvalue is the curvature along the reaction coordinate.
    The Hessians are Cartesian, not mass-weighted, so it is a proxy for the
    imaginary frequency that enters the tunnelling correction and the
    transition state theory prefactor, not that frequency itself. A ratio is
    usable here, unlike for the soft modes, because the
    reference imaginary eigenvalue is rarely near zero: it ranges from -0.0045
    to -9.39 eV/A^2 (median -0.13), and only one barrier top, paracetamol
    ts2_3_2, is almost flat. The median over saddles does not follow a single
    extreme ratio.

    NaN unless ``has_reaction_mode``. Where the model does not have the
    reaction mode at the DFT geometry there is no barrier-top curvature to
    compare, and that is not a small disagreement but a statement that the
    model does not see this barrier top: ``saddle_agreements`` counts it as 0,
    and ``Reaction modes present`` counts how many there are.

    Parameters
    ----------
    atoms
        A structure carrying paired reference and model eigenvalues.

    Returns
    -------
    float
        Model imaginary eigenvalue over the reference one, 1 meaning
        agreement. NaN where the model does not have the reaction mode or its
        Hessian failed.
    """
    if not has_reaction_mode(atoms):
        return np.nan
    reference = np.asarray(atoms.info["reference_eigenvalues"], dtype=float)
    model = np.asarray(atoms.info["model_eigenvalues"], dtype=float)
    return float(model[0] / reference[0])


def ratio_agreement(ratio: float) -> float:
    """
    Get how close a model-over-DFT ratio is to 1, whichever way it errs.

    The fold ``min(r, 1/r)``, so a barrier top a factor of 2 too sharp and one
    a factor of 2 too flat both read 0.5. The raw ratio could not be scored
    directly: a score treats higher as better, which credited any curvature
    sharper than DFT's with full marks -- mace-mp-0a, 2.4 times too sharp,
    scored 1.0. Applied to each structure before the median, so a model that
    errs both ways cannot average out to look right.

    Parameters
    ----------
    ratio
        Model value over the reference value, positive or NaN.

    Returns
    -------
    float
        Between 0 and 1, 1 meaning agreement; NaN where the ratio is.
    """
    return min(ratio, 1.0 / ratio) if np.isfinite(ratio) else np.nan


def saddle_agreements(ratios: Sequence[float], kinds: Sequence[str]) -> np.ndarray:
    """
    Fold every saddle's curvature ratio, counting a missing reaction mode as 0.

    A saddle where the model does not have the reaction mode has no barrier top
    to compare, and it scores 0, the least agreement, rather than being left
    out: leaving it out would let a model that loses the reaction mode at its
    hardest saddles score better than one that keeps it. Minima drop out.

    Parameters
    ----------
    ratios
        Per-structure ratio from ``reaction_curvature``, NaN at minima and where
        the model does not have the reaction mode.
    kinds
        Each structure's kind, ``minimum`` or ``transition_state``.

    Returns
    -------
    numpy.ndarray
        One agreement per saddle, from 0 to 1.
    """
    return np.array(
        [
            ratio_agreement(ratio) if np.isfinite(ratio) else 0.0
            for ratio, kind in zip(ratios, kinds, strict=True)
            if kind == "transition_state"
        ]
    )


def internal_basis(atoms: Atoms) -> np.ndarray:
    """
    Build a basis spanning internal motion, excluding translation and rotation.

    Six modes sit at essentially zero curvature, and within that near-degenerate
    subspace the individual eigenvectors are arbitrary: comparing them one to
    one produces cosines near zero that look like total disagreement and mean
    nothing. Both Hessians are projected into this basis first, leaving 3N-6
    real modes. The same basis serves both because they share a geometry.

    Parameters
    ----------
    atoms
        The structure, whose masses place the centre of rotation.

    Returns
    -------
    numpy.ndarray
        Columns spanning internal motion.
    """
    positions = atoms.get_positions()
    shifted = positions - np.average(positions, axis=0, weights=atoms.get_masses())

    rigid = []
    for axis in range(3):
        translation = np.zeros_like(positions)
        translation[:, axis] = 1.0
        rigid.append(translation.flatten())
    for axis in range(3):
        unit = np.zeros(3)
        unit[axis] = 1.0
        rigid.append(np.cross(unit, shifted).flatten())

    basis, upper = np.linalg.qr(np.array(rigid).T)
    independent = basis[:, np.abs(np.diag(upper)) > 1e-8]
    left, singular, _ = np.linalg.svd(independent, full_matrices=True)
    return left[:, (singular > 1e-8).sum() :]


def match_modes(
    reference: np.ndarray, model: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pair every reference mode with a model mode, one to one, by overlap.

    Parameters
    ----------
    reference
        Reference eigenvectors as columns.
    model
        Model eigenvectors as columns.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The matched overlap for each reference mode, and the model mode index
        it was matched to.
    """
    overlap = np.abs(reference.T @ model)
    rows, columns = linear_sum_assignment(-overlap)
    matched = np.zeros(reference.shape[1])
    partner = np.zeros(reference.shape[1], dtype=int)
    matched[rows] = overlap[rows, columns]
    partner[rows] = columns
    return matched, partner


def compare_hessians(
    reference_hessian: np.ndarray, model_hessian: np.ndarray, atoms: Atoms
) -> dict:
    """
    Compare a model's Hessian with the reference one at the same structure.

    Both are projected onto internal motion and diagonalised, and each reference
    mode is paired with the model mode pointing most nearly the same way. The
    model's eigenvalues are reported in that pairing, so the per-structure
    metrics compare like with like.

    Parameters
    ----------
    reference_hessian
        The reference Cartesian Hessian, in eV/A^2.
    model_hessian
        The model's Cartesian Hessian at the same geometry, in eV/A^2.
    atoms
        The structure, with ``kind`` in its info.

    Returns
    -------
    dict
        The median and smallest matched overlaps, the reference eigenvalues and
        the model's paired with them, how many of each are negative, and the
        overlap of the reference's lowest mode with its match at a transition
        state (NaN at a minimum).
    """
    basis = internal_basis(atoms)
    ref_values, ref_vectors = np.linalg.eigh(basis.T @ reference_hessian @ basis)
    model_values, model_vectors = np.linalg.eigh(basis.T @ model_hessian @ basis)
    matched, partner = match_modes(ref_vectors, model_vectors)
    return {
        "mode_overlap_median": float(np.median(matched)),
        "mode_overlap_min": float(matched.min()),
        "reference_eigenvalues": ref_values,
        "model_eigenvalues": model_values[partner],
        "n_negative_reference": int((ref_values < 0).sum()),
        "n_negative_model": int((model_values < 0).sum()),
        "reaction_coordinate_overlap": (
            float(matched[0]) if atoms.info["kind"] == "transition_state" else np.nan
        ),
    }
