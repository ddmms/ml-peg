"""
Read one model's stationary point outputs by structure id.

``read_by_id`` reads a model's records of one kind, and ``complete_records``
returns them in the reference's order only if they are exactly the reference's
structures, each present once, no others, and each carrying the fields its
metrics read, none of them infinite. Otherwise each returns None, with a
warning, so that a model's incomplete outputs are never scored on the subset
that happens to exist, and a gap cannot shift one structure's value onto
another.

The reference is itself a set of outputs, the mock's, so ``check_reference_counts``
checks it against Landscape17's per-molecule counts first.

A complete set of records can still hold structures the protocol did not reach,
recorded with a NaN drift; ``drift_summary`` counts those against the model. One
where the model raised is no result either way: ``converged_fraction``,
``drift_metric`` and ``connectivity_fraction`` are NaN for a model that raised
in a stage they depend on. ``connectivity_fraction`` also leaves out the
saddles whose connection no search can be expected to show, and counts a
connection only from a saddle that stayed within ``SAME_STRUCTURE`` of the
reference's.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from warnings import warn

from ase import Atoms
from ase.io import read
import numpy as np

# Landscape17 v3, at the OMol25 level of theory, per molecule, as its min.data
# and ts.data list it.
LANDSCAPE17_MINIMA = {
    "aspirin": 11,
    "azobenzene": 2,
    "ethanol": 2,
    "malonaldehyde": 3,
    "paracetamol": 4,
    "salicylic_acid": 7,
}
LANDSCAPE17_TRANSITION_STATES = {
    "aspirin": 37,
    "azobenzene": 4,
    "ethanol": 2,
    "malonaldehyde": 4,
    "paracetamol": 9,
    "salicylic_acid": 11,
}
# Below this RMSD two structures are treated as the same one: a descent's
# endpoint and the reference minimum it reached, and a reconverged saddle and the
# reference saddle it started from (see ``connectivity_fraction``).
SAME_STRUCTURE = 0.3
# The stages the calculation records in a structure's ``error`` when the model
# raised there, "none" where it did not: relaxing a reference minimum, searching
# for a reference saddle, and descending from a saddle found to its minima.
RELAXATION, SEARCH, CONNECTIVITY = "relaxation", "search", "connectivity"


def structure_id(molecule: str, label: str) -> str:
    """
    Get a structure's id: its molecule and label, joined.

    The label alone is not unique, since ``min00`` exists once per molecule.

    Parameters
    ----------
    molecule
        Molecule key.
    label
        Structure label within the molecule.

    Returns
    -------
    str
        The id.
    """
    return f"{molecule}_{label}"


def read_by_id(directory: Path, pattern: str) -> dict[str, Atoms] | None:
    """
    Read every record in one model's files of one kind, by structure id.

    Parameters
    ----------
    directory
        The model's output directory.
    pattern
        Glob matching the files.

    Returns
    -------
    dict[str, ase.atoms.Atoms] | None
        The records in file order, empty if no file matches; None, with a
        warning, if a file cannot be read or a structure appears twice.
    """
    records: dict[str, Atoms] = {}
    for path in sorted(directory.glob(pattern)):
        try:
            for atoms in read(path, index=":"):
                key = structure_id(atoms.info["molecule"], atoms.info["label"])
                if key in records:
                    raise ValueError(f"{key} appears twice")
                records[key] = atoms
        except Exception as exc:
            warn(f"Could not read {path}: {exc}", stacklevel=2)
            return None
    return records


def complete_records(
    found: dict[str, Atoms] | None,
    expected: list[str],
    description: str,
    required: Sequence[str] = (),
) -> tuple[Atoms, ...] | None:
    """
    Put one model's records in the reference's order, if they match it exactly.

    Parameters
    ----------
    found
        The model's records by id, or None if they could not be read.
    expected
        Every reference structure's id, in the order to return them.
    description
        The model and the kind of output, for the warning.
    required
        Fields every record must carry, in its info or its per-atom arrays:
        those the metrics built on the records read.

    Returns
    -------
    tuple[ase.atoms.Atoms, ...] | None
        One record per expected id; None, with a warning, if any is missing, a
        record is not in the reference, which would mean the reference itself
        is incomplete, or a record lacks a required field, as one written by
        an older protocol can, or holds an infinite value in one. NaN is how a
        failure is recorded, and is kept; an infinite value would make the
        shared RMSE raise, stopping the analysis for every model.
    """
    if found is None:
        return None
    reference = set(expected)
    missing = [key for key in expected if key not in found]
    unexpected = [key for key in found if key not in reference]
    if missing or unexpected:
        warn(
            f"{description}: {len(missing)} of {len(expected)} structures missing "
            f"and {len(unexpected)} not in the reference, such as "
            f"{(missing or unexpected)[0]}; the metrics built on them are NaN",
            stacklevel=2,
        )
        return None
    for key in expected:
        atoms = found[key]
        absent = [f for f in required if f not in atoms.info and f not in atoms.arrays]
        if absent:
            warn(
                f"{description}: {key} lacks {', '.join(absent)}; "
                "the metrics built on these records are NaN",
                stacklevel=2,
            )
            return None
        infinite = [
            f for f in required if _infinite(atoms.info.get(f, atoms.arrays.get(f)))
        ]
        if infinite:
            warn(
                f"{description}: {key} has an infinite {', '.join(infinite)}; "
                "the metrics built on these records are NaN",
                stacklevel=2,
            )
            return None
    return tuple(found[key] for key in expected)


def _infinite(value: object) -> bool:
    """
    Get whether a field holds an infinite number.

    Parameters
    ----------
    value
        The field: a number, an array, or text.

    Returns
    -------
    bool
        True if any element is infinite; False for text.
    """
    try:
        return bool(np.isinf(value).any())
    except TypeError:
        return False


def raised(records: Sequence[Atoms], stages: Collection[str]) -> bool:
    """
    Get whether the model raised at any record in one of the given stages.

    The calculation records the stage that raised in each record's ``error``,
    "none" where nothing did. An error is not a result: the metrics it touches
    are NaN, rather than counting the structure as one the model failed.

    Parameters
    ----------
    records
        One model's records of one kind.
    stages
        The stages whose errors count.

    Returns
    -------
    bool
        True if any record's ``error`` is one of ``stages``.
    """
    return any(atoms.info["error"] in stages for atoms in records)


def check_reference_counts(
    records: dict[str, Atoms], expected: dict[str, int], description: str
) -> None:
    """
    Check the reference holds the expected number of records of each molecule.

    ``complete_records`` compares a model with the reference only, so it cannot
    notice a reference short of what the model is short of too: that model
    would be scored on the rest. Only the counts are checked, not the labels.

    Parameters
    ----------
    records
        The reference's records by structure id.
    expected
        How many records each molecule should have.
    description
        What the records are, to begin the error with.

    Raises
    ------
    RuntimeError
        If a molecule has a different number of records, or is not expected.
    """
    found = Counter(atoms.info["molecule"] for atoms in records.values())
    wrong = [
        f"{molecule} has {found[molecule]} of {count}"
        for molecule, count in expected.items()
        if found[molecule] != count
    ]
    wrong += [
        f"{molecule} is not in it" for molecule in found if molecule not in expected
    ]
    if wrong:
        raise RuntimeError(
            f"{description} differ from the expected counts: {'; '.join(wrong)}. "
            "Please rerun the mock calculation."
        )


def converged_fraction(records: Sequence[Atoms], stage: str) -> float:
    """
    Get the fraction of a model's reference structures its reconvergence reached.

    One reached records a drift, and one not reached a NaN one (see
    ``drift_summary``). A structure where the model raised in ``stage`` was
    neither, so the fraction is then NaN rather than counting it as not reached.

    Parameters
    ----------
    records
        One model's records of one kind, each carrying ``drift`` and ``error``.
    stage
        The stage whose errors void the fraction: ``RELAXATION`` for minima,
        ``SEARCH`` for saddles.

    Returns
    -------
    float
        The fraction; NaN if the model raised in ``stage`` anywhere.
    """
    if raised(records, (stage,)):
        return np.nan
    return float(np.mean([np.isfinite(atoms.info["drift"]) for atoms in records]))


def drift_metric(
    records: Sequence[Atoms],
    stage: str,
    statistic: Callable[[np.ndarray], float],
    cap: float,
    failed: float,
) -> float:
    """
    Summarise a model's drift, unless it raised somewhere in ``stage``.

    Parameters
    ----------
    records
        One model's records of one kind, each carrying ``drift`` and ``error``.
    stage
        The stage whose errors void the summary, as for ``converged_fraction``.
    statistic
        The summary to take, such as ``numpy.median``.
    cap
        The drift metrics' bad threshold, in Å.
    failed
        What a structure not reached counts as, in Å.

    Returns
    -------
    float
        ``drift_summary`` of the drifts; NaN if the model raised in ``stage``.
    """
    if raised(records, (stage,)):
        return np.nan
    drifts = [atoms.info["drift"] for atoms in records]
    return drift_summary(drifts, statistic, cap, failed)


def drift_summary(
    drifts: Sequence[float],
    statistic: Callable[[np.ndarray], float],
    cap: float,
    failed: float,
) -> float:
    """
    Summarise a model's drift over every reference structure, failures included.

    Each drift is capped at ``cap``, and each NaN -- a relaxation or search that
    did not converge -- counts as ``failed``, above the cap.
    Leaving failures out instead would let a model drop its worst structures
    from the percentiles by failing them. This way a failure is always the
    largest value, so failing never improves the summary, and a summary above
    ``cap`` can only come from failures.

    Parameters
    ----------
    drifts
        Per-structure drift, NaN where the structure was not reached.
    statistic
        The summary to take, such as ``numpy.median``.
    cap
        The drift metrics' bad threshold, in Å.
    failed
        What a structure not reached counts as, in Å.

    Returns
    -------
    float
        The summary over every structure.

    Raises
    ------
    ValueError
        If ``failed`` is not above ``cap``.
    """
    if not failed > cap:
        raise ValueError(f"A failure ({failed}) must count above the cap ({cap}).")
    values = np.asarray(drifts, dtype=float)
    reached = np.isfinite(values)
    return float(statistic(np.where(reached, np.minimum(values, cap), failed)))


def connectivity_fraction(
    records: Sequence[Atoms], excluded: frozenset[tuple[str, str]]
) -> float:
    """
    Get the fraction of saddles whose connection the model preserves.

    Over every saddle record but those excluded, which count neither way. A
    record's ``connectivity_preserved`` says that the descents from the
    model's saddle reached the reference saddle's two minima. That preserves
    the reference's connection only if the saddle is still the reference's,
    within ``SAME_STRUCTURE`` of it, as a saddle must be in the landscape
    search to be matched at all. One further away is another transition
    state, which may join the same two minima by another path.

    A saddle where the model raised, in the search or at its endpoints, has no
    known connection, so the fraction is NaN rather than counting it as lost.

    Parameters
    ----------
    records
        One model's saddle records, each carrying its ``molecule``, ``label``,
        ``connectivity_preserved``, ``drift`` and ``error``.
    excluded
        ``(molecule, label)`` of each saddle to leave out.

    Returns
    -------
    float
        The fraction of the remaining saddles; NaN if the model raised at any.
    """
    kept = [
        atoms
        for atoms in records
        if (atoms.info["molecule"], atoms.info["label"]) not in excluded
    ]
    if raised(kept, (SEARCH, CONNECTIVITY)):
        return np.nan
    return float(
        np.mean(
            [
                bool(atoms.info["connectivity_preserved"])
                and atoms.info["drift"] < SAME_STRUCTURE
                for atoms in kept
            ]
        )
    )
