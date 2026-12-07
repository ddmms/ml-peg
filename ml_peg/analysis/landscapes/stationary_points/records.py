"""
Read one model's stationary point outputs by structure id.

``read_by_id`` reads a model's records of one kind, and ``complete_records``
returns them in the reference's order only if they are exactly the reference's
structures: each present once, and no others. Otherwise each returns None, with
a warning, so that a model's incomplete outputs are never scored on the subset
that happens to exist, and a gap cannot shift one structure's value onto another.

The reference is itself a set of outputs, the mock's, so ``check_reference_counts``
checks it against Landscape17 v2's per-molecule counts first.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from warnings import warn

from ase import Atoms
from ase.io import read

# Landscape17 v2 per molecule, as its min.data, ts.data and SteepestDescent
# folders list it.
LANDSCAPE17_V2_MINIMA = {
    "aspirin": 11,
    "azobenzene": 2,
    "ethanol": 2,
    "malonaldehyde": 2,
    "paracetamol": 4,
    "salicylic_acid": 7,
}
LANDSCAPE17_V2_TRANSITION_STATES = {
    "aspirin": 37,
    "azobenzene": 4,
    "ethanol": 2,
    "malonaldehyde": 4,
    "paracetamol": 9,
    "salicylic_acid": 11,
}
LANDSCAPE17_V2_PATH_FRAMES = {
    "aspirin": 6944,
    "azobenzene": 608,
    "ethanol": 123,
    "malonaldehyde": 414,
    "paracetamol": 1869,
    "salicylic_acid": 1215,
}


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
    found: dict[str, Atoms] | None, expected: list[str], description: str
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

    Returns
    -------
    tuple[ase.atoms.Atoms, ...] | None
        One record per expected id; None, with a warning, if any is missing or
        a record is not in the reference, which would mean the reference
        itself is incomplete.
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
    return tuple(found[key] for key in expected)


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
            f"{description} differ from Landscape17 v2: {'; '.join(wrong)}. "
            "Please rerun the mock calculation."
        )
