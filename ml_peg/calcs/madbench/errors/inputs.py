"""Input identity and dataset manifest shared by calculation and scoring."""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
import re
from typing import Any

from ase import Atoms
import numpy as np

S3_KEY = "inputs/madbench/errors/errors.zip"
S3_FILENAME = "madbench-matched-v1.zip"

# top folder inside the archive
ARCHIVE_ROOT = "madbench"

DATASET_ID = re.compile(r"[A-Za-z0-9_-]+")


def structure_key(atoms: Atoms) -> bytes:
    """
    Get a key that is equal only for identical model inputs.

    Parameters
    ----------
    atoms
        Structure of one labelled frame.

    Returns
    -------
    bytes
        Atomic numbers, cell, positions and periodic boundary conditions.
    """
    # the prefix keeps saved keys valid
    # adding 0.0 maps -0.0 to 0.0
    return b"[]" + b"".join(
        np.ascontiguousarray(array, dtype=dtype).tobytes()
        for array, dtype in (
            (atoms.numbers, "<i8"),
            (atoms.cell.array + 0.0, "<f8"),
            (atoms.positions + 0.0, "<f8"),
            (atoms.pbc, "?"),
        )
    )


def load_datasets(data_root: Path) -> list[dict[str, Any]]:
    """
    Read the datasets listed in the archive.

    Parameters
    ----------
    data_root
        Directory of the extracted archive, holding datasets.json.

    Returns
    -------
    list[dict[str, Any]]
        Each dataset with its id, label and frame classes.
    """
    datasets = json.loads((data_root / "datasets.json").read_text())["datasets"]
    ids = [dataset["id"] for dataset in datasets]

    for dataset in datasets:
        # the app data of a dataset must not replace the manifest
        if (
            not isinstance(dataset["id"], str)
            or not DATASET_ID.fullmatch(dataset["id"])
            or dataset["id"] == "datasets"
        ):
            raise ValueError(f"invalid dataset id: {dataset['id']!r}")
        if not dataset.get("classes"):
            raise ValueError(f"dataset {dataset['id']} lists no frame classes")

    if len(set(ids)) != len(ids):
        raise ValueError(f"repeated dataset ids: {ids}")

    return datasets


def prediction_rows(path: Path) -> Iterator[dict]:
    """
    Read the rows of a predictions file.

    Parameters
    ----------
    path
        JSON lines file of one model and dataset.

    Yields
    ------
    dict
        Each complete row. A cut final line, left by an interrupted run, is skipped.
    """
    with path.open("rb") as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if line.endswith(b"\n"):
                    raise
