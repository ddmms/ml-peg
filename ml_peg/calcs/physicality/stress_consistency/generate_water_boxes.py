"""
Generate the water boxes of the stress consistency physicality test.

Packmol places molecules differently across versions even with the same seed,
and the RDKit geometry of the water molecule changes slightly across versions, so
the boxes are generated once with this script and stored in the ML-PEG S3 bucket.
Every calculation downloads the stored boxes, so all models see identical
structures wherever they run.

Run with ``uv run python -m
ml_peg.calcs.physicality.stress_consistency.generate_water_boxes`` to write
`stress_consistency/water_boxes.extxyz` in the current directory, zip the
`stress_consistency` directory into `stress_consistency.zip`, then upload it with
``ml_peg upload --key inputs/physicality/stress_consistency/stress_consistency.zip
--filename stress_consistency.zip --credentials credentials.json``. Regenerate the
boxes only to change the structures: upload them under a new key, so existing
results stay reproducible, and bump `CALC_VERSION` in `calc_stress_consistency`.
"""

from __future__ import annotations

from pathlib import Path

from ase import Atoms
from ase.io import write
import molify
import numpy as np

from ml_peg.calcs.utils.strain import strained

# Location of the zipped boxes in the ML-PEG S3 bucket, and the name of the archive.
# The archive is named after the benchmark so that it cannot collide with the data
# of another benchmark in the shared download cache.
S3_KEY = "inputs/physicality/stress_consistency/stress_consistency.zip"
S3_FILENAME = "stress_consistency.zip"

# Path of the boxes within the archive
WATER_BOXES_PATH = Path("stress_consistency") / "water_boxes.extxyz"

# Several independently packed boxes average over where individual atom pairs
# happen to sit, for example relative to a model's cutoff.
N_WATER_BOXES = 6
STRUCTURE_NAMES = [f"water_box_{index}" for index in range(N_WATER_BOXES)]
N_MOLECULES = 27
DENSITY = 1000  # kg/m^3

# Every box is deformed by a fixed, seeded, generic strain and its atoms are
# rattled. The strain gives a sizeable stress, so the relative stress residual is
# well defined, and the rattle breaks the site symmetries. The generic strain also
# makes every cell triclinic, exercising neighbour-list construction in skewed
# cells, as in variable-cell relaxations.
PRESTRAIN_MAGNITUDE = 0.02
RATTLE_STDEV = 0.03
SEED = 42


def prepared(struct: Atoms, seed: int) -> Atoms:
    """
    Get a generically strained and rattled copy of a periodic structure.

    Parameters
    ----------
    struct
        Periodic structure to prepare. Not modified.
    seed
        Seed of the random strain and rattle.

    Returns
    -------
    Atoms
        Prepared copy of `struct`.
    """
    rng = np.random.default_rng(seed)
    random_matrix = rng.uniform(-1.0, 1.0, size=(3, 3))
    prestrain = PRESTRAIN_MAGNITUDE * (random_matrix + random_matrix.T) / 2
    struct = strained(struct, prestrain)
    struct.rattle(stdev=RATTLE_STDEV, seed=seed)
    return struct


def water_box(seed: int) -> Atoms:
    """
    Build a periodic box of liquid water at 1 g/cm3 with packmol.

    Parameters
    ----------
    seed
        Packmol seed.

    Returns
    -------
    Atoms
        27 H2O molecules in a cubic box of 9.31 Å.
    """
    box = molify.pack(
        data=[[molify.smiles2atoms("O")]],
        counts=[N_MOLECULES],
        density=DENSITY,
        seed=seed,
    )
    # Keep only the structure, not the connectivity metadata molify attaches
    return Atoms(box.numbers, positions=box.positions, cell=box.cell, pbc=True)


def water_boxes() -> list[Atoms]:
    """
    Build the prepared water boxes, each named by info "name".

    Returns
    -------
    list[Atoms]
        Strained, rattled water boxes.
    """
    boxes = []
    for index, name in enumerate(STRUCTURE_NAMES):
        box = prepared(water_box(SEED + index), SEED + index)
        box.info["name"] = name
        boxes.append(box)
    return boxes


if __name__ == "__main__":
    WATER_BOXES_PATH.parent.mkdir(exist_ok=True)
    write(WATER_BOXES_PATH, water_boxes())
