"""Run calculations for low-dimensional (2D/1D) crystal relaxation benchmark."""

from __future__ import annotations

import bz2
from copy import copy
import json
from pathlib import Path
import random
from typing import Any
import urllib.request
from warnings import warn

from ase import Atoms
from ase.io import write as ase_write
from ase.spacegroup.symmetrize import refine_symmetry
from janus_core.calculations.geom_opt import GeomOpt
import numpy as np
import pandas as pd
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.io.ase import AseAtomsAdaptor
import pytest
from tqdm import tqdm

from ml_peg.calcs.utils.utils import BENCHMARK_DATA_DIR
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

# URLs for Alexandria database
ALEXANDRIA_URLS = {
    "2D": "https://alexandria.icams.rub.de/data/pbe_2d",
    "1D": "https://alexandria.icams.rub.de/data/pbe_1d",
}

# Default data files for each dimensionality (list of files)
DEFAULT_DATA_FILES: dict[str, list[str]] = {
    "2D": ["alexandria_2d_001.json.bz2", "alexandria_2d_000.json.bz2"],
    "1D": ["alexandria_1d_000.json.bz2"],
}

# Local cache directory for downloaded data
DATA_PATH = BENCHMARK_DATA_DIR / "low_dimensional_relaxation"
OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 2

# Relaxation parameters
FMAX = 0.0002  # eV/A - tight convergence
MAX_STEPS = 500
RANDOM_SEED = 42

# Number of structures to use for testing
N_STRUCTURES = 3000

# Vacuum padding for non-periodic directions (Angstrom)
VACUUM_PADDING = 100.0

# Lattice vectors along non-periodic (vacuum) directions. Alexandria 2D layers lie in
# the a-b plane, while 1D chains run along c, with vacuum along a and b.
VACUUM_AXES = {"2D": (2,), "1D": (0, 1)}
CHAIN_AXIS = 2

# All Alexandria 1D structures have at least 15 Å along both vacuum directions
MIN_CHAIN_VACUUM = 14.9

# Dimensionality configurations
# For 2D: mask allows in-plane cell relaxation only (fix z)
# For 1D: mask allows along-chain relaxation only (fix x and y)
CELL_MASKS = {
    "2D": np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=bool),
    "1D": np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=bool),
}


def download_data(dimensionality: str, filename: str) -> Path:
    """
    Download a single structure data file from Alexandria database if not cached.

    Parameters
    ----------
    dimensionality
        Either "2D" or "1D".
    filename
        Name of the file to download.

    Returns
    -------
    Path
        Path to the downloaded/cached file.
    """
    DATA_PATH.mkdir(parents=True, exist_ok=True)
    local_path = DATA_PATH / filename

    if not local_path.exists():
        url = f"{ALEXANDRIA_URLS[dimensionality]}/{filename}"
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, local_path)
        print(f"Downloaded to {local_path}")

    return local_path


def download_all_data(
    dimensionality: str, filenames: list[str] | None = None
) -> list[Path]:
    """
    Download all structure data files for a dimensionality.

    Parameters
    ----------
    dimensionality
        Either "2D" or "1D".
    filenames
        List of filenames to download. If None, uses defaults for dimensionality.

    Returns
    -------
    list[Path]
        Paths to the downloaded/cached files.
    """
    if filenames is None:
        filenames = DEFAULT_DATA_FILES[dimensionality]

    return [download_data(dimensionality, f) for f in filenames]


def get_area_per_atom(atoms: Atoms) -> float:
    """
    Calculate the in-plane area per atom for 2D structures.

    For 2D materials, the area is calculated as a x b x sin(gamma),
    where a and b are the in-plane lattice vectors.

    Parameters
    ----------
    atoms
        ASE Atoms object.

    Returns
    -------
    float
        In-plane area per atom in Å².
    """
    cell = atoms.get_cell()
    # Calculate cross product of first two lattice vectors (in-plane)
    a = cell[0]
    b = cell[1]
    area = np.linalg.norm(np.cross(a, b))
    return area / len(atoms)


def get_length_per_atom(atoms: Atoms) -> float:
    """
    Calculate the chain length per atom for 1D structures.

    For 1D materials, the length is the magnitude of the third lattice vector,
    which is the chain direction in the Alexandria 1D dataset.

    Parameters
    ----------
    atoms
        ASE Atoms object.

    Returns
    -------
    float
        Chain length per atom in Å.
    """
    cell = atoms.get_cell()
    length = np.linalg.norm(cell[CHAIN_AXIS])
    return length / len(atoms)


def check_chain_axis(atoms: Atoms, mat_id: str) -> None:
    """
    Check the vacuum directions of a 1D structure are long enough to be vacuum.

    This guards against the chain running along a different axis to `CHAIN_AXIS`, in
    which case padding would pull the chain apart.

    Parameters
    ----------
    atoms
        ASE Atoms object, before padding.
    mat_id
        Material identifier, used in the error message.

    Raises
    ------
    ValueError
        If any vacuum lattice vector is shorter than `MIN_CHAIN_VACUUM`.
    """
    lengths = atoms.cell.lengths()
    if min(lengths[axis] for axis in VACUUM_AXES["1D"]) < MIN_CHAIN_VACUUM:
        raise ValueError(
            f"{mat_id}: expected a 1D chain along c, with vacuum along a and b, but "
            f"cell lengths are {lengths.round(2).tolist()} Å"
        )


def make_contiguous(atoms: Atoms, axis: int) -> None:
    """
    Translate atoms by a lattice vector so none are split across a cell boundary.

    The largest empty gap along the axis is taken as the vacuum. If it lies inside the
    cell, atoms above it are moved down by one lattice vector. Atoms are modified in
    place, and are unchanged if the vacuum already spans the cell boundary.

    Parameters
    ----------
    atoms
        ASE Atoms object.
    axis
        Index of the lattice vector to make atoms contiguous along.
    """
    cell = np.array(atoms.get_cell())
    if len(atoms) < 2 or np.linalg.norm(cell[axis]) == 0:
        return

    scaled = atoms.get_scaled_positions(wrap=False)[:, axis]
    ordered = np.sort(scaled)
    gaps = np.diff(ordered)
    largest = np.argmax(gaps)
    boundary_gap = ordered[0] + 1 - ordered[-1]

    if gaps[largest] > boundary_gap:
        atoms.positions[scaled > ordered[largest]] -= cell[axis]


def set_vacuum_padding(
    atoms: Atoms, dimensionality: str, vacuum: float = VACUUM_PADDING
) -> Atoms:
    """
    Set lattice constants in non-periodic directions to specified vacuum padding.

    For 2D materials, sets the c lattice vector magnitude to the vacuum value.
    For 1D materials, sets both a and b lattice vector magnitudes to the vacuum value.
    The direction of each lattice vector is preserved. Atoms are first made contiguous
    across the vacuum directions, so that padding does not split structures that
    straddle a cell boundary.

    Parameters
    ----------
    atoms
        ASE Atoms object.
    dimensionality
        Either "2D" or "1D".
    vacuum
        Target length for non-periodic lattice vectors in Angstrom.

    Returns
    -------
    Atoms
        Modified atoms object with updated cell.
    """
    cell = np.array(atoms.get_cell())

    for axis in VACUUM_AXES[dimensionality]:
        make_contiguous(atoms, axis)
        norm = np.linalg.norm(cell[axis])
        # If the lattice vector is zero, set it along the Cartesian axis
        direction = cell[axis] / norm if norm > 0 else np.eye(3)[axis]
        cell[axis] = direction * vacuum

    atoms.set_cell(cell, scale_atoms=False)
    return atoms


def load_structures(
    dimensionality: str = "2D",
    filenames: list[str] | None = None,
    n_structures: int = N_STRUCTURES,
) -> list[dict]:
    """
    Load structures from Alexandria database.

    Downloads data if not already cached locally. When multiple files are provided,
    structures are pooled together and randomly sampled from the combined set.

    Parameters
    ----------
    dimensionality
        Either "2D" or "1D".
    filenames
        List of data filenames to load. If None, uses defaults for dimensionality.
    n_structures
        Number of structures to load. Default is N_STRUCTURES.

    Returns
    -------
    list[dict]
        List of structure dictionaries with atoms, mat_id, and reference values.
    """
    json_paths = download_all_data(dimensionality, filenames)

    # Load all entries from all files
    all_entries = []
    for json_path in json_paths:
        with bz2.open(json_path, "rt") as f:
            data = json.load(f)
        all_entries.extend(data["entries"])

    if n_structures > len(all_entries):
        n_structures = len(all_entries)
        print(f"Only {len(all_entries)} structures available, using all of them")

    rng = random.Random(RANDOM_SEED)
    selected_indices = sorted(rng.sample(range(len(all_entries)), k=n_structures))

    adaptor = AseAtomsAdaptor()
    structures = []

    for idx in selected_indices:
        entry_dict = all_entries[idx]
        entry = ComputedStructureEntry.from_dict(entry_dict)
        mat_id = entry.data.get("mat_id", f"struct_{idx}")

        atoms = adaptor.get_atoms(entry.structure)
        n_atoms = len(entry.structure)

        struct_data = {
            "mat_id": mat_id,
            "atoms": atoms,
            "ref_energy_per_atom": entry.energy / n_atoms,
        }

        # Use appropriate geometric metric based on dimensionality
        if dimensionality == "2D":
            struct_data["ref_area_per_atom"] = get_area_per_atom(atoms)
        else:  # 1D
            check_chain_axis(atoms, mat_id)
            struct_data["ref_length_per_atom"] = get_length_per_atom(atoms)

        structures.append(struct_data)

    return structures


def relax_low_dimensional(
    atoms: Atoms,
    dimensionality: str = "2D",
    fmax: float = FMAX,
    max_steps: int = MAX_STEPS,
) -> tuple[Atoms | None, bool, float | None, float | None]:
    """
    Relax low-dimensional structure with cell mask to constrain relaxation.

    Parameters
    ----------
    atoms
        ASE Atoms object with calculator attached.
    dimensionality
        Either "2D" or "1D".
    fmax
        Maximum force tolerance in eV/A.
    max_steps
        Maximum number of optimization steps.

    Returns
    -------
    tuple[Atoms | None, bool, float | None, float | None]
        Final relaxed atoms (or None if the calculator raised), convergence
        status, energy per atom (or None if not extractable), and the final
        max-absolute-force component (or None if no relaxation completed).
    """
    relaxed = None
    max_force = None
    try:
        converged = False
        counter = 0
        # repeat up to 3 times if not converged
        while counter < 3 and not converged:
            geom_opt = GeomOpt(
                struct=atoms,
                fmax=fmax,
                steps=max_steps,
                # Use cell mask to constrain relaxation to appropriate dimensions
                filter_kwargs={"mask": CELL_MASKS[dimensionality]},
            )
            geom_opt.run()
            relaxed = geom_opt.struct
            # assess forces to determine convergence
            max_force = float(np.abs(relaxed.get_forces()).max())
            if max_force < fmax:
                converged = True
            counter += 1
            atoms = relaxed
    except Exception as exc:
        warn(f"Relaxation failed: {exc}", stacklevel=2)
        return None, False, np.nan, None

    if relaxed is None:
        return None, False, np.nan, max_force

    try:
        energy_per_atom = relaxed.get_potential_energy() / len(relaxed)
    except Exception as exc:
        warn(
            f"Error calculating energy: {exc}",
            stacklevel=2,
        )
        energy_per_atom = np.nan
    return relaxed, converged, energy_per_atom, max_force


DIMENSIONALITIES = ["2D", "1D"]


@pytest.mark.very_slow
@pytest.mark.parametrize("mlip", MODELS.items())
@pytest.mark.parametrize("dimensionality", DIMENSIONALITIES)
def test_low_dimensional_relaxation(mlip: tuple[str, Any], dimensionality: str) -> None:
    """
    Run low-dimensional relaxation benchmark.

    Parameters
    ----------
    mlip
        Tuple of model name and model object.
    dimensionality
        Either "2D" or "1D".
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")

    # Load structures (downloads from Alexandria if not cached)
    structures = load_structures(dimensionality)

    results = []
    for struct_data in tqdm(
        structures, desc=f"{model_name} {dimensionality}", leave=False
    ):
        atoms = struct_data["atoms"].copy()
        # Symmetrize structure before relaxation
        refine_symmetry(atoms)
        # Set vacuum padding in non-periodic directions
        atoms = set_vacuum_padding(atoms, dimensionality)
        atoms.calc = copy(calc)
        atoms.info.setdefault("charge", 0)
        atoms.info.setdefault("spin", 1)
        mat_id = struct_data["mat_id"]

        relaxed_atoms, converged, energy_per_atom, max_force = relax_low_dimensional(
            atoms, dimensionality
        )

        result = {
            "mat_id": mat_id,
            "dimensionality": dimensionality,
            "ref_energy_per_atom": struct_data["ref_energy_per_atom"],
            "pred_energy_per_atom": energy_per_atom,
            "converged": converged,
            "max_force": max_force,
            "relaxed_atoms": relaxed_atoms,
        }

        # Add dimension-specific geometric metrics
        if dimensionality == "2D":
            result["ref_area_per_atom"] = struct_data["ref_area_per_atom"]
            result["pred_area_per_atom"] = (
                get_area_per_atom(relaxed_atoms) if relaxed_atoms is not None else None
            )
        else:  # 1D
            result["ref_length_per_atom"] = struct_data["ref_length_per_atom"]
            result["pred_length_per_atom"] = (
                get_length_per_atom(relaxed_atoms)
                if relaxed_atoms is not None
                else None
            )

        if relaxed_atoms is not None:
            relaxed_atoms.info["mat_id"] = mat_id
            relaxed_atoms.info["dimensionality"] = dimensionality
            relaxed_atoms.info["converged"] = bool(converged)
            if max_force is not None:
                relaxed_atoms.info["max_force"] = float(max_force)
            relaxed_atoms.info["ref_energy_per_atom"] = result["ref_energy_per_atom"]
            if result["pred_energy_per_atom"] is not None:
                relaxed_atoms.info["pred_energy_per_atom"] = result[
                    "pred_energy_per_atom"
                ]
            if dimensionality == "2D":
                relaxed_atoms.info["ref_area_per_atom"] = result["ref_area_per_atom"]
                if result["pred_area_per_atom"] is not None:
                    relaxed_atoms.info["pred_area_per_atom"] = result[
                        "pred_area_per_atom"
                    ]
            else:
                relaxed_atoms.info["ref_length_per_atom"] = result[
                    "ref_length_per_atom"
                ]
                if result["pred_length_per_atom"] is not None:
                    relaxed_atoms.info["pred_length_per_atom"] = result[
                        "pred_length_per_atom"
                    ]

        results.append(result)

    # Save results
    out_dir = OUT_PATH / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "relaxed_atoms"} for r in results]
    )
    df.to_csv(out_dir / f"results_{dimensionality}.csv", index=False)

    # Write all relaxed frames (converged + not) to individual xyz files so the
    # convergence violin plot can include and visualize the failures.
    structs_dir = out_dir / dimensionality
    structs_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        if r["relaxed_atoms"] is not None:
            frame = r["relaxed_atoms"]
            frame.calc = None
            ase_write(structs_dir / f"{r['mat_id']}.xyz", frame)
