"""Run calculations for high-pressure crystal relaxation benchmark."""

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
from ase.constraints import FixSymmetry
from ase.io import write as ase_write
from ase.units import GPa
from janus_core.calculations.geom_opt import GeomOpt
import numpy as np
import pandas as pd
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.io.ase import AseAtomsAdaptor
import pytest
from tqdm import tqdm

from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

# URL for Alexandria database
ALEXANDRIA_BASE_URL = "https://alexandria.icams.rub.de/data/pbe/benchmarks/pressure"

# Local cache directory for downloaded data
DATA_PATH = Path(__file__).parent / "data"
OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1

# Pressure conditions in GPa
PRESSURES = [0, 25, 50, 75, 100, 125, 150]
PRESSURE_LABELS = ["P000", "P025", "P050", "P075", "P100", "P125", "P150"]


# Relaxation parameters
FMAX = 0.0002  # eV/A - tight convergence
MAX_STEPS = 500
RANDOM_SEED = 42

# Number of structures to use for testing
N_STRUCTURES = 3000


def download_pressure_data(pressure_label: str) -> Path:
    """
    Download pressure data from Alexandria database if not already cached.

    Parameters
    ----------
    pressure_label
        Pressure label (e.g., "P000", "P025").

    Returns
    -------
    Path
        Path to the downloaded/cached file.
    """
    DATA_PATH.mkdir(parents=True, exist_ok=True)
    local_path = DATA_PATH / f"{pressure_label}.json.bz2"

    if not local_path.exists():
        url = f"{ALEXANDRIA_BASE_URL}/{pressure_label}.json.bz2"
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, local_path)
        print(f"Downloaded to {local_path}")

    return local_path


def load_structures(
    pressure_label: str, n_structures: int = N_STRUCTURES, random_select: bool = True
) -> list[dict]:
    """
    Load structures using P000 starting structures and pressure-specific references.

    Downloads data from Alexandria database if not already cached locally.

    Parameters
    ----------
    pressure_label
        Pressure label (e.g., "P000", "P025") used for reference values.
    n_structures
        Number of structures to load. Default is N_STRUCTURES.
    random_select
        Whether to randomly select structures from the available pool.
        Default is True. Set to False for regression testing.

    Returns
    -------
    list[dict]
        List of structure dictionaries with atoms, mat_id, and reference values.
    """
    start_json_path = download_pressure_data("P000")
    ref_json_path = download_pressure_data(pressure_label)

    with bz2.open(start_json_path, "rt") as f:
        start_data = json.load(f)

    with bz2.open(ref_json_path, "rt") as f:
        ref_data = json.load(f)

    ref_map: dict[str, ComputedStructureEntry] = {}
    for entry_dict in ref_data["entries"]:
        entry = ComputedStructureEntry.from_dict(entry_dict)
        ref_map[entry.data["mat_id"]] = entry

    adaptor = AseAtomsAdaptor()
    structures = []

    start_entries = start_data["entries"]
    if n_structures > len(start_entries):
        raise ValueError(
            f"Requested {n_structures} structures but only"
            f" {len(start_entries)} available"
        )

    rng = random.Random(RANDOM_SEED)
    if random_select:
        selected_indices = rng.sample(range(len(start_entries)), n_structures)
    else:
        selected_indices = list(range(n_structures))

    for idx in selected_indices:
        entry_dict = start_entries[idx]
        entry = ComputedStructureEntry.from_dict(entry_dict)
        mat_id = entry.data["mat_id"]
        ref_entry = ref_map.get(mat_id)
        if ref_entry is None:
            raise ValueError(
                f"Missing reference entry for {mat_id} at {pressure_label}"
            )

        atoms = adaptor.get_atoms(entry.structure)
        n_atoms = len(ref_entry.structure)

        structures.append(
            {
                "mat_id": mat_id,
                "atoms": atoms,
                "ref_energy_per_atom": ref_entry.energy / n_atoms,
                "ref_volume_per_atom": ref_entry.structure.volume / n_atoms,
            }
        )

    return structures


def relax_with_pressure(
    atoms: Atoms,
    pressure_gpa: float,
    fmax: float = FMAX,
    max_steps: int = MAX_STEPS,
) -> tuple[Atoms | None, bool, float | None]:
    """
    Relax structure under specified pressure using janus-core GeomOpt.

    Parameters
    ----------
    atoms
        ASE Atoms object with calculator attached.
    pressure_gpa
        Pressure in GPa.
    fmax
        Maximum force tolerance in eV/A.
    max_steps
        Maximum number of optimization steps.

    Returns
    -------
    tuple[Atoms | None, bool, float | None]
        Relaxed atoms (or None if failed), convergence status, enthalpy per atom.
    """
    try:
        converged = False
        counter = 0
        # repeat up to 3 times if not converged to be consistent with reference
        while counter < 3 and not converged:
            atoms.set_constraint(
                FixSymmetry(
                    atoms,
                )
            )
            geom_opt = GeomOpt(
                struct=atoms,
                fmax=fmax,
                steps=max_steps,
                filter_kwargs={"scalar_pressure": pressure_gpa},
            )
            geom_opt.run()
            relaxed = geom_opt.struct
            # Taken from the optimizer, so the cell is included under pressure
            converged = geom_opt.dyn.converged()
            counter += 1
            atoms = relaxed
    except Exception as exc:
        warn(f"Relaxation failed: {exc}", stacklevel=2)
        return None, False, np.nan
    if not converged:
        return None, False, np.nan
    # Calculate enthalpy: H = E + PV
    try:
        energy = relaxed.get_potential_energy()
    except Exception as exc:
        warn(f"Error calculating energy: {exc}", stacklevel=2)
        energy = np.nan
    volume = relaxed.get_volume()
    enthalpy = energy + pressure_gpa * GPa * volume
    n_atoms = len(relaxed)

    return relaxed, converged, enthalpy / n_atoms


@pytest.mark.very_slow
@pytest.mark.parametrize("mlip", MODELS.items())
@pytest.mark.parametrize("pressure_idx", range(len(PRESSURES)))
def test_high_pressure_relaxation(mlip: tuple[str, Any], pressure_idx: int) -> None:
    """
    Run high-pressure relaxation benchmark.

    Parameters
    ----------
    mlip
        Tuple of model name and model object.
    pressure_idx
        Index into PRESSURES list.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")

    pressure_gpa = PRESSURES[pressure_idx]
    pressure_label = PRESSURE_LABELS[pressure_idx]

    # Load structures (downloads from Alexandria if not cached)
    structures = load_structures(pressure_label)

    results = []
    for struct_data in tqdm(
        structures, desc=f"{model_name} @ {pressure_gpa} GPa", leave=False
    ):
        atoms = struct_data["atoms"].copy()
        atoms.info.setdefault("charge", 0)
        atoms.info.setdefault("spin", 1)
        atoms.calc = copy(calc)
        mat_id = struct_data["mat_id"]

        relaxed_atoms, converged, enthalpy_per_atom = relax_with_pressure(
            atoms, pressure_gpa
        )

        if relaxed_atoms is not None:
            pred_volume = relaxed_atoms.get_volume() / len(relaxed_atoms)
            relaxed_atoms.info["mat_id"] = mat_id
            relaxed_atoms.info["pressure_gpa"] = pressure_gpa
            relaxed_atoms.info["ref_volume_per_atom"] = struct_data[
                "ref_volume_per_atom"
            ]
            relaxed_atoms.info["ref_energy_per_atom"] = struct_data[
                "ref_energy_per_atom"
            ]
            relaxed_atoms.info["pred_volume_per_atom"] = pred_volume
            relaxed_atoms.info["pred_energy_per_atom"] = enthalpy_per_atom
        else:
            pred_volume = None

        results.append(
            {
                "mat_id": mat_id,
                "pressure_gpa": pressure_gpa,
                "converged": converged,
                "relaxed_atoms": relaxed_atoms,
            }
        )

    # Save results
    out_dir = OUT_PATH / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        [{k: v for k, v in r.items() if k != "relaxed_atoms"} for r in results]
    )
    df.to_csv(out_dir / f"results_{pressure_label}.csv", index=False)

    # Write converged relaxed structures to individual xyz files
    structs_dir = out_dir / pressure_label
    structs_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        if r["relaxed_atoms"] is not None:
            frame = r["relaxed_atoms"]
            frame.calc = None
            ase_write(structs_dir / f"{r['mat_id']}.xyz", frame)
