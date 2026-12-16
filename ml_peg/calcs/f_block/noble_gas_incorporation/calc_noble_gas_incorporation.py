"""
Calculate noble gas incorporation energies in actinide dioxides.

The incorporation energy of a noble gas Ng at site X is

    E_inc(Ng, X) = E(Ng, X) - E(X) - E(Ng),

where E(X) is the relaxed energy of the host cell (perfect bulk for the octahedral
interstitial, or a cell containing a bound Schottky defect), E(Ng, X) is the relaxed
energy of the same cell with Ng placed at the site, and E(Ng) is the energy of an
isolated Ng atom.

Both sites are charge-balanced in the ionic picture: the Schottky defect removes one
An(4+) and two O(2-), so no holes or excess electrons are introduced.
"""

from __future__ import annotations

from copy import copy
from pathlib import Path
from typing import Any
from warnings import warn

from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.geometry import find_mic
from ase.io import write
from ase.optimize import FIRE
from ase.spacegroup import crystal
import numpy as np
import pytest
from tqdm import tqdm

from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)

OUT_PATH = Path(__file__).parent / "outputs"

# Bumped when a change here would change the results produced
CALC_VERSION = 1

OXIDES = ("ThO2", "UO2", "NpO2", "PuO2")
NOBLE_GASES = ("He", "Kr", "Xe")
SITES = ("interstitial", "schottky")

SUPERCELL = (2, 2, 2)
FMAX = 0.01
MAX_STEPS = 1000
ISOLATED_BOX = 20.0
# Bulk, host and gas-containing relaxations per model
N_RELAXATIONS = len(OXIDES) * (1 + len(SITES) * (1 + len(NOBLE_GASES)))

# Starting cubic lattice parameters (Å), approximately experimental. Each model
# relaxes the conventional cell from these before building supercells.
LATTICE_PARAMETERS = {"ThO2": 5.597, "UO2": 5.470, "NpO2": 5.434, "PuO2": 5.396}


def get_actinide(oxide: str) -> str:
    """
    Get the actinide element symbol of an actinide dioxide.

    Parameters
    ----------
    oxide
        Actinide dioxide formula, e.g. "PuO2".

    Returns
    -------
    str
        Actinide element symbol, e.g. "Pu".
    """
    return oxide.removesuffix("O2")


def build_fluorite(actinide: str, lattice_parameter: float) -> Atoms:
    """
    Build a conventional (12 atom) fluorite AnO2 unit cell.

    Parameters
    ----------
    actinide
        Actinide element symbol.
    lattice_parameter
        Cubic lattice parameter in Å.

    Returns
    -------
    Atoms
        Conventional fluorite unit cell.
    """
    atoms = crystal(
        [actinide, "O"],
        basis=[(0.0, 0.0, 0.0), (0.25, 0.25, 0.25)],
        spacegroup=225,
        cellpar=[lattice_parameter] * 3 + [90.0] * 3,
    )
    atoms.info = {}
    atoms.arrays.pop("spacegroup_kinds", None)
    return atoms


def set_charge_spin(atoms: Atoms) -> None:
    """
    Set default total charge and spin multiplicity.

    Parameters
    ----------
    atoms
        Structure to update in place.
    """
    atoms.info.setdefault("charge", 0)
    atoms.info.setdefault("spin", 1)


def relax(atoms: Atoms, calc: Any, relax_cell: bool = False) -> dict[str, Any]:
    """
    Relax a structure with FIRE.

    Parameters
    ----------
    atoms
        Structure to relax in place.
    calc
        ASE calculator.
    relax_cell
        Whether to also relax the cell, keeping it cubic. Default is False.

    Returns
    -------
    dict[str, Any]
        Whether the relaxation converged to ``FMAX`` (``converged``), the number of
        optimiser steps taken (``steps``) and the final maximum force (``fmax``), in
        eV/Å, including the cell degrees of freedom if ``relax_cell``.
    """
    atoms.calc = copy(calc)
    set_charge_spin(atoms)
    target = FrechetCellFilter(atoms, hydrostatic_strain=True) if relax_cell else atoms
    opt = FIRE(target, logfile=None)
    converged = bool(opt.run(fmax=FMAX, steps=MAX_STEPS))
    return {
        "converged": converged,
        "steps": int(opt.nsteps),
        "fmax": float(np.linalg.norm(target.get_forces(), axis=1).max()),
    }


def failed_relaxation() -> dict[str, Any]:
    """
    Get the diagnostics recorded for a relaxation that failed or did not run.

    Returns
    -------
    dict[str, Any]
        Unconverged diagnostics, with no steps or final force.
    """
    return {"converged": False, "steps": -1, "fmax": np.nan}


def central_index(atoms: Atoms, symbol: str) -> int:
    """
    Get the index of the atom of a given species closest to the cell centre.

    Parameters
    ----------
    atoms
        Structure to search.
    symbol
        Chemical symbol of the atom to find.

    Returns
    -------
    int
        Index of the closest matching atom.
    """
    centre = atoms.cell.sum(axis=0) / 2
    indices = [atom.index for atom in atoms if atom.symbol == symbol]
    distances = np.linalg.norm(atoms.positions[indices] - centre, axis=1)
    return indices[int(np.argmin(distances))]


def nearest_index(atoms: Atoms, symbol: str, position: np.ndarray) -> int:
    """
    Get the index of the atom of a given species nearest a position.

    Distances use the minimum image convention.

    Parameters
    ----------
    atoms
        Structure to search.
    symbol
        Chemical symbol of the atom to find.
    position
        Cartesian position to search near.

    Returns
    -------
    int
        Index of the nearest matching atom.
    """
    indices = [atom.index for atom in atoms if atom.symbol == symbol]
    _, distances = find_mic(atoms.positions[indices] - position, atoms.cell)
    return indices[int(np.argmin(distances))]


def build_host(bulk: Atoms, actinide: str, site: str) -> tuple[Atoms, np.ndarray]:
    """
    Build the (defected) host supercell and the position to place the noble gas.

    Parameters
    ----------
    bulk
        Relaxed conventional fluorite unit cell.
    actinide
        Actinide element symbol.
    site
        Incorporation site, one of ``SITES``.

    Returns
    -------
    tuple[Atoms, np.ndarray]
        Unrelaxed host supercell and Cartesian position of the incorporation site.
    """
    host = bulk.repeat(SUPERCELL)
    host.info = {}

    if site == "interstitial":
        # Octahedral interstitial at the centre of an empty O8 cube, i.e.
        # (1/2, 1/2, 1/2) of the first conventional cell. All such sites are
        # equivalent in the periodic supercell.
        return host, bulk.cell.sum(axis=0) / 2

    if site == "schottky":
        # Bound <111> Schottky defect: remove the central actinide and two of its
        # O neighbours on opposite corners of its O8 cube, so that O vacancy,
        # actinide vacancy and O vacancy are collinear along [111]. The noble gas
        # starts on the actinide vacancy site.
        an_index = central_index(host, actinide)
        position = host.positions[an_index].copy()
        offset = bulk.cell.lengths()[0] / 4 * np.ones(3)
        o_indices = {
            nearest_index(host, "O", position + offset),
            nearest_index(host, "O", position - offset),
        }
        for index in sorted({an_index, *o_indices}, reverse=True):
            del host[index]
        return host, position

    raise ValueError(f"Unknown incorporation site: {site}")


def isolated_atom_energy(symbol: str, calc: Any) -> float:
    """
    Calculate the energy of an isolated atom in a large cubic box.

    Parameters
    ----------
    symbol
        Chemical symbol.
    calc
        ASE calculator.

    Returns
    -------
    float
        Energy of the isolated atom in eV.
    """
    atom = Atoms(
        symbol,
        positions=[[ISOLATED_BOX / 2] * 3],
        cell=[ISOLATED_BOX] * 3,
        pbc=True,
    )
    atom.calc = copy(calc)
    set_charge_spin(atom)
    return float(atom.get_potential_energy())


def report_failure(model_name: str, system: str, stage: str, exc: Exception) -> str:
    """
    Warn about a failed calculation and get a message to record in the output.

    Parameters
    ----------
    model_name
        Name of the model.
    system
        System the failed calculation belongs to, e.g. "ThO2_interstitial".
    stage
        Calculation that failed, e.g. "host relaxation".
    exc
        Exception raised by the calculation.

    Returns
    -------
    str
        Single-line error message, safe to store in an extended XYZ comment.
    """
    message = f"{type(exc).__name__}: {exc}".replace("\n", " ").replace('"', "'")
    message = message[:200]
    warn(
        f"Noble gas incorporation {stage} failed for {model_name} ({system}): "
        f"{message}",
        stacklevel=2,
    )
    return message


def run_incorporation(model_name: str, calc: Any, write_dir: Path) -> None:
    """
    Run every incorporation calculation for one model and write the results.

    Each isolated gas atom, bulk relaxation, host relaxation and gas-containing
    relaxation is run separately. A failure is reported and recorded in the systems
    that depend on it, and independent systems still run. Every system is written,
    with ``e_inc_pred`` set to NaN and ``failed``/``error`` keys if it failed, and
    with the convergence flag, step count and final maximum force of each of its
    bulk, host and gas-containing relaxations. A progress bar counts relaxations,
    including any skipped after a failure.

    Parameters
    ----------
    model_name
        Name of the model.
    calc
        ASE calculator.
    write_dir
        Directory to write structures to.

    Raises
    ------
    RuntimeError
        If no system succeeded, so that the whole model is logged as failed.
    """
    write_dir.mkdir(parents=True, exist_ok=True)
    n_succeeded = 0

    gas_energies = {}
    gas_failures = {}
    for gas in NOBLE_GASES:
        try:
            gas_energies[gas] = isolated_atom_energy(gas, calc)
        except Exception as exc:
            gas_energies[gas] = np.nan
            gas_failures[gas] = (
                "isolated atom",
                report_failure(model_name, gas, "isolated atom", exc),
            )

    progress = tqdm(total=N_RELAXATIONS, desc=model_name)
    for oxide in OXIDES:
        actinide = get_actinide(oxide)
        bulk = build_fluorite(actinide, LATTICE_PARAMETERS[oxide])
        bulk_relax = failed_relaxation()
        bulk_failure = None
        progress.set_postfix_str(f"{oxide} bulk")
        try:
            bulk_relax = relax(bulk, calc, relax_cell=True)
        except Exception as exc:
            # Keep the starting cell, so dependent systems can still be written
            bulk = build_fluorite(actinide, LATTICE_PARAMETERS[oxide])
            bulk_failure = (
                "bulk relaxation",
                report_failure(model_name, oxide, "bulk relaxation", exc),
            )
        progress.update()
        lattice_parameter = np.nan if bulk_failure else float(bulk.cell.lengths()[0])

        for site in SITES:
            host, position = build_host(bulk, actinide, site)
            host_relax = failed_relaxation()
            e_host = np.nan
            host_failure = bulk_failure
            progress.set_postfix_str(f"{oxide} {site} host")
            if not bulk_failure:
                try:
                    host_relax = relax(host, calc)
                    e_host = float(host.get_potential_energy())
                except Exception as exc:
                    host_failure = (
                        "host relaxation",
                        report_failure(
                            model_name, f"{oxide}_{site}", "host relaxation", exc
                        ),
                    )
            progress.update()

            for gas in NOBLE_GASES:
                structure = host.copy()
                structure.info = {}
                structure.append(gas)
                structure.positions[-1] = position
                set_charge_spin(structure)

                gas_relax = failed_relaxation()
                e_structure = np.nan
                failure = host_failure
                progress.set_postfix_str(f"{oxide} {site} {gas}")
                if not host_failure:
                    try:
                        gas_relax = relax(structure, calc)
                        e_structure = float(structure.get_potential_energy())
                    except Exception as exc:
                        failure = (
                            "relaxation",
                            report_failure(
                                model_name, f"{oxide}_{site}_{gas}", "relaxation", exc
                            ),
                        )
                progress.update()
                failure = failure or gas_failures.get(gas)

                structure.info.update(
                    {
                        "oxide": oxide,
                        "site": site,
                        "gas": gas,
                        "e_inc_pred": e_structure - e_host - gas_energies[gas],
                        "e_with_gas": e_structure,
                        "e_host": e_host,
                        "e_gas": gas_energies[gas],
                        "lattice_parameter": lattice_parameter,
                        "converged": all(
                            r["converged"] for r in (bulk_relax, host_relax, gas_relax)
                        ),
                    }
                )
                for prefix, diagnostics in (
                    ("bulk_", bulk_relax),
                    ("host_", host_relax),
                    ("with_gas_", gas_relax),
                ):
                    for key, value in diagnostics.items():
                        structure.info[f"{prefix}{key}"] = value
                if failure:
                    # Drop any partial results, so no stale energy is written
                    structure.calc = None
                    structure.info["failed"], structure.info["error"] = failure
                else:
                    n_succeeded += 1
                write(write_dir / f"{oxide}_{site}_{gas}.xyz", structure)
    progress.close()

    if not n_succeeded:
        raise RuntimeError(
            f"Every noble gas incorporation system failed for {model_name}"
        )


@pytest.mark.medium
@pytest.mark.parametrize("mlip", MODELS.items())
def test_noble_gas_incorporation(mlip: tuple[str, Any]) -> None:
    """
    Run relaxations for noble gas incorporation in actinide dioxides.

    Parameters
    ----------
    mlip
        Name of model use and model to get calculator.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")
    run_incorporation(model_name, calc, OUT_PATH / model_name)
