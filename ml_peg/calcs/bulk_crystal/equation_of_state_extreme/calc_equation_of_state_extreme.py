"""Run extreme compression and tension equation-of-state calculations (ml-peg#1119)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from warnings import warn

from ase import Atoms
from ase.io import read, write
from ase.units import GPa
import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar
from tqdm import tqdm

from ml_peg.calcs.bulk_crystal.equation_of_state_acwf import (
    calc_equation_of_state_acwf as acwf_calc,
)
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)
OUT_PATH = Path(__file__).parent / "outputs"
CALC_VERSION = 1

# Compression and tension grid relative to each model's zero-pressure V0
VOLUME_SCALE_FACTORS = (0.70, 0.75, 0.80, 0.85, 0.90, 1.00, 1.10, 1.20, 1.30)


def find_equilibrium_scale(
    atoms: Atoms, calc: Any, bounds: tuple[float, float] = (0.85, 1.15)
) -> tuple[float, dict[str, Any]]:
    """
    Find the isotropic linear cell scale factor s where P(s) = 0.

    Parameters
    ----------
    atoms
        Reference crystal structure.
    calc
        ASE calculator to evaluate.
    bounds
        Search interval on linear cell scaling factor.

    Returns
    -------
    tuple[float, dict[str, Any]]
        Linear scale factor giving P = 0 (or minimum energy within bounds) and
        metadata recording whether a zero-pressure crossing was found, residual
        pressure in GPa, and whether the scale sits on a search bound.
    """

    def eval_ep(s: float) -> tuple[float, float]:
        """
        Evaluate energy and hydrostatic pressure at scale factor ``s``.

        Parameters
        ----------
        s
            Isotropic linear cell scale factor.

        Returns
        -------
        tuple[float, float]
            Total energy (eV) and hydrostatic pressure (GPa).
        """
        scaled = atoms.copy()
        scaled.set_cell(atoms.cell * s, scale_atoms=True)
        scaled.info.setdefault("charge", 0)
        scaled.info.setdefault("spin", 1)
        scaled.calc = calc
        energy = float(scaled.get_potential_energy())
        stress = scaled.get_stress(voigt=False)
        pressure = float(-np.trace(stress) / 3.0 / GPa)
        return energy, pressure

    grid = np.linspace(bounds[0], bounds[1], 7)
    pressures = [eval_ep(float(s))[1] for s in grid]
    for idx in range(len(grid) - 1):
        if pressures[idx] >= 0.0 >= pressures[idx + 1]:
            s0 = float(
                brentq(lambda s: eval_ep(s)[1], float(grid[idx]), float(grid[idx + 1]))
            )
            _, p_eq = eval_ep(s0)
            return s0, {
                "equilibrium_found": True,
                "equilibrium_residual_p_gpa": p_eq,
                "equilibrium_at_bound": False,
                "equilibrium_error": "",
            }

    res = minimize_scalar(lambda s: eval_ep(s)[0], bounds=bounds, method="bounded")
    s_opt = float(res.x)
    _, p_min = eval_ep(s_opt)
    at_bound = bool(abs(s_opt - bounds[0]) < 1e-3 or abs(s_opt - bounds[1]) < 1e-3)
    return s_opt, {
        "equilibrium_found": False,
        "equilibrium_residual_p_gpa": p_min,
        "equilibrium_at_bound": at_bound,
        "equilibrium_error": "",
    }


def scaled_extreme_structures(
    atoms: Atoms, label: str, linear_scale_v0: float = 1.0
) -> list[Atoms]:
    """
    Generate compressed and expanded structures across 0.70-1.30 V0.

    Parameters
    ----------
    atoms
        Input unit cell at reference volume.
    label
        Structure label (``{element}-{phase}``).
    linear_scale_v0
        Linear factor scaling the input cell to its model-equilibrium volume.

    Returns
    -------
    list[Atoms]
        Structures scaled across ``VOLUME_SCALE_FACTORS``.
    """
    structures: list[Atoms] = []
    for vf in VOLUME_SCALE_FACTORS:
        scaled = atoms.copy()
        scaled.set_cell(
            atoms.cell * linear_scale_v0 * (vf ** (1.0 / 3.0)), scale_atoms=True
        )
        scaled.info = {
            "label": label,
            "volume_scale": float(vf),
            "charge": 0,
            "spin": 1,
        }
        structures.append(scaled)
    return structures


@pytest.mark.fast
@pytest.mark.parametrize("mlip", MODELS.items())
def test_equation_of_state_extreme(mlip: tuple[str, Any]) -> None:
    """
    Compute E(V) and hydrostatic P(V) for ACWF unaries across 0.70-1.30 V0.

    Parameters
    ----------
    mlip
        Model name and loaded model wrapper.
    """
    model_name, model = mlip
    calc = model.get_calculator(precision="high")
    data_path = acwf_calc.get_data_path()

    write_dir = OUT_PATH / model_name
    write_dir.mkdir(parents=True, exist_ok=True)

    ref_path = data_path / "reference" / "extreme_eos_reference.json"
    if not ref_path.exists():
        ref_path = (
            Path(__file__).resolve().parents[3]
            / "analysis"
            / "bulk_crystal"
            / "equation_of_state_extreme"
            / "reference_data"
            / "extreme_eos_reference.json"
        )
    ref_data = (
        json.loads(ref_path.read_text(encoding="utf8")) if ref_path.exists() else None
    )
    valid_labels = (
        set(ref_data.get("PBE", {})) | set(ref_data.get("R2SCAN", {}))
        if ref_data
        else None
    )

    results: list[Atoms] = []
    filenames = sorted((data_path / "structures" / "unaries").glob("*.xsf"))
    if valid_labels is not None:
        filenames = [f for f in filenames if f.stem in valid_labels]
    for filename in tqdm(filenames, desc=f"{model_name} unaries extreme"):
        base = read(filename)
        try:
            s0, eq_meta = find_equilibrium_scale(base, calc)
            normalization_valid = True
        except Exception as exc:
            warn(
                f"Equilibrium search failed for {filename.stem} ({model_name}): {exc}",
                stacklevel=2,
            )
            s0 = 1.0
            normalization_valid = False
            eq_meta = {
                "equilibrium_found": False,
                "equilibrium_residual_p_gpa": float("nan"),
                "equilibrium_at_bound": False,
                "equilibrium_error": " ".join(str(exc).split()),
            }

        for struct in scaled_extreme_structures(base, filename.stem, s0):
            if not normalization_valid:
                energy = np.nan
                pressure = np.nan
            else:
                struct.calc = calc
                try:
                    energy = float(struct.get_potential_energy())
                    stress = struct.get_stress(voigt=False)
                    pressure = float(-np.trace(stress) / 3.0 / GPa)
                except Exception as exc:
                    warn(
                        f"Error calculating {filename.stem} at "
                        f"{struct.info['volume_scale']} V0 with {model_name}: {exc}",
                        stacklevel=2,
                    )
                    energy = np.nan
                    pressure = np.nan
                struct.calc = None
            struct.info["mlip_energy"] = energy
            struct.info["mlip_pressure_gpa"] = pressure
            struct.info["normalization_valid"] = normalization_valid
            struct.info.update(eq_meta)
            results.append(struct)

    write(write_dir / "unaries_extreme.extxyz", results)
    if ref_data is not None:
        (write_dir / "reference.json").write_text(
            json.dumps(ref_data),
            encoding="utf8",
        )
