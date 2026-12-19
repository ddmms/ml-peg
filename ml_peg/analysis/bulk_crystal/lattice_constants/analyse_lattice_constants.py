"""Analyse lattice constants benchmark."""

from __future__ import annotations

import copy
from functools import cache
import json
from pathlib import Path

from ase.io import read, write
import numpy as np
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_parity
from ml_peg.analysis.utils.run_log import completed_models, reference_path
from ml_peg.analysis.utils.utils import (
    build_dispersion_name_map,
    get_struct_info,
    load_metrics_config,
    mae,
)
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "bulk_crystal" / "lattice_constants" / "outputs"
OUT_PATH = APP_ROOT / "data" / "bulk_crystal" / "lattice_constants"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)


INFO = get_struct_info(
    calc_path=CALC_PATH,
    glob_pattern="*-traj.extxyz",
    index="-1",
    write_info=False,
    info_keys=["name"],
    write_structs=False,
    out_path=OUT_PATH,
    include_filenames=True,
)
# SiC has one traj file but two scatter points (cubic and hexagonal); duplicate entry
sic_idx = next(i for i, e in enumerate(INFO["elements"]) if set(e) == {"C", "Si"})
INFO["elements"].insert(sic_idx + 1, INFO["elements"][sic_idx])

# Copy names to zip with structure files
FORMULAE = copy.copy(INFO["name"])
INFO["name"][sic_idx] = "SiC(a)"
INFO["name"].insert(sic_idx + 1, "SiC(c)")
OUT_PATH.mkdir(parents=True, exist_ok=True)
with (OUT_PATH / "info.json").open("w", encoding="utf8") as f:
    json.dump(INFO, f, indent=1)


@cache
def reference_dir() -> Path:
    """
    Get the reference outputs, checked once for both sources.

    Returns
    -------
    Path
        Directory holding the reference outputs.
    """
    return reference_path(CALC_PATH)


def references(source: str) -> list[float]:
    """
    Get reference lattice constants, ordered as the predictions are.

    Parameters
    ----------
    source
        Suffix of the info keys holding the references, "exp" or "dft".

    Returns
    -------
    list[float]
        Reference lattice constants, with SiC contributing both a and c.
    """
    ref_dir = reference_dir()
    refs = []
    for filename, name in zip(INFO["filenames"], FORMULAE, strict=True):
        structs = read(ref_dir / f"{filename}.extxyz", index=":")
        refs.append(structs[-1].info[f"a_{source}"])
        if name == "SiC":
            refs.append(structs[-1].info[f"c_{source}"])
    return refs


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_lattice_consts_exp.json",
    title="Lattice constants",
    x_label="Experimental lattice constant / Å",
    y_label="Predicted lattice constant / Å",
    hoverdata={
        "Formula": INFO["name"],
    },
)
def lattice_constants_exp() -> dict[str, list]:
    """
    Get experimental and predicted lattice constant for all crystals.

    Returns
    -------
    dict[str, list]
        Dictionary of experimental and predicted lattice energies.
    """
    results = {"ref": references("exp")} | {mlip: [] for mlip in MODELS}

    for model_name in completed_models(CALC_PATH, MODELS):
        model_dir = CALC_PATH / model_name

        struct_files = [
            model_dir / f"{filename}.extxyz" for filename in INFO["filenames"]
        ]

        for struct_file, name in zip(struct_files, FORMULAE, strict=True):
            # If file missing, set result to NaN(s) to maintain order
            if not struct_file.is_file():
                if name == "SiC":
                    results[model_name].extend([np.nan, np.nan])
                else:
                    results[model_name].append(np.nan)
                continue

            structs = read(struct_file, index=":")
            formula = structs[-1].info["name"]
            lattice_type = structs[-1].info["lattice_type"]

            a_pred = structs[-1].cell.lengths()[0]
            if formula == "SiC":
                c_pred = structs[-1].cell.lengths()[2]
            else:
                c_pred = None

                if lattice_type in ("fcc", "diamond", "rocksalt", "zincblende"):
                    a_pred = a_pred * np.sqrt(2)
                elif lattice_type == "bcc":
                    a_pred = a_pred * 2 / np.sqrt(3)

            results[model_name].append(a_pred)
            if c_pred:
                results[model_name].append(c_pred)

            # Copy individual structure files to app data directory
            structs_dir = OUT_PATH / model_name
            structs_dir.mkdir(parents=True, exist_ok=True)
            write(structs_dir / f"{structs[-1].info['name']}.xyz", structs)

    return results


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_lattice_consts_dft.json",
    title="Lattice constants",
    x_label="PBE-D3(BJ) lattice constant / Å",
    y_label="Predicted lattice constant / Å",
    hoverdata={
        "Formula": INFO["name"],
    },
)
def lattice_constants_dft() -> dict[str, list]:
    """
    Get DFT and predicted lattice constant for all crystals.

    Returns
    -------
    dict[str, list]
        Dictionary of DFT and predicted lattice constants.
    """
    results = {"ref": references("dft")} | {mlip: [] for mlip in MODELS}

    for model_name in completed_models(CALC_PATH, MODELS):
        model_dir = CALC_PATH / model_name

        struct_files = [
            model_dir / f"{filename}.extxyz" for filename in INFO["filenames"]
        ]

        for struct_file, name in zip(struct_files, FORMULAE, strict=True):
            # If file missing, set result to NaN(s) to maintain order
            if not struct_file.is_file():
                if name == "SiC":
                    results[model_name].extend([np.nan, np.nan])
                else:
                    results[model_name].append(np.nan)
                continue

            structs = read(struct_file, index=":")
            formula = structs[-1].info["name"]
            lattice_type = structs[-1].info["lattice_type"]

            a_pred = structs[-1].cell.lengths()[0]
            if formula == "SiC":
                c_pred = structs[-1].cell.lengths()[2]
            else:
                c_pred = None

                if lattice_type in ("fcc", "diamond", "rocksalt", "zincblende"):
                    a_pred = a_pred * np.sqrt(2)
                elif lattice_type == "bcc":
                    a_pred = a_pred * 2 / np.sqrt(3)

            results[model_name].append(a_pred)
            if c_pred:
                results[model_name].append(c_pred)

    return results


@pytest.fixture
def lattice_constant_exp_errors(lattice_constants_exp) -> dict[str, float]:
    """
    Get mean absolute error for lattice constants compared to experimental reference.

    Parameters
    ----------
    lattice_constants_exp
        Dictionary of experimental and predicted lattice constants.

    Returns
    -------
    dict[str, float]
        Dictionary of predicted lattice constant errors for all models.
    """
    results = {}
    for model_name in MODELS:
        results[model_name] = mae(
            lattice_constants_exp["ref"], lattice_constants_exp[model_name]
        )
    return results


@pytest.fixture
def lattice_constant_dft_errors(lattice_constants_dft) -> dict[str, float]:
    """
    Get mean absolute error for lattice constants compared to DFT reference.

    Parameters
    ----------
    lattice_constants_dft
        Dictionary of DFT and predicted lattice constants.

    Returns
    -------
    dict[str, float]
        Dictionary of predicted lattice constant errors for all models.
    """
    results = {}
    for model_name in MODELS:
        results[model_name] = mae(
            lattice_constants_dft["ref"], lattice_constants_dft[model_name]
        )
    return results


@pytest.fixture
@build_table(
    filename=OUT_PATH / "lattice_constants_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
    mlip_name_map=build_dispersion_name_map(MODELS),
)
def metrics(
    lattice_constant_exp_errors: dict[str, float],
    lattice_constant_dft_errors: dict[str, float],
) -> dict[str, dict]:
    """
    Get all lattice constant metrics.

    Parameters
    ----------
    lattice_constant_exp_errors
        Mean absolute errors.
    lattice_constant_dft_errors
        Mean absolute errors.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    return {
        "MAE (Experimental)": lattice_constant_exp_errors,
        "MAE (PBE-D3(BJ))": lattice_constant_dft_errors,
    }


def test_lattice_constants(metrics: dict[str, dict]) -> None:
    """
    Run lattice constant test.

    Parameters
    ----------
    metrics
        All lattice constant metrics.
    """
    return
