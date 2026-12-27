"""Analyse elasticity benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from warnings import warn

from ase.io import read
from ase.io import write as write_xyz
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
import pytest

from ml_peg.analysis.utils.decorators import (
    build_table,
    merge_saved_models,
    plot_density_scatter,
)
from ml_peg.analysis.utils.utils import (
    build_density_inputs,
    get_struct_info,
    load_metrics_config,
    mae,
    write_density_trajectories,
)
from ml_peg.app import APP_ROOT
from ml_peg.app.utils.plot_helpers import build_violin_distribution
from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "bulk_crystal" / "elasticity" / "outputs"
OUT_PATH = APP_ROOT / "data" / "bulk_crystal" / "elasticity"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)

K_COLUMN = "K_vrh"
G_COLUMN = "G_vrh"
E_TENSOR_COLUMN = "elastic_tensor"
SYMMETRY_COLUMN = "crystal_system"


# Sources:
# Physical Properties of Crystals: An Introduction (pp 215)
# https://ocean-jh.github.io/elastic-mechanics/

VOIGT_SYMMETRIES = {
    "triclinic": {
        "indices": [
            (0, 0),
            (1, 1),
            (2, 2),
            (0, 1),
            (0, 2),
            (1, 2),
            (0, 3),
            (0, 4),
            (0, 5),
            (1, 3),
            (1, 4),
            (1, 5),
            (2, 3),
            (2, 4),
            (2, 5),
            (3, 3),
            (4, 4),
            (5, 5),
            (3, 4),
            (3, 5),
            (4, 5),
        ],
        "labels": [
            "C11",
            "C22",
            "C33",
            "C12",
            "C13",
            "C23",
            "C14",
            "C15",
            "C16",
            "C24",
            "C25",
            "C26",
            "C34",
            "C35",
            "C36",
            "C44",
            "C55",
            "C66",
            "C45",
            "C46",
            "C56",
        ],
    },
    "monoclinic": {
        "indices": [
            (0, 0),
            (1, 1),
            (2, 2),
            (0, 1),
            (0, 2),
            (1, 2),
            (3, 3),
            (4, 4),
            (5, 5),
            (0, 3),
            (1, 3),
            (2, 3),
            (4, 5),
        ],
        "labels": [
            "C11",
            "C22",
            "C33",
            "C12",
            "C13",
            "C23",
            "C44",
            "C55",
            "C66",
            "C14",
            "C24",
            "C34",
            "C56",
        ],
    },
    "orthorhombic": {
        "indices": [
            (0, 0),
            (1, 1),
            (2, 2),
            (0, 1),
            (0, 2),
            (1, 2),
            (3, 3),
            (4, 4),
            (5, 5),
        ],
        "labels": ["C11", "C22", "C33", "C12", "C13", "C23", "C44", "C55", "C66"],
    },
    "tetragonal_7": {
        "indices": [(0, 0), (0, 1), (0, 2), (2, 2), (3, 3), (5, 5), (0, 5)],
        "labels": ["C11", "C12", "C13", "C33", "C44", "C66", "C16"],
    },
    "tetragonal_6": {
        "indices": [(0, 0), (0, 1), (0, 2), (2, 2), (3, 3), (5, 5)],
        "labels": ["C11", "C12", "C13", "C33", "C44", "C66"],
    },
    "trigonal_7": {
        "indices": [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (2, 2), (3, 3)],
        "labels": ["C11", "C12", "C13", "C14", "C15", "C33", "C44"],
    },
    "trigonal_6": {
        "indices": [(0, 0), (0, 1), (0, 2), (0, 3), (2, 2), (3, 3)],
        "labels": ["C11", "C12", "C13", "C14", "C33", "C44"],
    },
    "hexagonal": {
        "indices": [(0, 0), (0, 1), (0, 2), (2, 2), (3, 3)],
        "labels": ["C11", "C12", "C13", "C33", "C44"],
    },
    "cubic": {
        "indices": [(0, 0), (0, 1), (3, 3)],
        "labels": ["C11", "C12", "C44"],
    },
}


def _str_to_array(s: str) -> np.ndarray:
    """
    Convert a string representation of a 6x6 elastic tensor to a NumPy array.

    Parameters
    ----------
    s
        String representation of a 6x6 elastic tensor. The string may
        contain square brackets and whitespace-separated numbers.

    Returns
    -------
    np.ndarray
        A 6x6 NumPy array containing the numeric values from the input string.
    """
    s_clean = s.replace("[", "").replace("]", "")
    return np.fromstring(s_clean, sep=" ").reshape(6, 6)


def _elastic_tensor_array(tensor: Any) -> np.ndarray | None:
    """
    Convert elastic tensor data to a finite 6x6 array.

    Parameters
    ----------
    tensor
        Tensor value loaded from CSV or passed through as a NumPy array.

    Returns
    -------
    np.ndarray | None
        Finite 6x6 tensor array, or None if tensor data is missing/invalid.
    """
    if isinstance(tensor, np.ndarray):
        arr = tensor
    elif isinstance(tensor, str):
        try:
            arr = _str_to_array(tensor)
        except ValueError:
            return None
    else:
        return None

    try:
        arr = np.asarray(arr, dtype=float)
    except (TypeError, ValueError):
        return None

    if arr.shape != (6, 6) or not np.all(np.isfinite(arr)):
        return None
    return arr.copy()


def get_independent_cs(
    c_ref: ArrayLike, c_arr: ArrayLike, crystal_symmetry: str, rtol: float = 0.10
) -> tuple[ArrayLike, ArrayLike]:
    """
    Extract symmetry-independent elastic constants.

    Parameters
    ----------
    c_ref
        Reference Voigt tensor.
    c_arr
        Comparison Voigt tensor.
    crystal_symmetry
        Crystal symmetry label.
    rtol
        Relative tolerance for consistency checks. Default is 0.10.

    Returns
    -------
    tuple of ndarray
        Independent elastic constants for reference and comparison tensors.
    """

    def _allclose(values: ArrayLike) -> bool:
        """
        Check whether all values in an array are close to the first element.

        Parameters
        ----------
        values
            Sequence of numeric values to compare. The first value is taken
            as the reference.

        Returns
        -------
        bool
            True if all values are close to the reference value within the
            specified relative tolerance; False otherwise.
        """
        arr = np.asarray(values)
        return bool(np.all(np.isclose(arr, arr[0], rtol=rtol, atol=0.0)))

    pass_symm_check = True
    for c in [c_ref, c_arr]:
        if c.shape != (6, 6):
            raise ValueError("C must be a 6x6 matrix")

        if crystal_symmetry == "cubic":
            if not _allclose([c[0, 0], c[1, 1], c[2, 2]]):
                pass_symm_check = False
            if not _allclose([c[3, 3], c[4, 4], c[5, 5]]):
                pass_symm_check = False

        elif crystal_symmetry in (
            "hexagonal",
            "trigonal_6",
            "trigonal_7",
            "tetragonal_6",
            "tetragonal_7",
        ):
            if not _allclose([c[0, 0], c[1, 1]]):
                pass_symm_check = False
            if not _allclose([c[3, 3], c[4, 4]]):
                pass_symm_check = False

        elif crystal_symmetry in ("orthorhombic", "monoclinic", "triclinic"):
            pass_symm_check = False

    if pass_symm_check:
        voigt = VOIGT_SYMMETRIES[crystal_symmetry]
        rows, cols = zip(*voigt["indices"], strict=False)
        return c_ref[rows, cols], c_arr[rows, cols]

    voigt = VOIGT_SYMMETRIES["triclinic"]
    rows, cols = zip(*voigt["indices"], strict=False)
    vals_ref = c_ref[rows, cols]
    vals_arr = c_arr[rows, cols]
    tol = 1e-3
    mask = (np.abs(vals_arr) > tol) | (np.abs(vals_ref) > tol)
    return vals_ref[mask], vals_arr[mask]


def _filter_results(df: pd.DataFrame, model_name: str) -> tuple[pd.DataFrame, int]:
    """
    Filter outlier predictions and return remaining data with exclusion count.

    Parameters
    ----------
    df
        Dataframe containing raw benchmark results.
    model_name
        Model whose columns should be filtered..

    Returns
    -------
    tuple[pd.DataFrame, int]
        Filtered dataframe and number of excluded entries.
    """
    mask_bulk = df[f"{K_COLUMN}_{model_name}"].between(-50, 600)
    mask_shear = df[f"{G_COLUMN}_{model_name}"].between(-50, 600)
    valid = df[mask_bulk & mask_shear].copy()
    excluded = len(df) - len(valid)
    return valid, excluded


@pytest.fixture
def elasticity_stats() -> dict[str, dict[str, Any]]:
    """
    Load and cache processed benchmark statistics per model.

    Returns
    -------
    dict[str, dict[str, Any]]
        Aggregated statistics including bulk, shear, elastic tensors, and exclusions.
    """
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict[str, Any]] = {}
    for model_name in MODELS:
        results_path = CALC_PATH / model_name / "moduli_results.csv"
        if not results_path.exists():
            stats[model_name] = {}
            continue
        df = pd.read_csv(results_path)

        # Results may be incomplete, or saved under a different model name
        missing = [
            f"{column}_{name}"
            for column in (K_COLUMN, G_COLUMN, E_TENSOR_COLUMN, SYMMETRY_COLUMN)
            for name in ("DFT", model_name)
            if f"{column}_{name}" not in df.columns
        ]
        if missing:
            warn(
                f"{results_path} has no {', '.join(missing)}. "
                f"Metrics for {model_name} set to NaN.",
                stacklevel=2,
            )
            stats[model_name] = {}
            continue

        filtered, excluded = _filter_results(df, model_name)

        structs_path = CALC_PATH / model_name / "relaxed_structures.extxyz"
        mp_id_to_atoms = {}
        if structs_path.exists():
            all_atoms = read(str(structs_path), index=":")
            mp_id_to_atoms = {str(a.info["mp_id"]): a for a in all_atoms}
            has_structure = filtered["mp_id"].astype(str).isin(mp_id_to_atoms)
            excluded += int((~has_structure).sum())
            filtered = filtered[has_structure].copy()

        stats[model_name] = {
            "bulk": {
                "ref": filtered[f"{K_COLUMN}_DFT"].tolist(),
                "pred": filtered[f"{K_COLUMN}_{model_name}"].tolist(),
            },
            "shear": {
                "ref": filtered[f"{G_COLUMN}_DFT"].tolist(),
                "pred": filtered[f"{G_COLUMN}_{model_name}"].tolist(),
            },
            "elastic_tensor": {
                "ref": filtered[f"{E_TENSOR_COLUMN}_DFT"].tolist(),
                "pred": filtered[f"{E_TENSOR_COLUMN}_{model_name}"].tolist(),
            },
            "crystal_system": {
                "ref": filtered[f"{SYMMETRY_COLUMN}_DFT"].tolist(),
                "pred": filtered[f"{SYMMETRY_COLUMN}_{model_name}"].tolist(),
            },
            "mp_ids": filtered["mp_id"].tolist(),
            "excluded": excluded,
        }

        if mp_id_to_atoms:
            struct_dir = OUT_PATH / model_name
            struct_dir.mkdir(parents=True, exist_ok=True)
            for i, mp_id in enumerate(filtered["mp_id"].tolist()):
                atoms = mp_id_to_atoms[str(mp_id)]
                write_xyz(str(struct_dir / f"{i}.xyz"), atoms)

    return stats


@pytest.fixture
def bulk_mae(elasticity_stats: dict[str, dict[str, Any]]) -> dict[str, float | None]:
    """
    Compute MAE for bulk modulus predictions.

    Parameters
    ----------
    elasticity_stats
        Aggregated benchmark statistics.

    Returns
    -------
    dict[str, float | None]
        Bulk modulus MAE per model.
    """
    results: dict[str, float | None] = {}
    for model_name in MODELS:
        prop = elasticity_stats[model_name].get("bulk")
        if prop:
            results[model_name] = mae(prop["ref"], prop["pred"])
        else:
            results[model_name] = None
    return results


@pytest.fixture
def shear_mae(elasticity_stats: dict[str, dict[str, Any]]) -> dict[str, float | None]:
    """
    Compute MAE for shear modulus predictions.

    Parameters
    ----------
    elasticity_stats
        Aggregated benchmark statistics.

    Returns
    -------
    dict[str, float | None]
        Shear modulus MAE per model.
    """
    results: dict[str, float | None] = {}
    for model_name in MODELS:
        prop = elasticity_stats.get(model_name, {}).get("shear")
        if prop:
            results[model_name] = mae(prop["ref"], prop["pred"])
        else:
            results[model_name] = None
    return results


@pytest.fixture
def elastic_tensor_mae(
    elasticity_stats: dict[str, dict[str, Any]],
) -> dict[str, float | None]:
    """
    Compute MAE for elastic tensor predictions.

    Parameters
    ----------
    elasticity_stats
        Aggregated benchmark statistics.

    Returns
    -------
    dict[str, float | None]
        Elastic tensor MAE per model.
    """
    results: dict[str, float | None] = {}
    for model_name in MODELS:
        prop = elasticity_stats.get(model_name, {}).get("elastic_tensor")
        crystal_system = elasticity_stats.get(model_name, {}).get("crystal_system")
        if prop is None or not prop["ref"]:
            results[model_name] = None
            continue

        tensor_maes = []
        for r, p, cs in zip(
            prop["ref"], prop["pred"], crystal_system["ref"], strict=False
        ):
            r_arr = _elastic_tensor_array(r)
            p_arr = _elastic_tensor_array(p)
            if r_arr is None or p_arr is None:
                continue
            r_arr[np.abs(r_arr) < 0.01] = 0.0
            p_arr[np.abs(p_arr) < 0.01] = 0.0
            r_vals, p_vals = get_independent_cs(r_arr, p_arr, cs)
            tensor_maes.append(mae(r_vals, p_vals))
        results[model_name] = float(np.mean(tensor_maes)) if tensor_maes else None
    return results


@pytest.fixture
def density_trajectories(elasticity_stats: dict[str, dict[str, Any]]) -> None:
    """
    Write density-scatter trajectory files for WEAS structure viewing.

    Parameters
    ----------
    elasticity_stats
        Aggregated benchmark statistics.
    """
    for model_name in MODELS:
        stats = elasticity_stats[model_name]
        mp_ids = stats.get("mp_ids")
        if mp_ids is None:
            continue
        struct_dir = OUT_PATH / model_name
        for prop_key, traj_subdir in [
            ("bulk", "density_bulk"),
            ("shear", "density_shear"),
        ]:
            prop = stats[prop_key]
            if not prop["ref"]:
                continue
            write_density_trajectories(
                labels_list=list(range(len(mp_ids))),
                ref_vals=prop["ref"],
                pred_vals=prop["pred"],
                struct_dir=struct_dir,
                traj_dir=OUT_PATH / model_name / traj_subdir,
                struct_filename_builder=lambda i: f"{i}.xyz",
            )


@pytest.fixture
def elastic_tensor_violin(elasticity_stats: dict[str, dict[str, Any]]) -> None:
    """
    Build and save per-model violin figures of per-material elastic tensor MAE.

    Parameters
    ----------
    elasticity_stats
        Aggregated benchmark statistics including per-material tensor data.
    """
    violin_data: dict[str, dict] = {}
    for model_name in MODELS:
        prop = elasticity_stats.get(model_name, {}).get("elastic_tensor")
        crystal_system = elasticity_stats.get(model_name, {}).get("crystal_system")
        mp_ids = elasticity_stats.get(model_name, {}).get("mp_ids", [])
        if prop is None or not prop["ref"]:
            continue

        tensor_maes = []
        labels = []
        for r, p, cs, mp_id in zip(
            prop["ref"], prop["pred"], crystal_system["ref"], mp_ids, strict=False
        ):
            r_arr = _elastic_tensor_array(r)
            p_arr = _elastic_tensor_array(p)
            if r_arr is None or p_arr is None:
                continue
            r_arr[np.abs(r_arr) < 0.01] = 0.0
            p_arr[np.abs(p_arr) < 0.01] = 0.0
            r_vals, p_vals = get_independent_cs(r_arr, p_arr, cs)
            tensor_maes.append(mae(r_vals, p_vals))
            labels.append(str(mp_id))

        if not tensor_maes:
            continue

        fig = build_violin_distribution(
            values=tensor_maes,
            labels=labels,
            title="Elastic tensor MAE distribution",
            yaxis_title="MAE / GPa",
            hovertemplate="Material: %{text}<br>MAE: %{y:.2f} GPa<extra></extra>",
        )
        violin_data[model_name] = fig.to_dict()

    violin_path = OUT_PATH / "figure_elastic_tensor_violin.json"

    # Preserve figures for models not being analysed
    violin_data = merge_saved_models(violin_data, violin_path)

    with open(violin_path, "w") as f:
        json.dump(violin_data, f)


@pytest.fixture
@plot_density_scatter(
    filename=OUT_PATH / "figure_bulk_density.json",
    title="Bulk modulus density plot",
    x_label="Reference bulk modulus / GPa",
    y_label="Predicted bulk modulus / GPa",
    annotation_metadata={"excluded": "Excluded"},
)
def bulk_density(elasticity_stats: dict[str, dict[str, Any]]) -> dict[str, dict]:
    """
    Prepare density scatter data for bulk modulus.

    Parameters
    ----------
    elasticity_stats
        Aggregated benchmark statistics.

    Returns
    -------
    dict[str, dict]
        Density-scatter data per model.
    """
    return build_density_inputs(MODELS, elasticity_stats, "bulk", metric_fn=mae)


@pytest.fixture
@plot_density_scatter(
    filename=OUT_PATH / "figure_shear_density.json",
    title="Shear modulus density plot",
    x_label="Reference shear modulus / GPa",
    y_label="Predicted shear modulus / GPa",
    annotation_metadata={"excluded": "Excluded"},
)
def shear_density(elasticity_stats: dict[str, dict[str, Any]]) -> dict[str, dict]:
    """
    Prepare density scatter data for shear modulus.

    Parameters
    ----------
    elasticity_stats
        Aggregated benchmark statistics.

    Returns
    -------
    dict[str, dict]
        Density-scatter data per model.
    """
    return build_density_inputs(MODELS, elasticity_stats, "shear", metric_fn=mae)


@pytest.fixture
@build_table(
    filename=OUT_PATH / "elasticity_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(
    bulk_mae: dict[str, float | None],
    shear_mae: dict[str, float | None],
    elastic_tensor_mae: dict[str, float | None],
) -> dict[str, dict]:
    """
    Aggregate all elasticity metrics.

    Parameters
    ----------
    bulk_mae
        Bulk modulus MAE per model.
    shear_mae
        Shear modulus MAE per model.
    elastic_tensor_mae
        Elastic tensor MAE per model.

    Returns
    -------
    dict[str, dict]
        Dictionary mapping metric names to model values.
    """
    return {
        "Bulk modulus MAE": bulk_mae,
        "Shear modulus MAE": shear_mae,
        "Elasticity tensor MAE": elastic_tensor_mae,
    }


@pytest.mark.test_suite("mace-multihead")
def test_elasticity(
    metrics: dict[str, dict],
    bulk_density: dict[str, dict],
    shear_density: dict[str, dict],
    elastic_tensor_violin: None,
    density_trajectories: None,
) -> None:
    """
    Run elasticity analysis.

    Parameters
    ----------
    metrics
        Benchmark metric values.
    bulk_density
        Density scatter data for bulk modulus.
    shear_density
        Density scatter data for shear modulus.
    elastic_tensor_violin
        Saves per-material elastic tensor MAE violin figures.
    density_trajectories
        Writes density-scatter trajectory files for WEAS structure viewing.
    """
    get_struct_info(
        calc_path=CALC_PATH,
        glob_pattern="relaxed_structures.extxyz",
        write_info=True,
        write_structs=False,
        out_path=OUT_PATH,
    )
