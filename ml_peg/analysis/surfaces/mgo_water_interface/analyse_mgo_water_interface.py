"""Analyse unified MgO(100)/water interface benchmark."""

from __future__ import annotations

from pathlib import Path

from ase.io import read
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

EV_TO_MEV = 1000.0
EXPECTED_SUBSET_PAIRS = 24

MODELS = get_model_names(current_models)
D3_MODEL_NAMES = build_dispersion_name_map()
CALC_PATH = CALCS_ROOT / "surfaces" / "mgo_water_interface" / "outputs"
OUT_PATH = APP_ROOT / "data" / "surfaces" / "mgo_water_interface"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)


def abs_mean_bias(ref: list[float], prediction: list[float]) -> float:
    """
    Compute absolute mean signed error |<pred - ref>|.

    Parameters
    ----------
    ref
        Reference vertical energy gaps in meV.
    prediction
        Predicted vertical energy gaps in meV.

    Returns
    -------
    float
        Absolute mean signed error in meV, or NaN if any value is missing.
    """
    if len(ref) != len(prediction) or not ref:
        return float("nan")
    ref_arr = np.asarray(ref, dtype=float)
    pred_arr = np.asarray(prediction, dtype=float)
    if not np.isfinite(ref_arr).all() or not np.isfinite(pred_arr).all():
        return float("nan")
    return float(np.abs(np.mean(pred_arr - ref_arr)))


# Verify mock reference calculation is complete before reading structures
reference_path(CALC_PATH)

# Extract metadata across all 48 unified pairs from mock calculation
try:
    SYSTEM_INFO = get_struct_info(
        calc_path=CALC_PATH,
        include_filenames=True,
        per_file_info={
            "system": lambda structs: str(structs[0].info["system"]),
            "subset": lambda structs: str(structs[0].info["subset"]),
            "ref_meV": lambda structs: float(structs[0].info["ref"]) * EV_TO_MEV,
        },
        write_info=True,
        write_structs=True,
        out_path=OUT_PATH,
    )
except pytest.skip.Exception:
    raise
except Exception as exc:
    pytest.skip(
        "Failed to read mock reference outputs for mgo_water_interface "
        f"({type(exc).__name__}: {exc}). Please re-run mock calculation.",
        allow_module_level=True,
    )

L1L2_INDICES = [i for i, sub in enumerate(SYSTEM_INFO["subset"]) if sub == "l1l2"]
DISSOC_INDICES = [i for i, sub in enumerate(SYSTEM_INFO["subset"]) if sub == "dissoc"]

if (
    len(L1L2_INDICES) != EXPECTED_SUBSET_PAIRS
    or len(DISSOC_INDICES) != EXPECTED_SUBSET_PAIRS
):
    pytest.skip(
        "Incomplete mock reference outputs for mgo_water_interface: "
        f"found {len(L1L2_INDICES)} L1/L2 and {len(DISSOC_INDICES)} dissoc pairs "
        f"(expected {EXPECTED_SUBSET_PAIRS} each). Please re-run mock calculation.",
        allow_module_level=True,
    )

L1L2_FILENAMES = [SYSTEM_INFO["filenames"][i] for i in L1L2_INDICES]
L1L2_SYSTEMS = [SYSTEM_INFO["system"][i] for i in L1L2_INDICES]
L1L2_REF_MEV = [SYSTEM_INFO["ref_meV"][i] for i in L1L2_INDICES]

DISSOC_FILENAMES = [SYSTEM_INFO["filenames"][i] for i in DISSOC_INDICES]
DISSOC_SYSTEMS = [SYSTEM_INFO["system"][i] for i in DISSOC_INDICES]
DISSOC_REF_MEV = [SYSTEM_INFO["ref_meV"][i] for i in DISSOC_INDICES]

if not (np.isfinite(L1L2_REF_MEV).all() and np.isfinite(DISSOC_REF_MEV).all()):
    pytest.skip(
        "Non-finite reference energies in mock outputs for mgo_water_interface. "
        "Please re-run mock calculation.",
        allow_module_level=True,
    )


def _collect_subset_gaps(
    filenames: list[str], ref_values: list[float]
) -> dict[str, list[float]]:
    """
    Read predicted vertical energy gaps dE = E(frame 1) - E(frame 0) in meV.

    Parameters
    ----------
    filenames
        Ordered structure stems for the requested subset.
    ref_values
        Reference vertical energy gaps in meV matching ``filenames``.

    Returns
    -------
    dict[str, list[float]]
        Mapping of ``"ref"`` and each model name to vertical gaps in meV.
    """
    results: dict[str, list[float]] = {"ref": list(ref_values)} | {
        mlip: [] for mlip in MODELS
    }
    for model_name in completed_models(CALC_PATH, MODELS):
        model_dir = CALC_PATH / model_name
        for filename in filenames:
            xyz_file = model_dir / f"{filename}.xyz"
            if not xyz_file.exists():
                results[model_name].append(float("nan"))
                continue
            try:
                structs = read(xyz_file, index=":")
                if len(structs) < 2:
                    results[model_name].append(float("nan"))
                    continue
                e_0 = float(structs[0].get_potential_energy())
                e_1 = float(structs[1].get_potential_energy())
            except Exception:
                results[model_name].append(float("nan"))
                continue
            if not (np.isfinite(e_0) and np.isfinite(e_1)):
                results[model_name].append(float("nan"))
                continue
            results[model_name].append((e_1 - e_0) * EV_TO_MEV)
    return results


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_l1l2_vertical_gaps.json",
    title="MgO(100)/water L1/L2 hydroxide proton-transfer vertical gaps",
    x_label="RPA@PBE0/CBS ΔE (E_B − E_A) / meV",
    y_label="Predicted ΔE (E_B − E_A) / meV",
    hoverdata={
        "Configuration": L1L2_SYSTEMS,
    },
)
def l1l2_vertical_gaps() -> dict[str, list[float]]:
    """
    Get L1/L2 hydroxide vertical gaps dE = E(B) - E(A) in meV.

    Returns
    -------
    dict[str, list[float]]
        Reference and predicted vertical gaps in meV for 24 L1/L2 pairs.
    """
    return _collect_subset_gaps(L1L2_FILENAMES, L1L2_REF_MEV)


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_dissoc_vertical_gaps.json",
    title="MgO(100)/water interfacial water dissociation vertical gaps",
    x_label="CP2K revPBE0-D3(0) ΔE_diss (E_D − E_M) / meV",
    y_label="Predicted ΔE_diss (E_D − E_M) / meV",
    hoverdata={
        "Configuration": DISSOC_SYSTEMS,
    },
)
def dissoc_vertical_gaps() -> dict[str, list[float]]:
    """
    Get interfacial water dissociation vertical gaps dE = E(D) - E(M) in meV.

    Returns
    -------
    dict[str, list[float]]
        Reference and predicted vertical gaps in meV for 24 M/D pairs.
    """
    return _collect_subset_gaps(DISSOC_FILENAMES, DISSOC_REF_MEV)


@pytest.fixture
def l1l2_mae(l1l2_vertical_gaps: dict[str, list[float]]) -> dict[str, float]:
    """
    Compute MAE of L1/L2 hydroxide vertical gaps in meV.

    Parameters
    ----------
    l1l2_vertical_gaps
        Reference and predicted L1/L2 vertical gaps in meV.

    Returns
    -------
    dict[str, float]
        Mapping of model name to L1/L2 MAE in meV.
    """
    return {
        model_name: float(
            mae(l1l2_vertical_gaps["ref"], l1l2_vertical_gaps[model_name])
        )
        for model_name in MODELS
    }


@pytest.fixture
def l1l2_abs_bias(
    l1l2_vertical_gaps: dict[str, list[float]],
) -> dict[str, float]:
    """
    Compute |Mean Bias| of L1/L2 hydroxide vertical gaps in meV.

    Parameters
    ----------
    l1l2_vertical_gaps
        Reference and predicted L1/L2 vertical gaps in meV.

    Returns
    -------
    dict[str, float]
        Mapping of model name to L1/L2 |Mean Bias| in meV.
    """
    return {
        model_name: abs_mean_bias(
            l1l2_vertical_gaps["ref"], l1l2_vertical_gaps[model_name]
        )
        for model_name in MODELS
    }


@pytest.fixture
def dissoc_mae(
    dissoc_vertical_gaps: dict[str, list[float]],
) -> dict[str, float]:
    """
    Compute MAE of interfacial water dissociation vertical gaps in meV.

    Parameters
    ----------
    dissoc_vertical_gaps
        Reference and predicted dissociation vertical gaps in meV.

    Returns
    -------
    dict[str, float]
        Mapping of model name to dissociation MAE in meV.
    """
    return {
        model_name: float(
            mae(dissoc_vertical_gaps["ref"], dissoc_vertical_gaps[model_name])
        )
        for model_name in MODELS
    }


@pytest.fixture
def dissoc_abs_bias(
    dissoc_vertical_gaps: dict[str, list[float]],
) -> dict[str, float]:
    """
    Compute |Mean Bias| of interfacial water dissociation vertical gaps in meV.

    Parameters
    ----------
    dissoc_vertical_gaps
        Reference and predicted dissociation vertical gaps in meV.

    Returns
    -------
    dict[str, float]
        Mapping of model name to dissociation |Mean Bias| in meV.
    """
    return {
        model_name: abs_mean_bias(
            dissoc_vertical_gaps["ref"], dissoc_vertical_gaps[model_name]
        )
        for model_name in MODELS
    }


@pytest.fixture
@build_table(
    filename=OUT_PATH / "mgo_water_interface_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
    mlip_name_map=D3_MODEL_NAMES,
)
def metrics(
    l1l2_mae: dict[str, float],
    l1l2_abs_bias: dict[str, float],
    dissoc_mae: dict[str, float],
    dissoc_abs_bias: dict[str, float],
) -> dict[str, dict[str, float]]:
    """
    Collect all four unified MgO(100)/water interface benchmark metrics.

    Parameters
    ----------
    l1l2_mae
        L1/L2 hydroxide gap MAE in meV.
    l1l2_abs_bias
        L1/L2 hydroxide gap |Mean Bias| in meV.
    dissoc_mae
        Interfacial water dissociation gap MAE in meV.
    dissoc_abs_bias
        Interfacial water dissociation gap |Mean Bias| in meV.

    Returns
    -------
    dict[str, dict[str, float]]
        Metric names and per-model values.
    """
    return {
        "L1/L2 MAE": l1l2_mae,
        "L1/L2 Abs Mean Bias": l1l2_abs_bias,
        "Dissoc MAE": dissoc_mae,
        "Dissoc Abs Mean Bias": dissoc_abs_bias,
    }


def test_mgo_water_interface(metrics: dict[str, dict[str, float]]) -> None:
    """
    Run unified MgO(100)/water interface analysis test.

    Parameters
    ----------
    metrics
        All four MgO(100)/water interface metrics.
    """
    return
