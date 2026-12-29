"""Analyse OSOS TAEs benchmark results."""

from __future__ import annotations

import json
from pathlib import Path
from warnings import warn

from ase import units
from ase.io import read
import numpy as np
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_density_scatter
from ml_peg.analysis.utils.run_log import completed_models, reference_path
from ml_peg.analysis.utils.utils import get_struct_info, load_metrics_config, mae
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "thermochemistry" / "OSOS" / "outputs"
OUT_PATH = APP_ROOT / "data" / "thermochemistry" / "OSOS"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, _ = load_metrics_config(METRICS_CONFIG_PATH)

EV_TO_KCAL_PER_MOL = units.mol / units.kcal

INFO = get_struct_info(
    calc_path=CALC_PATH,
    glob_pattern="*.xyz",
    info_keys=["mol_id"],
    write_info=True,
    write_structs=True,
    out_path=OUT_PATH,
)

MOL_IDS_PATH = CALC_PATH / "mol_ids.json"
if not MOL_IDS_PATH.exists():
    pytest.skip(
        f"{MOL_IDS_PATH} does not exist. Please run the benchmark calculation.",
        allow_module_level=True,
    )
MOL_IDS = tuple(json.loads(MOL_IDS_PATH.read_text()))

PRED_KEY = "tae_pred"
REF_KEY = "tae_ref"


@pytest.fixture
@plot_density_scatter(
    title="Total Atomization Energy",
    x_label="Reference TAE (kcal/mol)",
    y_label="Predicted TAE (kcal/mol)",
    filename=OUT_PATH / "OSOS_density_plot.json",
    point_metadata={"id": "Molecule"},
)
def tae() -> dict[str, list[float]]:
    """
    Get tae for all systems.

    Returns
    -------
    dict[str, dict]
        Dictionary of reference and predicted tae.
    """
    # Reference TAE of every molecule, read from the reference calculation
    ref_dir = reference_path(CALC_PATH)
    refs = [
        float(read(ref_dir / f"{mol_id}.xyz").info[REF_KEY]) * EV_TO_KCAL_PER_MOL
        for mol_id in MOL_IDS
    ]

    results = {}
    for model_name in completed_models(CALC_PATH, MODELS):
        model_path = CALC_PATH / model_name

        preds = []
        for mol_id in MOL_IDS:
            xyz_file = model_path / f"{mol_id}.xyz"

            try:
                atoms = read(xyz_file)
                preds.append(float(atoms.info[PRED_KEY]) * EV_TO_KCAL_PER_MOL)
            except Exception as exc:
                warn(
                    f"Skipping unreadable {model_name}/{mol_id}.xyz: {exc}",
                    stacklevel=2,
                )
                preds.append(np.nan)

        # A model missing, or unable to read any prediction is left unscored
        if not np.all(np.isfinite(preds)):
            continue

        results[model_name] = {
            "pred": preds,
            "ref": refs,
            "point_meta": {"id": list(MOL_IDS)},
        }

    return results


@pytest.fixture
def tae_errors(tae) -> dict[str, float]:
    """
    Get mean absolute error for tae.

    Parameters
    ----------
    tae
        Dictionary of reference and predicted tae.

    Returns
    -------
    dict[str, float]
        Dictionary of predicted tae errors for all models.
    """
    results = {}
    for model_name in MODELS:
        if tae.get(model_name):
            results[model_name] = mae(tae[model_name]["ref"], tae[model_name]["pred"])
        else:
            results[model_name] = np.nan
    return results


@pytest.fixture
@build_table(
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    filename=OUT_PATH / "OSOS_table.json",
)
def metrics(tae_errors: dict[str, list]) -> dict[str, list]:
    """
    Get all OSOS TAEs metrics.

    Parameters
    ----------
    tae_errors
        Mean absolute errors for all systems.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    return {
        "MAE": tae_errors,
    }


def test_osos(metrics: dict[str, list]) -> None:
    """
    Run OSOS TAEs analysis.

    Parameters
    ----------
    metrics : dict[str, dict]
        OSOS TAEs metric results provided by fixtures.
    """
    return
