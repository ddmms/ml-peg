"""Analyse lanthanide isomer complex benchmark."""

from __future__ import annotations

from pathlib import Path

from ase import units
from ase.io import read
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_parity
from ml_peg.analysis.utils.run_log import completed_models, reference_path
from ml_peg.analysis.utils.utils import get_struct_info, load_metrics_config, mae
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "f_block" / "isomer_complexes" / "outputs"
OUT_PATH = APP_ROOT / "data" / "f_block" / "isomer_complexes"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)

EV_TO_KCAL = units.mol / units.kcal

INFO = get_struct_info(
    calc_path=CALC_PATH,
    write_info=True,
    write_structs=True,
    include_filenames=True,
    out_path=OUT_PATH,
)

LABELS = {}
for stem in INFO["filenames"]:
    system = stem.split("_iso")[0]
    parts = stem.split("_")
    isomer = parts[2]
    LABELS.setdefault(system, []).append(isomer)
for k in LABELS:
    LABELS[k] = sorted(LABELS[k])


def build_hoverdata() -> dict[str, list[str]]:
    """
    Build hoverdata dictionary for parity plot.

    Returns
    -------
    dict[str, list[str]]
        Dictionary with "System" and "Isomer" keys for hover information.
    """
    return {
        "System": [stem.split("_iso")[0] for stem in INFO["filenames"]],
        "Isomer": [stem.split("_")[2] for stem in INFO["filenames"]],
    }


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_isomer_complexes.json",
    title="Lanthanide isomer relative energies",
    x_label="r2SCAN-3c Delta E (kcal/mol)",
    y_label="Model Delta E (kcal/mol)",
    hoverdata=build_hoverdata(),
)
def isomer_relative_energies() -> dict[str, list]:
    """
    Build parity data for lanthanide isomer complexes benchmark.

    Returns
    -------
    dict[str, list]
        Reference and per-model relative energies.
    """
    results = {"ref": []} | {mlip: [] for mlip in MODELS}

    # References come from the same calculation as the isomer labels
    ref_dir = reference_path(CALC_PATH)
    for system, isomers in LABELS.items():
        energies = [
            read(ref_dir / f"{system}_{isomer}.xyz").info.get("ref_energy") * EV_TO_KCAL
            for isomer in isomers
        ]
        results["ref"].extend(energy - min(energies) for energy in energies)

    for model_name in completed_models(CALC_PATH, MODELS):
        model_dir = CALC_PATH / model_name

        for system, isomers in LABELS.items():
            paths = [model_dir / f"{system}_{isomer}.xyz" for isomer in isomers]

            # Energies are relative within a system, so one missing isomer
            # leaves the rest of that system with nothing to measure against
            if not all(path.exists() for path in paths):
                results[model_name].extend([float("nan")] * len(isomers))
                continue

            energies = [
                read(path).info.get("model_energy") * EV_TO_KCAL for path in paths
            ]
            results[model_name].extend(energy - min(energies) for energy in energies)

    return results


@pytest.fixture
def isomer_complex_errors(isomer_relative_energies) -> dict[str, float | None]:
    """
    Get mean absolute error for relative energies.

    Parameters
    ----------
    isomer_relative_energies
        Dictionary of reference and predicted relative energies.

    Returns
    -------
    dict[str, float]
        Dictionary of predicted relative energy errors for all models.
    """
    results: dict[str, float | None] = {}
    refs = isomer_relative_energies["ref"]
    for model_name in MODELS:
        preds = isomer_relative_energies.get(model_name, [])

        # Reference energies come from the models, so are missing if none ran
        if len(refs) != len(preds):
            results[model_name] = None
            continue

        pairs = [
            (ref, pred)
            for ref, pred in zip(refs, preds, strict=True)
            if pred is not None
        ]
        if not pairs:
            results[model_name] = None
            continue
        ref_vals, pred_vals = zip(*pairs, strict=True)
        results[model_name] = mae(list(ref_vals), list(pred_vals))
    return results


@pytest.fixture
@build_table(
    filename=OUT_PATH / "isomer_complexes_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(isomer_complex_errors: dict[str, float | None]) -> dict[str, dict]:
    """
    Collect metrics for lanthanide isomer complexes.

    Parameters
    ----------
    isomer_complex_errors
        Mean absolute errors for all models.

    Returns
    -------
    dict[str, dict]
        Metrics keyed by name for all models.
    """
    return {"MAE": isomer_complex_errors}


@pytest.mark.test_suite("mace-polar-1")
def test_isomer_complexes(metrics: dict[str, dict]) -> None:
    """
    Run lanthanide isomer complexes benchmark analysis.

    Parameters
    ----------
    metrics
        All lanthanide isomer complex metrics.
    """
    return
