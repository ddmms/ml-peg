"""Analyse Elemental TM Vacancy Formation Energies benchmark."""

from __future__ import annotations

from pathlib import Path

from ase.io import read, write
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_parity
from ml_peg.analysis.utils.utils import get_struct_info, load_metrics_config, mae
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "bulk_crystal" / "elemental_tm_vacancies" / "outputs"
OUT_PATH = APP_ROOT / "data" / "bulk_crystal" / "elemental_tm_vacancies"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)


INFO = get_struct_info(
    calc_path=CALC_PATH,
    glob_pattern="*.xyz",
    index="0",
    info_keys=["system", "ref"],
    include_filenames=True,
    write_info=True,
    write_structs=False,
    out_path=OUT_PATH,
)

# Reference values are taken from the mock calculation, which is always complete
REF_ENERGIES = INFO["ref"]


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_vacancy_formation_energies.json",
    title="Elemental TM Vacancy Formation Enthalpies",
    x_label="Reference Vacancy Formation Enthalpy / eV",
    y_label="Predicted Vacancy Formation Enthalpy / eV",
    hoverdata={
        "System": INFO["system"],
    },
)
def vacancy_formation_energies() -> dict[str, list]:
    """
    Get vacancy formation energies for all systems.

    Returns
    -------
    dict[str, list]
        Dictionary of reference and predicted vacancy formation energies.
    """
    results = {"ref": list(REF_ENERGIES)} | {mlip: [] for mlip in MODELS}

    for model_name in MODELS:
        for label in INFO["filenames"]:
            xyz_file = CALC_PATH / model_name / f"{label}.xyz"
            if not xyz_file.exists():
                results[model_name].append(float("nan"))
                continue

            structs = read(xyz_file, index=":")

            bulk_energy = structs[0].get_potential_energy()
            num_atoms = len(structs[0])
            vacancy_energy = structs[1].get_potential_energy()

            results[model_name].append(
                vacancy_energy - ((num_atoms - 1) / num_atoms) * bulk_energy
            )

    return results


@pytest.fixture
def vacancy_formation_errors(vacancy_formation_energies) -> dict[str, float]:
    """
    Get mean absolute error for vacancy formation energies.

    Parameters
    ----------
    vacancy_formation_energies
        Dictionary of reference and predicted vacancy formation energies.

    Returns
    -------
    dict[str, float]
        Dictionary of predicted vacancy formation energy errors for all models.
    """
    results = {}
    for model_name in MODELS:
        if vacancy_formation_energies[model_name]:
            results[model_name] = mae(
                vacancy_formation_energies["ref"],
                vacancy_formation_energies[model_name],
            )
        else:
            results[model_name] = None
    return results


@pytest.fixture
@build_table(
    filename=OUT_PATH / "vacancy_formation_energies_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
)
def metrics(vacancy_formation_errors: dict[str, float]) -> dict[str, dict]:
    """
    Get all Vacancy Formation Energies metrics.

    Parameters
    ----------
    vacancy_formation_errors
        Mean absolute errors for all systems.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    return {
        "MAE": vacancy_formation_errors,
    }


def test_vacancy_formation_energies(metrics: dict[str, dict]) -> None:
    """
    Run test to assess a model on elemental TM vac. form. energies.

    Parameters
    ----------
    metrics
        All elemental TM vacancy formation energies metrics.
    """
    # Write bulk and vacancy structures from the mock calculation for the app
    structs_dir = OUT_PATH / "mock"
    structs_dir.mkdir(parents=True, exist_ok=True)
    for label in INFO["filenames"]:
        structs = read(CALC_PATH / "mock" / f"{label}.xyz", index=":")
        write(structs_dir / f"{label}.xyz", structs)
