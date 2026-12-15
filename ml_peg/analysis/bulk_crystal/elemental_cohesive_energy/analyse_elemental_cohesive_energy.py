"""Analyse elemental cohesive energy benchmark."""

from __future__ import annotations

from pathlib import Path
from warnings import warn

from ase import Atoms
from ase.io import read, write
import numpy as np
import pytest
import yaml

from ml_peg.analysis.utils.decorators import build_table, plot_parity
from ml_peg.analysis.utils.utils import load_metrics_config, mae, write_element_info
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "bulk_crystal" / "elemental_cohesive_energy" / "outputs"
OUT_PATH = APP_ROOT / "data" / "bulk_crystal" / "elemental_cohesive_energy"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)

with open(CALC_PATH.parent / "reference.yml", encoding="utf8") as file:
    REFERENCE = yaml.safe_load(file)

# Keep the same ordering for predictions, reference values and plot labels,
# even if the mock calculation is incomplete.
ELEMENTS = sorted(REFERENCE)


def read_structures(struct_file: Path) -> list[Atoms] | None:
    """
    Read the relaxed crystal and isolated atom of one element.

    Parameters
    ----------
    struct_file
        File written by the calculation for one element.

    Returns
    -------
    list[Atoms] | None
        Crystal and isolated atom, or None if the file is incomplete or unreadable.
    """
    try:
        structs = read(struct_file, index=":")
        if len(structs) != 2:
            raise ValueError(f"expected 2 structures, found {len(structs)}")
        for struct in structs:
            if not np.isfinite(struct.get_potential_energy()):
                raise ValueError("non-finite energy")
        if not isinstance(structs[0].info.get("converged"), (bool, np.bool_)):
            raise ValueError("missing or invalid crystal convergence flag")
    except Exception as exc:
        warn(f"Skipping {struct_file}: {exc}", stacklevel=2)
        return None
    return structs


@pytest.fixture
def structures() -> dict[str, dict[str, list[Atoms]]]:
    """
    Read relaxed crystal and isolated atom for all elements.

    Returns
    -------
    dict[str, dict[str, list[Atoms]]]
        Crystal and isolated atom for each element with outputs, for all models.
    """
    write_element_info([[symbol] for symbol in ELEMENTS], OUT_PATH)
    results = {mlip: {} for mlip in MODELS}

    for model_name in MODELS:
        for name in ELEMENTS:
            struct_file = CALC_PATH / model_name / f"{name}.xyz"
            if not struct_file.is_file():
                continue

            # An incomplete file is treated as a failed element, giving NaN below
            structs = read_structures(struct_file)
            if structs is None:
                continue
            results[model_name][name] = structs

            # Copy individual structure files to app data directory
            structs_dir = OUT_PATH / model_name
            structs_dir.mkdir(parents=True, exist_ok=True)
            write(structs_dir / f"{name}.xyz", results[model_name][name])

    return results


@pytest.fixture
def cohesive_energies(structures: dict[str, dict[str, list[Atoms]]]) -> dict[str, list]:
    """
    Get predicted cohesive energies for all elements.

    Parameters
    ----------
    structures
        Crystal and isolated atom for each element with outputs, for all models.

    Returns
    -------
    dict[str, list]
        Dictionary of predicted cohesive energies for all models.
    """
    results = {mlip: [] for mlip in MODELS}

    for model_name in MODELS:
        for name in ELEMENTS:
            if name not in structures[model_name]:
                results[model_name].append(np.nan)
                continue

            crystal, atom = structures[model_name][name]
            results[model_name].append(
                atom.get_potential_energy()
                - crystal.get_potential_energy() / len(crystal)
            )

    return results


@pytest.fixture
def unconverged_relaxations(
    structures: dict[str, dict[str, list[Atoms]]],
) -> dict[str, float]:
    """
    Count bulk relaxations that did not converge.

    Unconverged energies are kept in the MAEs, as a crystal above its minimum
    underestimates the cohesive energy.

    Parameters
    ----------
    structures
        Crystal and isolated atom for each element with outputs, for all models.

    Returns
    -------
    dict[str, float]
        Number of unconverged relaxations for all models, or NaN for incomplete results.
    """
    return {
        mlip: (
            sum(
                not crystal.info["converged"]
                for crystal, _ in structures[mlip].values()
            )
            if structures[mlip].keys() == REFERENCE.keys()
            else np.nan
        )
        for mlip in MODELS
    }


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_cohesive_energies_pbe.json",
    title="Cohesive energies",
    x_label="PBE cohesive energy / eV/atom",
    y_label="Predicted cohesive energy / eV/atom",
    hoverdata={"Element": ELEMENTS},
)
def cohesive_energies_pbe(cohesive_energies: dict[str, list]) -> dict[str, list]:
    """
    Get PBE and predicted cohesive energies for all elements.

    Parameters
    ----------
    cohesive_energies
        Dictionary of predicted cohesive energies for all models.

    Returns
    -------
    dict[str, list]
        Dictionary of PBE and predicted cohesive energies.
    """
    return {"ref": [REFERENCE[name]["pbe"] for name in ELEMENTS]} | cohesive_energies


@pytest.fixture
@plot_parity(
    filename=OUT_PATH / "figure_cohesive_energies_exp.json",
    title="Cohesive energies",
    x_label="Experimental cohesive energy / eV/atom",
    y_label="Predicted cohesive energy / eV/atom",
    hoverdata={"Element": ELEMENTS},
)
def cohesive_energies_exp(cohesive_energies: dict[str, list]) -> dict[str, list]:
    """
    Get experimental and predicted cohesive energies for all elements.

    Parameters
    ----------
    cohesive_energies
        Dictionary of predicted cohesive energies for all models.

    Returns
    -------
    dict[str, list]
        Dictionary of experimental and predicted cohesive energies.
    """
    return {"ref": [REFERENCE[name]["experiment"] for name in ELEMENTS]} | (
        cohesive_energies
    )


@pytest.fixture
@build_table(
    filename=OUT_PATH / "elemental_cohesive_energy_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(
    cohesive_energies_pbe: dict[str, list],
    cohesive_energies_exp: dict[str, list],
    unconverged_relaxations: dict[str, float],
) -> dict[str, dict]:
    """
    Get all elemental cohesive energy metrics.

    Parameters
    ----------
    cohesive_energies_pbe
        Dictionary of PBE and predicted cohesive energies.
    cohesive_energies_exp
        Dictionary of experimental and predicted cohesive energies.
    unconverged_relaxations
        Number of unconverged relaxations for all models.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    return {
        "MAE (PBE)": {
            mlip: mae(cohesive_energies_pbe["ref"], cohesive_energies_pbe[mlip])
            for mlip in MODELS
        },
        "MAE (Experimental)": {
            mlip: mae(cohesive_energies_exp["ref"], cohesive_energies_exp[mlip])
            for mlip in MODELS
        },
        "Unconverged relaxations": unconverged_relaxations,
    }


def test_elemental_cohesive_energy(metrics: dict[str, dict]) -> None:
    """
    Run elemental cohesive energy test.

    Parameters
    ----------
    metrics
        All elemental cohesive energy metrics.
    """
    return
