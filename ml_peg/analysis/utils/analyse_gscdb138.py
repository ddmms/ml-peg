"""Analyse GSCDB138 for arbitrary subsets."""

from __future__ import annotations

from pathlib import Path

from ase import units
from ase.io import read
import numpy as np

from ml_peg.analysis.utils.decorators import build_table, plot_parity
from ml_peg.analysis.utils.utils import build_dispersion_name_map, get_struct_info, mae
from ml_peg.app.utils.utils import Thresholds
from ml_peg.models import current_models
from ml_peg.models.get_models import load_models

MODELS = load_models(current_models)
DISPERSION_NAME_MAP = build_dispersion_name_map()

EV_TO_KCAL = units.mol / units.kcal


def get_relative_energy(
    dataset: str,
    system_names: list[str],
    ref_energies: list[float],
    calc_path: Path,
    out_path: Path,
) -> dict[str, list]:
    """
    Get all relative energies for a specific dataset.

    Parameters
    ----------
    dataset
        Dataset to get relative energies for.
    system_names
        List of system names to get relative energies for.
    ref_energies
        Reference relative energies, matching `system_names`.
    calc_path
        Path to calculation outputs.
    out_path
        Path to write outputs to.

    Returns
    -------
    dict[str, list]
        Dictionary of all reference and predicted relative energies for a dataset.
    """

    @plot_parity(
        filename=out_path / f"figure_gscdb138_{dataset}.json",
        title=f"GSCDB138 {dataset} relative energies",
        x_label="Reference relative energy / kcal/mol",
        y_label="Predicted relative energy / kcal/mol",
        hoverdata={"System": system_names},
    )
    def relative_energies() -> dict[str, list]:
        """
        Get relative energies for all systems.

        Returns
        -------
        dict[str, list]
            Dictionary of all reference and predicted relative energies.
        """
        results = {"ref": list(ref_energies)} | {mlip: [] for mlip in MODELS}

        for model_name in MODELS:
            model_dir = calc_path / model_name
            for system_name in system_names:
                xyz_path = model_dir / f"{dataset}_{system_name}.xyz"
                if not xyz_path.is_file():
                    results[model_name].append(np.nan)
                    continue
                atoms_list = read(xyz_path, ":")

                results[model_name].append(
                    atoms_list[0].info["model_rel_energy"] * EV_TO_KCAL
                )

        return results

    return relative_energies()


def get_mae(
    dataset: str,
    system_names: list[str],
    ref_energies: list[float],
    calc_path: Path,
    out_path: Path,
) -> dict[str, float]:
    """
    Get mean absolute error for relative energies for a specific dataset.

    Parameters
    ----------
    dataset
        Dataset name to filter by.
    system_names
        List of system names to get relative energies for.
    ref_energies
        Reference relative energies, matching `system_names`.
    calc_path
        Path to calculation outputs.
    out_path
        Path to write outputs to.

    Returns
    -------
    dict[str, float]
        Dictionary of predicted relative energy errors for all models.
    """
    results = {}
    relative_energies = get_relative_energy(
        dataset=dataset,
        system_names=system_names,
        ref_energies=ref_energies,
        calc_path=calc_path,
        out_path=out_path,
    )
    for model_name in MODELS:
        results[model_name] = mae(
            relative_energies["ref"], relative_energies[model_name]
        )
    return results


def get_gscdb138_metrics(
    datasets: list[str],
    calc_path: Path,
    out_path: Path,
    metric_tooltips: dict[str, str],
    thresholds: Thresholds,
    weights: dict[str, float],
) -> None:
    """
    Get metrics.

    Parameters
    ----------
    datasets
        List of dataset name to filter by.
    calc_path
        Path to calculation outputs.
    out_path
        Path to write outputs to.
    metric_tooltips
        Tooltips for table metric headers.
    thresholds
        Mapping of metric names to dicts containing "good", "bad", and a "unit" entry.
    weights
        Default weights for metrics.
    """
    info = get_struct_info(
        calc_path=calc_path,
        glob_pattern="*.xyz",
        include_filenames=True,
        per_file_info={
            "ref_rel_energy": lambda structs: structs[0].info["ref_rel_energy"],
        },
        write_info=True,
        write_structs=True,
        out_path=out_path,
    )

    system_names = {
        dataset: [
            name[len(dataset) + 1 :]
            for name in info["filenames"]
            if name.startswith(f"{dataset}_")
        ]
        for dataset in datasets
    }

    # Reference values are taken from the mock calculation, which is always complete
    mock_ref_energies = dict(
        zip(info["filenames"], info["ref_rel_energy"], strict=True)
    )
    ref_energies = {
        dataset: [
            mock_ref_energies[f"{dataset}_{name}"] * EV_TO_KCAL
            for name in system_names[dataset]
        ]
        for dataset in datasets
    }

    @build_table(
        calc_path=calc_path,
        filename=out_path / "gscdb138_metrics_table.json",
        metric_tooltips=metric_tooltips,
        thresholds=thresholds,
        weights=weights,
        mlip_name_map=DISPERSION_NAME_MAP,
    )
    def metrics() -> dict[str, dict]:
        """
        Get a metric for each dataset.

        Returns
        -------
        dict[str, dict]
            Metric names and values for all models.
        """
        return {
            f"{dataset} MAE": get_mae(
                dataset,
                system_names[dataset],
                ref_energies[dataset],
                calc_path,
                out_path,
            )
            for dataset in datasets
        }

    metrics()
