"""Analyse MADBench force and stress errors against six DFT references."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

from ase import Atoms
from ase.geometry import find_mic
from ase.io import read
import numpy as np

from ml_peg import analysis
from ml_peg.analysis.utils.decorators import get_preserved_models, load_saved_models
from ml_peg.analysis.utils.run_log import (
    UNUSABLE_STATES,
    completed_models,
    model_run_states,
    reference_path,
)
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.madbench.errors.inputs import ARCHIVE_ROOT, REFERENCES, load_datasets
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)

CALC_PATH = CALCS_ROOT / "madbench" / "errors" / "outputs"
OUT_PATH = APP_ROOT / "data" / "madbench" / "errors"

PROPERTIES = ("forces", "stress")

ALIGNMENT_TOLERANCE = 1e-4

# empty metrics table the app framework expects, the page shows its own tables
PLACEHOLDER_TABLE = {
    "data": [],
    "columns": [{"id": "MLIP", "name": "MLIP"}],
    "thresholds": {
        "none": {"good": 0.0, "bad": 1.0, "unit": "none", "level_of_theory": None}
    },
    "weights": {"none": 0.0},
    "tooltip_header": {},
}


def load_labels(folder: Path) -> dict[str, dict[Any, Atoms]]:
    """
    Read the six label files of one dataset.

    Parameters
    ----------
    folder
        Dataset folder of the extracted archive.

    Returns
    -------
    dict[str, dict[Any, Atoms]]
        Frame of each structure id, by label file.
    """
    return {
        stem: {atoms.info["id"]: atoms for atoms in read(folder / f"{stem}.xyz", ":")}
        for stem in REFERENCES
    }


def same_geometry(atoms: Atoms, other: Atoms) -> bool:
    """
    Check whether two frames hold the same atoms in the same geometry.

    Parameters
    ----------
    atoms
        First frame.
    other
        Second frame.

    Returns
    -------
    bool
        True when the species match atom by atom and the positions agree up to a rigid
        translation and whole vectors of either cell. Cell and periodicity may differ.
    """
    if len(atoms) != len(other) or not np.array_equal(atoms.numbers, other.numbers):
        return False

    if np.array_equal(atoms.positions, other.positions):
        return True

    shifts = atoms.positions - other.positions
    relative = shifts - shifts[0]
    residuals = []

    # shifts by lattice vectors along periodic directions, in either order
    for frames in ((other, atoms), (atoms, other)):
        reduced = relative

        for frame in frames:
            if any(frame.pbc):
                reduced, _ = find_mic(reduced, frame.cell, frame.pbc)

        residuals.append(np.abs(reduced).max(axis=1))

    # each atom keeps the order that leaves it the smaller shift
    return bool(np.minimum(*residuals).max() <= ALIGNMENT_TOLERANCE)


def label_values(atoms: Atoms, prop: str) -> np.ndarray | None:
    """
    Get the forces or the bulk stress of one label in meV/Å or meV/Å³.

    Parameters
    ----------
    atoms
        Labelled frame.
    prop
        Property, forces or stress.

    Returns
    -------
    np.ndarray | None
        Flat components, None when the label has no value.
    """
    results = atoms.calc.results if atoms.calc else {}

    if prop not in results or (prop == "stress" and atoms.info["class"] != "bulk"):
        return None

    if prop == "forces":
        return 1000 * atoms.get_forces().ravel()

    return 1000 * atoms.get_stress(voigt=True)


def statistics(errors: list[np.ndarray]) -> dict[str, float]:
    """
    Pool absolute errors over all components of a group of structures.

    Parameters
    ----------
    errors
        Absolute errors of each structure.

    Returns
    -------
    dict[str, float]
        MAE, RMSE, 95th percentile, maximum and number of structures.
    """
    values = np.concatenate(errors)

    return {
        "mae": float(values.mean()),
        "rmse": float(np.sqrt(np.mean(values**2))),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
        "count": len(errors),
    }


def load_predictions(path: Path) -> dict:
    """
    Read the predictions of one model for one dataset.

    Parameters
    ----------
    path
        Predictions file of the model and dataset.

    Returns
    -------
    dict
        Prediction row of each (label file, structure id) pair.
    """
    found = {}

    for line in path.read_text().splitlines():
        row = json.loads(line)

        for stem, identity in row["frames"]:
            found[stem, identity] = row

    return found


def score_sample(
    labels: dict[str, dict[Any, Atoms]], predictions: dict[str, dict]
) -> dict[str, Any]:
    """
    Compare the references with each other and every model with each reference.

    Parameters
    ----------
    labels
        Labels of the dataset, from `load_labels`.
    predictions
        Predictions of each model, from `load_predictions`.

    Returns
    -------
    dict[str, Any]
        Elements, and per property the structure count, the reference matrix and the
        model table. A model without a prediction on every structure gets only its
        count of predicted structures.
    """
    first, *rest = labels.values()

    # structures with all six labels in the same geometry
    matched = [
        identity
        for identity, atoms in first.items()
        if all(
            identity in frames and same_geometry(frames[identity], atoms)
            for frames in rest
        )
    ]
    sample = {
        "elements": sorted({symbol for i in matched for symbol in first[i].symbols}),
    }

    for prop in PROPERTIES:
        values = {
            stem: {i: label_values(frames[i], prop) for i in matched}
            for stem, frames in labels.items()
        }
        rows = [i for i in matched if all(v[i] is not None for v in values.values())]

        # stress also needs the same cell and periodicity
        if prop == "stress":
            rows = [
                i
                for i in rows
                if all(
                    np.allclose(frames[i].cell, first[i].cell)
                    and np.array_equal(frames[i].pbc, first[i].pbc)
                    for frames in rest
                )
            ]

        if not rows:
            continue

        references = {stem: {} for stem in REFERENCES}

        for a, b in itertools.combinations(REFERENCES, 2):
            gaps = [np.abs(values[a][i] - values[b][i]) for i in rows]
            references[a][b] = references[b][a] = statistics(gaps)

        models = {}

        for model, found in predictions.items():
            models[model] = {}

            for stem in REFERENCES:
                errors = [
                    np.abs(1000 * np.ravel(found[stem, i][prop]) - values[stem][i])
                    for i in rows
                    if prop in found.get((stem, i), {})
                ]
                complete = len(errors) == len(rows)
                models[model][stem] = (
                    statistics(errors) if complete else {"count": len(errors)}
                )

        sample[prop] = {
            "structures": len(rows),
            "references": references,
            "models": models,
        }

    return sample


def fresh_models(calc_path: Path, models: list[str]) -> list[str]:
    """
    Leave out models whose run is stale, failed or incomplete, until they are rerun.

    Parameters
    ----------
    calc_path
        Folder with one output folder per model.
    models
        Models to check.

    Returns
    -------
    list[str]
        Models whose results reflect the current benchmark and model definition.
    """
    states = model_run_states(calc_path, models)
    left_out = (*UNUSABLE_STATES, "stale")
    return [model for model in models if states[model]["state"] not in left_out]


def write_app_data(
    data_path: Path, calc_path: Path, out_path: Path, models: list[str]
) -> None:
    """
    Score every dataset of the archive and write the app data.

    Parameters
    ----------
    data_path
        Extracted archive, holding datasets.json.
    calc_path
        Folder with one output folder per model.
    out_path
        App data folder.
    models
        Models to include, those without predictions are skipped.
    """
    models = fresh_models(calc_path, models)
    samples = {}
    included = set()

    # with --update, models outside this run keep their saved results
    saved = {}
    preserved = []

    if analysis.update_results:
        saved = load_saved_models(out_path / "madbench.json", key="samples")
        preserved = fresh_models(calc_path, sorted(get_preserved_models()))

    for dataset in load_datasets(data_path):
        slug = dataset["id"]
        labels = load_labels(data_path / slug)
        predictions = {
            model: load_predictions(path)
            for model in models
            if (path := calc_path / model / slug / "predictions.jsonl").exists()
        }
        included.update(predictions)
        samples[slug] = {"label": dataset["label"], **score_sample(labels, predictions)}

        for prop in PROPERTIES:
            old = saved.get(slug, {}).get(prop)
            new = samples[slug].get(prop)

            # saved results on another set of structures cannot be mixed in
            if not old or not new or old["structures"] != new["structures"]:
                continue

            for model in preserved:
                if model in old["models"] and model not in new["models"]:
                    new["models"][model] = old["models"][model]
                    included.add(model)

    elements = sorted({e for sample in samples.values() for e in sample["elements"]})
    content = {
        "references": REFERENCES,
        "models": sorted(included),
        "samples": samples,
    }

    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "madbench.json").write_text(json.dumps(content))
    (out_path / "errors_metrics_table.json").write_text(json.dumps(PLACEHOLDER_TABLE))
    (out_path / "info.json").write_text(json.dumps({"elements": elements}))


def test_madbench_errors() -> None:
    """Write the app data of the MADBench page."""
    data_path = reference_path(CALC_PATH) / ARCHIVE_ROOT
    write_app_data(data_path, CALC_PATH, OUT_PATH, completed_models(CALC_PATH, MODELS))
