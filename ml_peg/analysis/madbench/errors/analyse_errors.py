"""Analyse MADBench predictions against the six DFT references."""

from __future__ import annotations

import collections
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any
from warnings import warn

from ase import Atoms
from ase.geometry import find_mic
from ase.io import read
import numpy as np
import yaml

from ml_peg.analysis.utils.run_log import completed_models
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.madbench.errors.inputs import (
    ARCHIVE_ROOT,
    S3_FILENAME,
    S3_KEY,
    load_datasets,
    prediction_rows,
    structure_key,
)
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)

CALC_PATH = CALCS_ROOT / "madbench" / "errors" / "outputs"
OUT_PATH = APP_ROOT / "data" / "madbench"
METADATA_PATH = Path(__file__).with_name("model_metadata.yml")

REFERENCES = {
    "mad/r2scan": {"name": "MAD-2 r2SCAN, FHI-aims", "file": "mad2_r2scan"},
    "matpes/r2scan": {"name": "MatPES r2SCAN, VASP", "file": "matpes_r2scan"},
    "matpes/pbe": {"name": "MatPES PBE, VASP", "file": "matpes_pbe"},
    "omat24/static": {"name": "OMat24 PBE(+U), VASP", "file": "omat24"},
    "alexandria/static": {"name": "sAlex PBE(+U), VASP", "file": "alexandria"},
    "mptrj/static": {
        "name": "MPtrj (recipe) PBE(+U), VASP",
        "file": "mptrj",
    },
}

MAD = "mad/r2scan"

COMPARISON_CLASSES = (
    "all",
    "bulk",
    "surface",
    "2D",
    "molecule",
    "cluster",
)

COMPARISON_PROPERTIES = ("forces", "stress")

COMPARABLE = {"same-family", "u-differs"}

UNSUPPORTED_MARKERS = (
    "is not in list",
    "configured to process the following elements",
    "do not know atomic number",
    "does not support the atomic type",
    "covers atomic numbers up to",
    "KeyError",
)

UNITS = {"energy": "meV_per_atom", "forces": "meV_per_A", "stress": "meV_per_A3"}
STATISTICS = ("mae", "rmse", "p95", "max")

EXCLUSION_LABELS = {
    "potcar-differs": "POTCAR differs",
    "u-differs": "Hubbard U differs",
    "definition-differs": "energy definition differs (TOTEN against sigma->0)",
    "unverified-potcar": "POTCAR of the training protocol unverified",
    "unverified-u": "Hubbard U of the training protocol unverified",
    "unverified-definition": "energy definition of the training protocol unverified",
    "unverified-source": "training energy source unverified",
    "unverified-corrections": (
        "MP2020 corrections of the training energies not documented"
    ),
    "functional-differs": "other functional",
    "incompatible": "other code or energy scale",
    "unresolved": "energy convention not verified yet",
}

ALIGNMENT_TOLERANCE = 1e-4

# reasons a frame has no score
NO_PREDICTION = "no saved prediction"
NOT_COVERED = "element not covered by the model"
FAILED = "prediction failed"

# keys only a charge and spin run writes
STATE_KEYS = {"charge", "multiplicity", "skipped"}


def load_labels(data_path: Path) -> list[dict[str, Any]]:
    """
    Read the labels of the six references.

    Parameters
    ----------
    data_path
        Extracted inputs folder.

    Returns
    -------
    list[dict[str, Any]]
        One entry per frame and reference.
    """
    protocols = json.loads((data_path / "protocols.json").read_text())
    labels = []

    for reference, spec in REFERENCES.items():
        path = data_path / f"{spec['file']}.xyz"
        if not path.is_file():
            continue
        for atoms in read(path, ":"):
            info = atoms.info
            symbols = atoms.get_chemical_symbols()
            protocol = protocols.get(reference, {}).get(info["protocol"])
            hubbard_u = {
                element: float(value)
                for element, value in (
                    item.split(":") for item in info.get("hubbard_u", "").split()
                )
            }
            class_name = info["class"]

            labels.append(
                {
                    "reference": reference,
                    "class": class_name,
                    "subset": info["subset"],
                    "identity": info["id"],
                    "frame": (spec["file"], info["id"]),
                    "atoms": atoms,
                    "natoms": len(atoms),
                    "symbols": set(symbols),
                    "energy": atoms.calc.results.get("energy"),
                    "atomization_energy": info.get("atomization_energy"),
                    "forces": atoms.get_forces(),
                    "stress": atoms.get_stress(voigt=True)
                    if class_name == "bulk" and "stress" in atoms.calc.results
                    else None,
                    "potcars": {
                        element: protocol["potcars"][element]
                        for element in dict.fromkeys(symbols)
                    }
                    if protocol
                    else {},
                    "hubbard": {
                        element: hubbard_u.get(element, 0.0)
                        for element in dict.fromkeys(symbols)
                    }
                    if protocol
                    else {},
                    "energy_definition": protocol["energy_definition"]
                    if protocol
                    else None,
                }
            )

    return labels


def load_predictions(
    calc_path: Path, model: str, dataset: str
) -> dict[tuple[str, str], dict]:
    """
    Read the saved predictions of one model.

    Parameters
    ----------
    calc_path
        Folder with one output folder per model.
    model
        Model name.
    dataset
        Dataset identifier.

    Returns
    -------
    dict[tuple[str, str], dict]
        Prediction of each (file, frame id) pair.
    """
    predictions = {}
    for row in prediction_rows(calc_path / model / dataset / "predictions.jsonl"):
        for frame in row["frames"]:
            if tuple(frame) in predictions:
                raise ValueError(f"Duplicate prediction for {dataset}/{model} {frame}")
            predictions[tuple(frame)] = row

    return predictions


def load_metadata() -> dict[str, dict]:
    """
    Read the model metadata.

    Returns
    -------
    dict[str, dict]
        Model metadata by model name.
    """
    return yaml.safe_load(METADATA_PATH.read_text()) or {}


def model_record(metadata: dict[str, dict], model: str) -> dict[str, Any]:
    """
    Get the metadata of a model.

    Parameters
    ----------
    metadata
        Model metadata by model name.
    model
        Model name.

    Returns
    -------
    dict[str, Any]
        Display text and scoring rules of the model.
    """
    if model in metadata:
        return metadata[model]

    return {
        "name": model,
        "checkpoint": "not documented",
        "training_data": "not documented",
        "energy_scale_sources": None,
        "energy_corrections": "unknown",
        "mad_energy_target": None,
        "energy_relation": None,
    }


def energy_relation(record: dict[str, Any], reference: str) -> str:
    """
    Get how the energies of a model relate to a reference.

    Parameters
    ----------
    record
        Model metadata.
    reference
        Reference key.

    Returns
    -------
    str
        Relation from the metadata, or "unknown".
    """
    if record["energy_relation"] is None:
        return "unknown"

    return record["energy_relation"][reference]


def protocol_tables(labels: list[dict[str, Any]]) -> tuple:
    """
    Collect the POTCAR, Hubbard U and energy definition facts.

    Parameters
    ----------
    labels
        All labels.

    Returns
    -------
    tuple
        Labels by frame, and POTCARs, elements with U and energy definitions by
        reference.
    """
    by_frame = {}
    potcars = collections.defaultdict(lambda: collections.defaultdict(set))
    with_u = collections.defaultdict(set)
    definitions = collections.defaultdict(set)

    for label in labels:
        if not label["potcars"]:
            continue

        reference = label["reference"]
        by_frame[(reference, label["identity"])] = label
        definitions[reference].add(label["energy_definition"])

        for element, identity in label["potcars"].items():
            potcars[reference][element].add(identity)

        for element, value in label["hubbard"].items():
            if value:
                with_u[reference].add(element)

    return by_frame, potcars, with_u, definitions


def source_status(source: str, label: dict[str, Any], tables: tuple) -> str:
    """
    Check whether a training protocol gives the same energy as a label.

    Parameters
    ----------
    source
        Reference whose protocol the training energies follow.
    label
        Label to compare with.
    tables
        Facts from `protocol_tables`.

    Returns
    -------
    str
        "compatible" or the first reason the energies differ.
    """
    if not label["potcars"] or not label["energy_definition"]:
        return "unverified-source"
    if source == label["reference"]:
        if any(name.startswith("unverified") for name in label["potcars"].values()):
            return "unverified-potcar"
        return "compatible"

    by_frame, potcars, with_u, definitions = tables
    twin = by_frame.get((source, label["identity"]))

    if any(name.startswith("unverified") for name in label["potcars"].values()):
        return "unverified-potcar"

    if twin is not None:
        if any(name.startswith("unverified") for name in twin["potcars"].values()):
            return "unverified-potcar"
        if twin["potcars"] != label["potcars"]:
            return "potcar-differs"
        if twin["hubbard"] != label["hubbard"]:
            return "u-differs"

    else:
        for element, identity in label["potcars"].items():
            known = potcars[source].get(element, set())
            if len(known) != 1 or any(name.startswith("unverified") for name in known):
                return "unverified-potcar"
            if identity not in known:
                return "potcar-differs"

        for element, value in label["hubbard"].items():
            if value or element in with_u[source]:
                return "unverified-u"

    if len(definitions[source]) != 1:
        return "unverified-definition"

    if definitions[source] != {label["energy_definition"]}:
        return "definition-differs"

    return "compatible"


def energy_status(
    record: dict[str, Any], label: dict[str, Any], tables: tuple, cache: dict
) -> str:
    """
    Check whether the energy of a model can be compared with a label.

    Parameters
    ----------
    record
        Model metadata.
    label
        Label to compare with.
    tables
        Facts from `protocol_tables`.
    cache
        Source checks already done.

    Returns
    -------
    str
        "compatible" or the reason the energy is not compared.
    """
    if record["energy_relation"] is None:
        return "unverified-source"

    reference = label["reference"]
    relation = energy_relation(record, reference)

    if relation not in COMPARABLE:
        return relation

    if record.get("energy_reference_verified") is False:
        return "unresolved"

    if reference == MAD:
        target = record.get("mad_energy_target")
        if target not in ("energy", "atomization_energy"):
            return "unverified-source"
        value = label.get(target)
        return (
            "compatible"
            if value is not None and np.isfinite(value)
            else "unverified-definition"
        )
    if label.get("energy") is None or not np.isfinite(label["energy"]):
        return "unverified-definition"

    if record["energy_scale_sources"] is None:
        return "unverified-source"

    if record["energy_corrections"].startswith("unknown"):
        return "unverified-corrections"

    for source in record["energy_scale_sources"]:
        key = (source, id(label))
        if key not in cache:
            cache[key] = source_status(source, label, tables)
        if cache[key] != "compatible":
            return cache[key]

    return "compatible"


def evaluate(
    label: dict[str, Any], prediction: dict | None, record: dict[str, Any], status: str
) -> dict[str, Any]:
    """
    Get the absolute errors of one model on one label.

    Parameters
    ----------
    label
        Label to compare with.
    prediction
        Saved prediction, or None.
    record
        Model metadata.
    status
        Energy comparability of the label.

    Returns
    -------
    dict[str, Any]
        Status and absolute errors in eV units.
    """
    frame = {
        "key": label["frame"],
        "identity": label["identity"],
        "energy_status": status,
        "status": "missing",
        "reason": NO_PREDICTION,
        "energy": None,
        "forces": None,
        "stress": None,
    }

    if prediction is None:
        return frame

    if prediction.get("natoms") != label["natoms"]:
        raise ValueError(f"Wrong atom count for {label['frame']}")

    def valid(name: str, shape: tuple[int, ...]) -> bool:
        """
        Check whether a predicted property has the expected shape and values.

        Parameters
        ----------
        name
            Property name.
        shape
            Expected shape.

        Returns
        -------
        bool
            True for a finite property of that shape.
        """
        value = prediction.get(name)
        return (
            value is not None and np.shape(value) == shape and np.isfinite(value).all()
        )

    if status == "compatible" and valid("energy", ()):
        field = record["mad_energy_target"] if label["reference"] == MAD else "energy"
        frame["energy"] = abs(prediction["energy"] - label[field]) / label["natoms"]

    if valid("forces", (label["natoms"], 3)) and np.isfinite(label["forces"]).all():
        frame["status"] = "predicted"
        frame["reason"] = None
        forces = np.abs(np.asarray(prediction["forces"]) - label["forces"])
        frame["forces"] = forces.ravel().astype(np.float32)
    else:
        unsupported = any(
            marker in prediction.get("error", "") for marker in UNSUPPORTED_MARKERS
        )
        frame["status"] = "unsupported" if unsupported else "failed"
        frame["reason"] = NOT_COVERED if unsupported else FAILED

    if (
        label["stress"] is not None
        and valid("stress", (6,))
        and np.isfinite(label["stress"]).all()
    ):
        stress = np.abs(np.asarray(prediction["stress"]) - label["stress"])
        frame["stress"] = stress.astype(np.float32)

    return frame


def statistics(prop: str, values: np.ndarray) -> dict[str, float | None]:
    """
    Get the mean, root mean square, 95th percentile and maximum.

    Parameters
    ----------
    prop
        Property name.
    values
        Absolute errors in meV units.

    Returns
    -------
    dict[str, float | None]
        Statistics named by property, statistic and unit.
    """
    names = [f"{prop}_{stat}_{UNITS[prop]}" for stat in STATISTICS]

    if not values.size:
        return dict.fromkeys(names)

    values = values.astype(np.float64)

    return dict(
        zip(
            names,
            [
                float(values.mean()),
                float(np.sqrt(np.mean(values**2))),
                float(np.percentile(values, 95)),
                float(values.max()),
            ],
            strict=True,
        )
    )


def property_statistics(
    frames: list[dict[str, Any]], prop: str
) -> dict[str, float | int | None]:
    """
    Get the statistics of one property on chosen frames.

    Parameters
    ----------
    frames
        Errors of one model.
    prop
        Property name.

    Returns
    -------
    dict[str, float | int | None]
        Statistics in meV units and the number of frames used.
    """
    kept = [frame for frame in frames if frame[prop] is not None]

    if prop == "energy":
        values = np.array([frame["energy"] for frame in kept])
    else:
        values = np.concatenate([frame[prop] for frame in kept]) if kept else []

    result = statistics(prop, np.asarray(values) * 1000)
    result[f"{prop}_frames"] = len(kept)

    return result


def cohort(
    eligible: int | dict[str, int], predicted_keys: dict[str, set]
) -> tuple[list[str], set]:
    """
    Get the models compared on common frames and the frames they share.

    Parameters
    ----------
    eligible
        Number of eligible labels, per model for protocol-dependent energies.
    predicted_keys
        Frames each model predicted.

    Returns
    -------
    tuple[list[str], set]
        Models with a prediction on every eligible label and their shared frames.
    """
    members = []
    for model, keys in predicted_keys.items():
        count = eligible[model] if isinstance(eligible, dict) else eligible
        if count and len(keys) >= count:
            members.append(model)

    if not members:
        return [], set()

    shared = set.intersection(*(predicted_keys[m] for m in members))
    return (sorted(members), shared) if shared else ([], set())


def excluded_counts(statuses: collections.Counter) -> dict[str, int]:
    """
    Count the frames whose energy is not compared, by reason.

    Parameters
    ----------
    statuses
        Energy status of every frame.

    Returns
    -------
    dict[str, int]
        Frames by reason, sorted by reason.
    """
    return {
        status: count
        for status, count in sorted(statuses.items())
        if status != "compatible"
    }


def energy_text(statuses: collections.Counter, eligible: int) -> str:
    """
    Describe which frames an energy is compared on.

    Parameters
    ----------
    statuses
        Energy status of every frame.
    eligible
        Number of labels in the selection.

    Returns
    -------
    str
        Text for the table tooltip.
    """
    excluded = ", ".join(
        f"{EXCLUSION_LABELS[status]} {count}"
        for status, count in sorted(
            excluded_counts(statuses).items(), key=lambda item: -item[1]
        )
    )
    compared = f"compared on {statuses['compatible']} of {eligible} frames"

    return f"{compared}, excluded: {excluded}" if excluded else compared


def energy_not_compared(frames: list[dict[str, Any]]) -> dict[str, int]:
    """
    Count the frames without a scored energy, by reason.

    Parameters
    ----------
    frames
        Errors of one model.

    Returns
    -------
    dict[str, int]
        Frames by reason, the energy status where it is not comparable, else why
        the frame has no prediction.
    """
    return dict(
        collections.Counter(
            EXCLUSION_LABELS[frame["energy_status"]]
            if frame["energy_status"] != "compatible"
            else (frame["reason"] or FAILED)
            for frame in frames
            if frame["energy"] is None
        )
    )


def errors_tables(
    labels: list[dict[str, Any]],
    frames: dict[tuple[int, str], dict],
    records: dict[str, dict],
) -> dict[str, dict]:
    """
    Build the errors table rows of every reference and class.

    Parameters
    ----------
    labels
        All labels.
    frames
        Errors by label index and model.
    records
        Model metadata of the models shown.

    Returns
    -------
    dict[str, dict]
        Rows by selection and frame mode, and selection summaries.
    """
    groups = collections.defaultdict(list)

    for index, label in enumerate(labels):
        for class_name in (label["class"], "all"):
            groups[(label["reference"], class_name)].append(index)

    # frames per class, from the MAD-2 labels
    release = {name: len(found) for (ref, name), found in groups.items() if ref == MAD}
    rows = {}
    summaries = {}

    for (reference, class_name), members in sorted(groups.items()):
        key = f"{reference}|{class_name}|all|all"
        per_model = {model: [frames[(i, model)] for i in members] for model in records}
        eligible = {
            "energy": {
                model: sum(f["energy_status"] == "compatible" for f in model_frames)
                for model, model_frames in per_model.items()
            },
            "forces": len(members),
            "stress": sum(1 for i in members if labels[i]["stress"] is not None),
        }
        predicted_keys = {
            "energy": {
                model: {f["key"] for f in model_frames if f["energy"] is not None}
                for model, model_frames in per_model.items()
                if any(f["energy_status"] == "compatible" for f in model_frames)
            },
            "forces": {
                model: {f["key"] for f in model_frames if f["forces"] is not None}
                for model, model_frames in per_model.items()
            },
            "stress": {
                model: {f["key"] for f in model_frames if f["stress"] is not None}
                for model, model_frames in per_model.items()
            },
        }
        cohorts = {prop: cohort(eligible[prop], predicted_keys[prop]) for prop in UNITS}
        same_population = {
            prop: all(predicted_keys[prop][m] == keys for m in models)
            for prop, (models, keys) in cohorts.items()
        }
        summaries[key] = {
            "labels": len(members),
            "benchmark_frames": release.get(class_name, 0),
            "stress_labels": eligible["stress"],
            "common": {
                prop: {"models": len(models), "frames": len(keys)}
                for prop, (models, keys) in cohorts.items()
            },
        }

        for model, model_frames in per_model.items():
            statuses = collections.Counter(f["energy_status"] for f in model_frames)
            base = {
                "model": model,
                "energies": energy_text(statuses, len(members)),
                "comparable": statuses["compatible"] > 0,
                "not_scored": dict(
                    collections.Counter(
                        f["reason"] for f in model_frames if f["forces"] is None
                    )
                ),
            }
            available = dict(base)
            common = dict(base)

            for prop in UNITS:
                stats = property_statistics(model_frames, prop)
                denominator = (
                    statuses["compatible"] if prop == "energy" else eligible[prop]
                )
                coverage = f"{stats[f'{prop}_frames']} / {denominator}"
                cohort_models, keys = cohorts[prop]
                ranked = model in cohort_models
                # unranked models keep the score on their own frames
                shared = (
                    property_statistics(
                        [f for f in model_frames if f["key"] in keys], prop
                    )
                    if ranked
                    else stats
                )
                # different frame sets cannot share a colour scale
                available[f"{prop}_ranked"] = ranked and same_population[prop]
                common[f"{prop}_ranked"] = ranked

                for row, values in ((available, stats), (common, shared)):
                    row[f"{prop}_coverage"] = coverage
                    for stat in STATISTICS:
                        row[f"{prop}_{stat}"] = values.get(
                            f"{prop}_{stat}_{UNITS[prop]}"
                        )

            rows.setdefault(f"{key}|available", []).append(available)
            rows.setdefault(f"{key}|common", []).append(common)

    return {"rows": rows, "summaries": summaries}


def comparison_entries(
    labels: list[dict[str, Any]],
    frames: dict[tuple[int, str], dict],
    records: dict[str, dict],
) -> dict[str, Any]:
    """
    Compare every model with the six references on shared frames.

    Parameters
    ----------
    labels
        All labels.
    frames
        Errors by label index and model.
    records
        Model metadata of the models shown.

    Returns
    -------
    dict[str, Any]
        One entry per structure class.
    """
    by_reference = collections.defaultdict(dict)

    for index, label in enumerate(labels):
        if label["identity"] in by_reference[label["reference"]]:
            raise ValueError(f"two labels for {label['identity']} in a reference")
        by_reference[label["reference"]][label["identity"]] = index

    entries = {}

    for class_name in COMPARISON_CLASSES:
        matched = None

        for reference in REFERENCES:
            keys = {
                identity
                for identity, index in by_reference[reference].items()
                if class_name == "all" or labels[index]["class"] == class_name
            }
            matched = keys if matched is None else matched & keys

        matched = sorted(matched)

        if not matched:
            continue

        stress_matched = [
            key
            for key in matched
            if all(
                labels[by_reference[reference][key]]["stress"] is not None
                for reference in REFERENCES
            )
        ]
        eligible = {"forces": matched, "stress": stress_matched}
        success = {prop: {} for prop in COMPARISON_PROPERTIES}
        reasons = {}

        for model in records:
            cells = {
                key: [frames[(by_reference[ref][key], model)] for ref in REFERENCES]
                for key in matched
            }
            # each label uses the prediction for its own input
            success["forces"][model] = {
                key
                for key in matched
                if all(f["status"] == "predicted" for f in cells[key])
            }
            # first missing reference and its reason
            reasons[model] = dict(
                collections.Counter(
                    next(
                        f"{f['reason']}, {REFERENCES[ref]['name']}"
                        for ref, f in zip(REFERENCES, cells[key], strict=True)
                        if f["reason"]
                    )
                    for key in matched
                    if key not in success["forces"][model]
                )
            )
            success["stress"][model] = {
                key
                for key in stress_matched
                if all(f["stress"] is not None for f in cells[key])
            }

        cohorts = {
            prop: cohort(len(eligible[prop]), success[prop])
            for prop in COMPARISON_PROPERTIES
        }
        models = {}

        for model in records:
            cells = {
                "properties": {},
                "references": {ref: {} for ref in REFERENCES},
                "not_scored": reasons[model],
            }

            for prop in COMPARISON_PROPERTIES:
                members, common_keys = cohorts[prop]
                inside = model in members
                used = common_keys if inside else success[prop][model]
                cells["properties"][prop] = {"in_cohort": inside, "frames": len(used)}

                for reference in REFERENCES:
                    model_frames = [
                        frames[(by_reference[reference][key], model)]
                        for key in sorted(used)
                    ]
                    stats = property_statistics(model_frames, prop)
                    stats.pop(f"{prop}_frames")
                    cells["references"][reference].update(stats)

            # energy is ranked per reference column
            cells["energy"] = {}

            for reference in REFERENCES:
                model_frames = [
                    frames[(by_reference[reference][key], model)] for key in matched
                ]
                stats = property_statistics(model_frames, "energy")
                compared = stats.pop("energy_frames")
                cells["references"][reference].update(stats)
                cells["energy"][reference] = {
                    "frames": compared,
                    "comparable": sum(
                        f["energy_status"] == "compatible" for f in model_frames
                    ),
                    "ranked": compared == len(matched),
                    "not_compared": energy_not_compared(model_frames),
                }

            models[model] = cells

        entries[f"{class_name}|all|full"] = {
            "models": models,
            "frames": {
                "energy": len(matched),
                **{prop: len(keys) for prop, keys in eligible.items()},
            },
        }

    return {"entries": entries}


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

    # shifts by lattice vectors along periodic directions
    for cell, pbc in ((other.cell, other.pbc), (atoms.cell, atoms.pbc)):
        if any(pbc):
            relative, _ = find_mic(relative, cell, pbc)

    return bool(np.abs(relative).max() <= ALIGNMENT_TOLERANCE)


def same_inputs(atoms: Atoms, other: Atoms) -> bool:
    """
    Check whether two frames are the same input of a calculation.

    Parameters
    ----------
    atoms
        First frame.
    other
        Second frame.

    Returns
    -------
    bool
        True when the geometry, the cell and the periodicity match.
    """
    return (
        list(atoms.pbc) == list(other.pbc)
        and np.abs(atoms.cell.array - other.cell.array).max() <= ALIGNMENT_TOLERANCE
        and same_geometry(atoms, other)
    )


def pair_difference(
    by_reference: dict[str, dict], keys: list[str], first: str, second: str, prop: str
) -> float | None:
    """
    Get the mean absolute difference of two references on a list of frames.

    Parameters
    ----------
    by_reference
        Labels by reference and identity.
    keys
        Identities of the frames.
    first
        First reference.
    second
        Second reference.
    prop
        Forces or stress.

    Returns
    -------
    float | None
        Mean absolute difference over all components, in meV/Å or meV/Å³, None without
        frames.
    """
    if not keys:
        return None

    values = {
        reference: np.concatenate(
            [
                by_reference[reference][key]["atoms"].get_forces().ravel()
                if prop == "forces"
                else np.asarray(by_reference[reference][key]["stress"])
                for key in keys
            ]
        )
        for reference in (first, second)
    }

    return float(np.abs(values[first] - values[second]).mean() * 1000)


def reference_disagreement(labels: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compare the force and stress labels of the six references with each other.

    Parameters
    ----------
    labels
        All labels.

    Returns
    -------
    dict[str, Any]
        For every class of the comparison and for all classes together, the mean
        absolute difference of every pair of references on one common set of
        frames, in meV/Å for forces and meV/Å³ for stress, with the frame counts.
        Forces need valid labels in all six references and the same atoms in the
        same geometry, the cell and periodicity of MAD-2 may differ from the VASP
        cells. Stress needs valid bulk labels in all six and the same cell and
        periodicity as well.
    """
    by_reference = {reference: {} for reference in REFERENCES}

    for label in labels:
        by_reference[label["reference"]][label["identity"]] = label

    labelled = sorted(
        set.intersection(*[set(found) for found in by_reference.values()])
    )

    def atoms_of(reference: str, key: str) -> Atoms:
        """
        Get the frame of one structure in one reference.

        Parameters
        ----------
        reference
            Reference key.
        key
            Structure identity.

        Returns
        -------
        Atoms
            Labelled frame.
        """
        return by_reference[reference][key]["atoms"]

    def valid_forces(key: str) -> bool:
        """
        Check whether all six references give finite forces for a structure.

        Parameters
        ----------
        key
            Structure identity.

        Returns
        -------
        bool
            True when every force label is finite.
        """
        return all(
            np.isfinite(atoms_of(reference, key).get_forces()).all()
            for reference in REFERENCES
        )

    def valid_stress(key: str) -> bool:
        """
        Check whether all six references give a finite bulk stress for a structure.

        Parameters
        ----------
        key
            Structure identity.

        Returns
        -------
        bool
            True when every stress label exists and is finite.
        """
        return all(
            by_reference[reference][key]["stress"] is not None
            and np.isfinite(by_reference[reference][key]["stress"]).all()
            for reference in REFERENCES
        )

    # same atoms and geometry in all six, any cell
    geometry_mismatch = sorted(
        key
        for key in labelled
        if not all(
            same_geometry(atoms_of(reference, key), atoms_of(MAD, key))
            for reference in REFERENCES
        )
    )
    force_frames = [
        key for key in labelled if key not in geometry_mismatch and valid_forces(key)
    ]
    stress_frames = [
        key
        for key in force_frames
        if by_reference[MAD][key]["class"] == "bulk"
        and all(
            same_inputs(atoms_of(reference, key), atoms_of(MAD, key))
            for reference in REFERENCES
        )
        and valid_stress(key)
    ]

    result = {}

    for class_name in COMPARISON_CLASSES:

        def in_class(keys: list[str], name: str = class_name) -> list[str]:
            return [
                key
                for key in keys
                if name == "all" or by_reference[MAD][key]["class"] == name
            ]

        frames = {"forces": in_class(force_frames), "stress": in_class(stress_frames)}
        entry = {
            "forces_frames": len(frames["forces"]),
            "stress_frames": len(frames["stress"]),
            "cell_differs_frames": sum(
                1
                for key in frames["forces"]
                if not all(
                    same_inputs(atoms_of(reference, key), atoms_of(MAD, key))
                    for reference in REFERENCES
                )
            ),
            "geometry_mismatch": in_class(geometry_mismatch),
        }

        for prop in COMPARISON_PROPERTIES:
            matrix = {first: {} for first in REFERENCES}

            for first, second in itertools.combinations(REFERENCES, 2):
                value = pair_difference(by_reference, frames[prop], first, second, prop)

                if value is not None:
                    matrix[first][second] = value
                    matrix[second][first] = value

            entry[f"{prop}_mae_{UNITS[prop]}"] = matrix

        result[class_name] = entry

    return result


def placeholder_table(name: str) -> dict[str, Any]:
    """
    Get the empty metrics table the app expects.

    Parameters
    ----------
    name
        Benchmark name.

    Returns
    -------
    dict[str, Any]
        Table without rows, since nothing is scored.
    """
    return {
        "data": [],
        "columns": [{"id": "MLIP", "name": "MLIP"}],
        "thresholds": {
            "none": {"good": 0.0, "bad": 1.0, "unit": "none", "level_of_theory": name}
        },
        "weights": {"none": 0.0},
        "tooltip_header": {},
    }


def write_app_data(
    data_path: Path, calc_path: Path, out_path: Path, models: list[str]
) -> list[str]:
    """
    Score the saved predictions and write the data of both pages.

    Parameters
    ----------
    data_path
        Extracted inputs folder.
    calc_path
        Folder with one output folder per model.
    out_path
        App data folder.
    models
        Models to include, those without predictions are skipped.

    Returns
    -------
    list[str]
        Models included.
    """
    manifest = {"datasets": load_datasets(data_path)}
    fingerprints = {}
    included = set()
    all_elements = set()
    for dataset in manifest["datasets"]:
        slug = dataset["id"]
        source = data_path / slug
        saved = {
            model: load_predictions(calc_path, model, slug)
            for model in models
            if (calc_path / model / slug / "predictions.jsonl").exists()
        }
        labels = load_labels(source)
        atoms = {label["frame"]: label["atoms"] for label in labels}
        counts = collections.Counter(name for name, _ in atoms)
        expected = dataset.get("counts", counts)
        missing = {name for name in expected if not (source / f"{name}.xyz").is_file()}
        if missing:
            dataset["missing_references"] = sorted(missing)
            warn(f"Missing label files in {slug}: {sorted(missing)}", stacklevel=2)
        # a damaged file must not shrink the counts
        if len(atoms) != len(labels) or counts != collections.Counter(
            {name: count for name, count in expected.items() if name not in missing}
        ):
            raise ValueError(f"Missing or duplicate labels in {slug}")
        dataset["counts"] = dict(counts)
        dataset["elements"] = elements_by_class(labels)
        all_elements.update(dataset["elements"]["all"])
        for model, predictions in saved.items():
            for key, row in predictions.items():
                if key[0] in missing:
                    continue
                if STATE_KEYS & row.keys():
                    raise ValueError(
                        f"{model} was run with charge or spin inputs, which are not "
                        "supported yet, remove its outputs"
                    )
                digest = row.get("model_sha256")
                if not digest or fingerprints.setdefault(model, digest) != digest:
                    raise ValueError(f"Inconsistent model fingerprint for {model}")
                if key not in atoms:
                    raise ValueError(f"Unknown input for {slug}/{model} {key}")
                raw = structure_key(atoms[key])
                if hashlib.sha256(raw).hexdigest() != row.get("input_sha256"):
                    raise ValueError(f"Stale prediction for {slug}/{model} {key}")
        included.update(score_dataset(labels, saved, out_path / f"{slug}.json"))

    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "datasets.json").write_text(json.dumps(manifest))
    for name in ("errors", "comparison"):
        path = out_path / name / f"{name}_metrics_table.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(placeholder_table(name)))
        path.with_name("info.json").write_text(
            json.dumps({"elements": sorted(all_elements)})
        )
    return sorted(included)


def elements_by_class(labels: list[dict[str, Any]]) -> dict[str, list[str]]:
    """
    List the elements of each structure class, for the element filter.

    Parameters
    ----------
    labels
        All labels of one dataset.

    Returns
    -------
    dict[str, list[str]]
        Sorted elements of every class and of all classes together.
    """
    symbols = collections.defaultdict(set)
    symbols["all"] = set()
    for label in labels:
        symbols["all"].update(label["symbols"])
        symbols[label["class"]].update(label["symbols"])
    return {key: sorted(values) for key, values in symbols.items()}


def score_dataset(
    labels: list[dict[str, Any]], saved: dict[str, dict], out_file: Path
) -> list[str]:
    """
    Score every model on one dataset and write the app data, ranking complete models.

    Parameters
    ----------
    labels
        All labels of the dataset.
    saved
        Predictions of each model, from `load_predictions`.
    out_file
        App data file of the dataset.

    Returns
    -------
    list[str]
        Models with at least one scored property.
    """
    metadata = load_metadata()
    records = {model: model_record(metadata, model) for model in sorted(saved)}
    tables = protocol_tables(labels)
    cache = {}
    frames = {}

    for model, record in records.items():
        predictions = saved[model]
        for index, label in enumerate(labels):
            status = energy_status(record, label, tables, cache)
            frames[(index, model)] = evaluate(
                label, predictions.get(label["frame"]), record, status
            )

    # a model with no scored frame is not shown
    shown = {
        model
        for (_, model), frame in frames.items()
        if any(frame[prop] is not None for prop in ("energy", "forces", "stress"))
    }
    records = {model: record for model, record in records.items() if model in shown}

    present = {label["reference"] for label in labels}
    references = {
        key: spec["name"] for key, spec in REFERENCES.items() if key in present
    }
    entries = {
        model: {
            "name": record["name"],
            "identifier": model,
            "checkpoint": record["checkpoint"],
            "training_data": record["training_data"],
        }
        for model, record in records.items()
    }

    content = {
        "references": references,
        "models": entries,
        "errors": errors_tables(labels, frames, records),
        "comparison": comparison_entries(labels, frames, records),
        "disagreement": reference_disagreement(labels),
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(content, separators=(",", ":")))

    return list(records)


def test_madbench_errors() -> None:
    """Write the app data of the MADBench errors and comparison pages."""
    data_path = download_s3_data(key=S3_KEY, filename=S3_FILENAME) / ARCHIVE_ROOT
    included = write_app_data(
        data_path, CALC_PATH, OUT_PATH, completed_models(CALC_PATH, MODELS)
    )

    assert included, f"no saved predictions in {CALC_PATH}"
