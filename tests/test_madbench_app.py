"""Test the MADBench app views on small synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml_peg.app.madbench import tables

REFERENCES = {"mad/r2scan": "MAD-2 r2SCAN", "mp/pbe": "MP PBE"}

MODELS = {
    name: {
        "name": name.title(),
        "identifier": name,
        "checkpoint": "a",
        "training_data": "bulk",
    }
    for name in ("first", "second")
}

DATASETS = {
    "datasets": [
        {"id": "mad2", "label": "MAD-2", "classes": ["bulk", "molecule"]},
        {"id": "spice", "label": "SPICE", "classes": ["molecule"]},
        {"id": "missing", "label": "Missing", "classes": ["bulk"]},
    ]
}


def make_row(model: str, value: float, energy_coverage: str = "4 / 4") -> dict:
    """
    Build one row of the errors table.

    Parameters
    ----------
    model
        Model key.
    value
        Value of every statistic.
    energy_coverage
        Energy coverage, scored over comparable frames.

    Returns
    -------
    dict
        Row of the errors table.
    """
    row = {
        "model": model,
        "comparable": True,
        "energies": "compared on 4 of 5 frames",
        "not_scored": {},
    }

    for prop in tables.PROPERTIES:
        row[f"{prop}_ranked"] = True
        row[f"{prop}_coverage"] = "4 / 4"

        for stat in tables.STATISTICS:
            row[f"{prop}_{stat}"] = value

    row["energy_coverage"] = energy_coverage

    return row


def model_cells(value: float, ranked: bool = True) -> dict:
    """
    Build the comparison cells of one model.

    Parameters
    ----------
    value
        Value of every score.
    ranked
        Whether the model is ranked.

    Returns
    -------
    dict
        Cells of the comparison entry.
    """
    used = {"in_cohort": ranked, "frames": 4}
    scores = {
        "forces_mae_meV_per_A": value,
        "energy_mae_meV_per_atom": value,
        "stress_mae_meV_per_A3": value,
    }
    energy = {"frames": 4, "comparable": 4, "ranked": ranked, "not_compared": {}}

    return {
        "properties": {"forces": used, "stress": used},
        "references": {key: dict(scores) for key in REFERENCES},
        "not_scored": {},
        "energy": {key: dict(energy) for key in REFERENCES},
    }


def write_dataset(root: Path, dataset: str, classes: list[str], scale: float) -> None:
    """
    Write the app data of one synthetic dataset.

    Parameters
    ----------
    root
        Data directory.
    dataset
        Dataset ID.
    classes
        Structure classes of the dataset.
    scale
        Factor on every value, so datasets differ.
    """
    rows = {}
    summaries = {}
    entries = {}
    disagreement = {}
    matrix = {key: dict.fromkeys(REFERENCES, scale) for key in REFERENCES}

    for class_name in ["all", *classes]:
        stress = 4 if class_name in ("all", "bulk") and "bulk" in classes else 0

        for reference in REFERENCES:
            key = f"{reference}|{class_name}|all|all"
            summaries[key] = {
                "labels": 4,
                "benchmark_frames": 5,
                "stress_labels": stress,
                "common": {prop: {"frames": 4} for prop in tables.PROPERTIES},
            }
            found = [make_row("first", 1.0 * scale), make_row("second", 2.0 * scale)]
            rows[f"{key}|common"] = found
            rows[f"{key}|available"] = found

        entries[f"{class_name}|all|full"] = {
            "models": {
                "first": model_cells(1.0 * scale),
                "second": model_cells(2.0 * scale, ranked=False),
            }
        }
        disagreement[class_name] = {
            "forces_mae_meV_per_A": matrix,
            "forces_frames": 4,
            "stress_mae_meV_per_A3": matrix,
            "stress_frames": stress,
            "cell_differs_frames": 0 if class_name == "bulk" else 2,
            "geometry_mismatch": [],
        }

    content = {
        "references": REFERENCES,
        "models": MODELS,
        "errors": {"rows": rows, "summaries": summaries},
        "comparison": {"entries": entries},
        "disagreement": disagreement,
    }
    (root / f"{dataset}.json").write_text(json.dumps(content))


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    """
    Write two synthetic datasets, one listed dataset has no file.

    Parameters
    ----------
    tmp_path
        Temporary directory.

    Returns
    -------
    Path
        Data directory.
    """
    (tmp_path / "datasets.json").write_text(json.dumps(DATASETS))
    write_dataset(tmp_path, "mad2", ["bulk", "molecule"], 1.0)
    write_dataset(tmp_path, "spice", ["molecule"], 10.0)

    return tmp_path


def make_app(app_class: type, name: str, data_root: Path) -> tables.MadbenchApp:
    """
    Get an app on the synthetic data without the shared metrics table.

    Parameters
    ----------
    app_class
        App class.
    name
        App name.
    data_root
        Data directory.

    Returns
    -------
    tables.MadbenchApp
        App with its datasets loaded.
    """
    app = app_class.__new__(app_class)
    app.name = name

    with pytest.warns(UserWarning, match="missing"):
        app.datasets, app.data = tables.load_data(data_root)

    return app


@pytest.fixture
def errors_app(data_root: Path) -> tables.ErrorsApp:
    """
    Get an errors app on the synthetic data.

    Parameters
    ----------
    data_root
        Data directory.

    Returns
    -------
    tables.ErrorsApp
        App with its datasets loaded.
    """
    return make_app(tables.ErrorsApp, "Errors by reference", data_root)


@pytest.fixture
def comparison_app(data_root: Path) -> tables.ComparisonApp:
    """
    Get a comparison app on the synthetic data.

    Parameters
    ----------
    data_root
        Data directory.

    Returns
    -------
    tables.ComparisonApp
        App with its datasets loaded.
    """
    return make_app(tables.ComparisonApp, "Compare DFT references", data_root)


def test_datasets_from_file(errors_app: tables.ErrorsApp) -> None:
    """Datasets come from datasets.json, a dataset without a file is skipped."""
    assert list(errors_app.datasets) == ["mad2", "spice"]
    assert errors_app.default_dataset() == "mad2"


def test_no_stress_without_bulk() -> None:
    """Stress is offered only for a dataset with bulk, and then only for bulk."""
    options = tables.PROPERTY_OPTIONS

    offered, value = tables.property_choices(options, ["molecule"], "stress")
    assert "stress" not in [option["value"] for option in offered]
    assert value == "forces"

    offered, value = tables.property_choices(options, ["bulk", "molecule"], "stress")
    assert value == "stress"

    classes, class_name = tables.class_choices(["bulk", "molecule"], "stress", "all")
    assert [option["value"] for option in classes] == ["bulk"]
    assert class_name == "bulk"

    classes, class_name = tables.class_choices(["molecule"], "stress", "bulk")
    assert classes == []
    assert class_name is None


def test_class_reset_on_dataset_switch() -> None:
    """A class missing from the new dataset falls back to one it has."""
    classes, class_name = tables.class_choices(["molecule"], "forces", "bulk")
    assert [option["value"] for option in classes] == ["molecule"]
    assert class_name == "molecule"

    classes, class_name = tables.class_choices(
        ["bulk", "molecule"], "forces", "molecule"
    )
    assert [option["value"] for option in classes] == ["all", "bulk", "molecule"]
    assert class_name == "molecule"


def test_errors_follow_dataset(errors_app: tables.ErrorsApp) -> None:
    """The table follows the dataset and the global model filter."""
    mad2, *_, summary = errors_app.errors_view(
        "mad2", "mad/r2scan", "forces", "molecule", "common", None
    )
    spice, *_ = errors_app.errors_view(
        "spice", "mad/r2scan", "forces", "molecule", "common", None
    )

    assert {row["mae"] for row in mad2} == {1.0, 2.0}
    assert {row["mae"] for row in spice} == {10.0, 20.0}
    assert "4 of 5 benchmark frames" in summary

    filtered, *_ = errors_app.errors_view(
        "mad2", "mad/r2scan", "forces", "bulk", "common", []
    )
    assert filtered == []


def test_errors_no_stress_for_molecules(errors_app: tables.ErrorsApp) -> None:
    """Stress on a selection without bulk shows no table."""
    rows, columns, *_, message = errors_app.errors_view(
        "spice", "mad/r2scan", "stress", "molecule", "common", None
    )
    assert rows == []
    assert columns == []
    assert "stress" in message


def test_energy_ranked_only_when_complete(errors_app: tables.ErrorsApp) -> None:
    """An energy on part of the comparable frames is shown but not ranked."""
    assert tables.complete(make_row("first", 1.0, "4 / 4"), "energy")
    assert not tables.complete(make_row("first", 1.0, "3 / 4"), "energy")

    key = "mad/r2scan|bulk|all|all|common"
    errors_app.data["mad2"]["errors"]["rows"][key] = [make_row("first", 1.0, "3 / 4")]
    rows, _, tooltips, colours, _ = errors_app.errors_view(
        "mad2", "mad/r2scan", "energy", "bulk", "common", None
    )
    assert rows[0]["frames"] == 3
    assert rows[0]["status"] == "Unranked"
    assert colours == []
    assert "3 of 4" in tooltips[0]["frames"]["value"]


def test_disagreement_follows_dataset(
    comparison_app: tables.ComparisonApp,
) -> None:
    """The matrix and its cell note follow the dataset and the property."""
    mad2 = comparison_app.disagreement_table("mad2", "forces", "molecule")
    spice = comparison_app.disagreement_table("spice", "forces", "molecule")

    assert "another cell or periodicity" in mad2[0].children
    assert mad2[1].data[0]["mp/pbe"] == 1.0
    assert spice[1].data[0]["mp/pbe"] == 10.0

    energy = comparison_app.disagreement_table("mad2", "energy", "molecule")
    assert len(energy) == 1


def test_comparison_ranking(comparison_app: tables.ComparisonApp) -> None:
    """Ranked models come first and only their scores are coloured."""
    rows, columns, _, colours, summary = comparison_app.comparison_view(
        "mad2", "forces", "molecule", None
    )
    assert [row["status"] for row in rows] == ["Ranked", "Unranked"]
    assert {column["id"] for column in columns} >= {"status", "frames", *REFERENCES}
    assert colours
    assert tables.MAD_COLUMN_NOTE in summary

    _, _, _, _, summary = comparison_app.comparison_view("mad2", "forces", "bulk", None)
    assert tables.MAD_COLUMN_NOTE not in summary

    rows, columns, tooltips, _, _ = comparison_app.comparison_view(
        "mad2", "energy", "molecule", None
    )
    assert "status" not in {column["id"] for column in columns}
    assert "not ranked" in tooltips[1]["mp/pbe"]


def test_element_filter_for_selection() -> None:
    """Hide only selections affected by the global element filter."""
    dataset = {"elements": {"all": ["H", "Si"], "bulk": ["Si"], "molecule": ["H"]}}
    assert not tables.filtered_selection(dataset, "bulk", ["H"])
    assert not tables.filtered_selection(dataset, "all", None)
    assert "H" in tables.filtered_selection(dataset, "molecule", ["H"])
    assert "Si" in tables.filtered_selection(dataset, "all", ["Si"])
    assert tables.filtered_selection({}, "all", ["H"])
