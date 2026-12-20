"""Test the MADBench app views on small synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml_peg.app.madbench import tables

REFERENCES = {"mad/r2scan": "MAD-2 r2SCAN", "matpes/pbe": "MatPES PBE"}

MODELS = {
    name: {
        "name": name.title(),
        "checkpoint": "a",
        "training_data": "bulk",
    }
    for name in ("first", "second")
}

DATASETS = {
    "datasets": [
        {
            "id": "mad2",
            "label": "MAD-2",
            "classes": ["bulk", "molecule"],
            "elements": {"all": ["H", "Si"], "bulk": ["Si"], "molecule": ["H"]},
        },
        {
            "id": "spice",
            "label": "SPICE",
            "classes": ["molecule"],
            "elements": {"all": ["C", "H"], "molecule": ["C", "H"]},
        },
        {"id": "missing", "label": "Missing", "classes": ["bulk"], "elements": {}},
    ]
}


def make_row(model: str, value: float, energy_scored: int = 4) -> dict:
    """
    Build one row of the errors table.

    Parameters
    ----------
    model
        Model key.
    value
        Value of every statistic.
    energy_scored
        Frames with a scored energy, of 4 comparable ones.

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
        row[f"{prop}_scored"] = 4
        row[f"{prop}_eligible"] = 4

        for stat in tables.STATISTICS:
            row[f"{prop}_{stat}"] = value

    row["energy_scored"] = energy_scored
    row["energy_ranked"] = energy_scored == 4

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
            key = f"{reference}|{class_name}"
            summaries[key] = {
                "labels": 4,
                "benchmark_frames": 5,
                "stress_labels": stress,
                "common_frames": dict.fromkeys(tables.PROPERTIES, 4),
            }
            found = [make_row("first", 1.0 * scale), make_row("second", 2.0 * scale)]
            rows[f"{key}|common"] = found
            rows[f"{key}|available"] = found

        entries[class_name] = {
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
    app.levels = {}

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


def test_errors_all_side_by_side(errors_app: tables.ErrorsApp) -> None:
    """All shows each sample in its own column with its own values, never pooled."""
    rows, columns, tooltips, headers, styles, summary = errors_app.errors_view(
        tables.ALL_DATASETS, "mad/r2scan", "forces", None, None
    )

    assert [column["name"] for column in columns[1:]] == ["MAD-2", "SPICE"]
    assert [row["MLIP"] for row in rows] == ["first", "second"]
    assert (rows[0]["c0"], rows[0]["c1"]) == (1.0, 10.0)
    assert "never pooled" in summary
    assert "4 of 5 benchmark frames" in headers["c0"]
    assert styles

    details = tooltips[0]["c1"]["value"]
    assert "RMSE 10.0" in details
    assert "p95 10.0" in details
    assert "4 frames shared by the ranked models" in details

    _, reference = errors_app.reference_choices(tables.ALL_DATASETS, None)
    assert reference == "mad/r2scan"


def test_errors_one_sample_by_class(errors_app: tables.ErrorsApp) -> None:
    """One sample shows a column per structure class and follows the model filter."""
    rows, columns, *_ = errors_app.errors_view(
        "mad2", "mad/r2scan", "forces", None, None
    )
    assert [column["name"] for column in columns[1:]] == ["All", "Bulk", "Molecules"]
    assert len(rows) == 2

    filtered, *_ = errors_app.errors_view("mad2", "mad/r2scan", "forces", [], None)
    assert filtered == []


def test_errors_stress_on_bulk_only(errors_app: tables.ErrorsApp) -> None:
    """Stress shows only samples with bulk stress labels."""
    counts = errors_app.data["mad2"]["errors"]["summaries"]["mad/r2scan|bulk"]
    counts["stress_labels"] = 3
    counts["common_frames"]["stress"] = 3
    _, columns, _, headers, _, summary = errors_app.errors_view(
        tables.ALL_DATASETS, "mad/r2scan", "stress", None, None
    )
    assert "3 of 5 benchmark frames" in headers["c0"]
    assert [column["name"] for column in columns[1:]] == ["MAD-2"]
    assert "Stress on bulk only." in summary

    rows, columns, *_, summary = errors_app.errors_view(
        "spice", "mad/r2scan", "stress", None, None
    )
    assert rows == []
    assert columns == []
    assert "No labels" in summary


def test_energy_ranked_only_when_complete(errors_app: tables.ErrorsApp) -> None:
    """An energy on part of the comparable frames is shown but not coloured."""
    key = "mad/r2scan|all|common"
    errors_app.data["mad2"]["errors"]["rows"][key] = [make_row("first", 1.0, 3)]
    rows, _, tooltips, _, styles, _ = errors_app.errors_view(
        "mad2", "mad/r2scan", "energy", None, None
    )

    assert rows[0]["c0"] == 1.0
    assert rows[1]["c0"] is None
    assert "3 of 4" in tooltips[0]["c0"]["value"]
    assert "Unranked" in tooltips[0]["c0"]["value"]
    assert "No prediction" in tooltips[1]["c0"]["value"]
    assert not [rule for rule in styles if rule["if"]["column_id"] == "c0"]


def test_extra_energy_frames_in_tooltip(errors_app: tables.ErrorsApp) -> None:
    """Keep the all-frame result separate from the ranked, shared-frame MAE."""
    errors = errors_app.data["spice"]["errors"]
    key = "mad/r2scan|molecule"
    errors["summaries"][key]["common_frames"]["energy"] = 3
    errors["rows"][f"{key}|available"] = [make_row("first", 2.5)]
    rows, _, tips, *_ = errors_app.errors_view(
        "spice", "mad/r2scan", "energy", ["first"], None
    )
    assert rows[0]["c0"] == 10.0
    text = tips[0]["c0"]["value"]
    assert "3 frames shared" in text
    assert "On all its 4 eligible frames, MAE 2.5" in text
    assert "Unranked" not in text


def test_failed_energy_is_shown(
    errors_app: tables.ErrorsApp, comparison_app: tables.ComparisonApp
) -> None:
    """A model with comparable energies but no scored energy is shown, not left out."""
    for found in errors_app.data["spice"]["errors"]["rows"].values():
        for row in found:
            if row["model"] == "first":
                row.update(energy_scored=0, energy_ranked=False, energy_mae=None)

    rows, _, tips, _, _, summary = errors_app.errors_view(
        "spice", "mad/r2scan", "energy", None, None
    )
    assert [row["id"] for row in rows] == ["first", "second"]
    assert rows[0]["c0"] is None
    assert "Scored on 0 of 4" in tips[0]["c0"]["value"]
    assert "omitted" not in summary

    entry = comparison_app.data["mad2"]["comparison"]["entries"]["molecule"]
    first = entry["models"]["first"]
    for key in REFERENCES:
        first["energy"][key]["frames"] = 0
        first["references"][key]["energy_mae_meV_per_atom"] = None

    rows, *_ = comparison_app.comparison_view("mad2", "energy", "molecule", None)
    assert "first" in [row["id"] for row in rows]


def test_colours_only_ranked_cells() -> None:
    """An unranked cell with the value of a ranked one stays uncoloured."""
    rows = [{"id": "first", "x": 1.0}, {"id": "second", "x": 1.0}]
    styles = tables.rank_colours(rows, {("first", "x")}, ["x"])

    assert len(styles) == 1
    assert styles[0]["if"]["filter_query"] == '{id} = "first"'


def test_errors_element_filter(errors_app: tables.ErrorsApp) -> None:
    """Columns with an excluded element are hidden and named."""
    _, columns, *_, summary = errors_app.errors_view(
        "mad2", "mad/r2scan", "forces", None, ["H"]
    )
    assert [column["name"] for column in columns[1:]] == ["Bulk"]
    assert "All, Molecules" in summary

    _, columns, *_, summary = errors_app.errors_view(
        tables.ALL_DATASETS, "mad/r2scan", "forces", None, ["H"]
    )
    assert columns == []
    assert summary == "Hidden, with excluded elements: MAD-2, SPICE."


def test_training_functional() -> None:
    """The registry level gives a functional only when it names one."""
    assert tables.training_functional("PBE+U") == "PBE"
    assert tables.training_functional("r2SCAN") == "r²SCAN"
    assert tables.training_functional("ωB97M-V/def2-TZVPD") == "ωB97M-V"
    assert tables.training_functional("PBE0+MBD and ωB97M-V") is None
    for level in (None, "", "Unspecified", "unknown", "DFT"):
        assert tables.training_functional(level) is None

    assert tables.functional_note("PBE", "omat24/static")[0] is False
    assert tables.functional_note("PBEsol", "matpes/pbe")[0] is True
    assert tables.functional_note("PBE", "unknown/reference")[0] is False


def test_functional_mismatch_outline(
    errors_app: tables.ErrorsApp, comparison_app: tables.ComparisonApp
) -> None:
    """Known mismatches are outlined, unknown levels are not."""
    errors_app.levels = {"first": "r2SCAN", "second": "PBE"}
    _, _, tooltips, _, styles, _ = errors_app.errors_view(
        tables.ALL_DATASETS, "matpes/pbe", "forces", None, None
    )
    outlined = {rule["if"]["filter_query"] for rule in styles if "boxShadow" in rule}
    assert outlined == {'{id} = "first"'}
    assert "mismatch" in tooltips[0]["c0"]["value"]
    assert "Same functional" in tooltips[1]["MLIP"]["value"]

    errors_app.levels = {}
    _, _, _, _, styles, _ = errors_app.errors_view(
        tables.ALL_DATASETS, "matpes/pbe", "forces", None, None
    )
    assert not [rule for rule in styles if "boxShadow" in rule]

    comparison_app.levels = {"first": "r2SCAN"}
    _, _, _, styles, _ = comparison_app.comparison_view(
        "mad2", "forces", "molecule", None
    )
    cells = {rule["if"]["column_id"] for rule in styles if "boxShadow" in rule}
    assert cells == {"matpes/pbe"}


def test_disagreement_follows_dataset(
    comparison_app: tables.ComparisonApp,
) -> None:
    """The matrix and its cell note follow the dataset and the property."""
    mad2 = comparison_app.disagreement_table("mad2", "forces", "molecule")
    spice = comparison_app.disagreement_table("spice", "forces", "molecule")

    assert "another cell or periodicity" in mad2[0].children
    assert mad2[1].data[0]["matpes/pbe"] == 1.0
    assert spice[1].data[0]["matpes/pbe"] == 10.0

    energy = comparison_app.disagreement_table("mad2", "energy", "molecule")
    assert len(energy) == 1


def test_comparison_ranking(comparison_app: tables.ComparisonApp) -> None:
    """Ranked models come first and only their scores are coloured."""
    # the unranked model comes first by name
    entry = comparison_app.data["mad2"]["comparison"]["entries"]["molecule"]
    entry["models"] = {
        "first": model_cells(1.0, ranked=False),
        "second": model_cells(2.0),
    }

    rows, columns, _, colours, summary = comparison_app.comparison_view(
        "mad2", "forces", "molecule", None
    )
    coloured = {
        (rule["if"]["filter_query"], rule["if"]["column_id"]) for rule in colours
    }

    assert [row["id"] for row in rows] == ["second", "first"]
    assert [row["status"] for row in rows] == ["Ranked", "Unranked"]
    assert {column["id"] for column in columns} >= {"status", "frames", *REFERENCES}
    assert coloured == {('{id} = "second"', key) for key in REFERENCES}
    assert tables.MAD_COLUMN_NOTE in summary

    _, _, _, _, summary = comparison_app.comparison_view("mad2", "forces", "bulk", None)
    assert tables.MAD_COLUMN_NOTE not in summary

    rows, columns, tooltips, _, _ = comparison_app.comparison_view(
        "mad2", "energy", "molecule", None
    )
    assert "status" not in {column["id"] for column in columns}
    assert "not ranked" in tooltips[1]["matpes/pbe"]


def test_comparison_reasons_follow_property(
    comparison_app: tables.ComparisonApp,
) -> None:
    """Force failures are listed on forces, not on stress."""
    entry = comparison_app.data["mad2"]["comparison"]["entries"]["bulk"]
    entry["models"]["second"]["not_scored"] = {"prediction failed": 2}

    _, _, forces, _, _ = comparison_app.comparison_view("mad2", "forces", "bulk", None)
    _, _, stress, _, _ = comparison_app.comparison_view("mad2", "stress", "bulk", None)
    assert "prediction failed" in forces[1]["MLIP"]["value"]
    assert "prediction failed" not in stress[1]["MLIP"]["value"]


def test_element_filter_for_selection() -> None:
    """Hide only selections affected by the global element filter."""
    dataset = {"elements": {"all": ["H", "Si"], "bulk": ["Si"], "molecule": ["H"]}}
    assert not tables.filtered_selection(dataset, "bulk", ["H"])
    assert not tables.filtered_selection(dataset, "all", None)
    assert "H" in tables.filtered_selection(dataset, "molecule", ["H"])
    assert "Si" in tables.filtered_selection(dataset, "all", ["Si"])
