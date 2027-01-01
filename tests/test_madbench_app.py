"""Test the MADBench page with synthetic app data."""

from __future__ import annotations

import json
import math

import pytest

from ml_peg.analysis.madbench.errors.analyse_errors import (
    PLACEHOLDER_TABLE,
    REFERENCES,
)
from ml_peg.analysis.utils.utils import get_table_style
from ml_peg.app.madbench.errors import app_errors

STEMS = list(REFERENCES)

# models trained on OMat24 and on MatPES r2SCAN
OMAT_MODEL = "mace-omat-0"
R2SCAN_MODEL = "mace-matpes-r2scan"
# without a known training reference, with a much larger error
OUTLIER = "outlier-model"


def stats(mae):
    """Get the statistics of one cell."""
    return {"mae": mae, "rmse": mae + 1, "p95": mae + 2, "max": mae + 3, "count": 10}


def sample(label, scale, elements, complete=True):
    """Build one sample, the r2SCAN model incomplete unless complete."""
    references = {
        a: {b: stats(scale * (i + j)) for j, b in enumerate(STEMS) if b != a}
        for i, a in enumerate(STEMS)
    }
    models = {
        OMAT_MODEL: {stem: stats(scale) for stem in STEMS},
        OUTLIER: {stem: stats(100 * scale) for stem in STEMS},
        R2SCAN_MODEL: {
            stem: stats(2 * scale) if complete else {"count": 3} for stem in STEMS
        },
    }
    forces = {"structures": 10, "references": references, "models": models}
    return {"label": label, "elements": elements, "forces": forces}


@pytest.fixture
def app(tmp_path, monkeypatch):
    """Get the page on two samples, the second with H and an incomplete model."""
    content = {
        "references": REFERENCES,
        "models": [OMAT_MODEL, R2SCAN_MODEL, OUTLIER],
        "samples": {
            "one": sample("One", 1.0, ["Si"]),
            "two": sample("Two", 3.0, ["H", "Si"], complete=False),
        },
    }
    (tmp_path / "madbench.json").write_text(json.dumps(content))
    (tmp_path / "errors_metrics_table.json").write_text(json.dumps(PLACEHOLDER_TABLE))
    (tmp_path / "info.json").write_text(json.dumps({"elements": ["H", "Si"]}))
    monkeypatch.setattr(app_errors, "DATA_PATH", tmp_path)
    return app_errors.get_app()


def test_mean_over_samples(app):
    """The mean is over per-sample MAEs, and needs a score in every sample."""
    note, _, references, reference_tips, _, _, rows, tips, _ = app.view(
        "mean", "forces", None, None
    )
    pbe, _ = rows

    assert pbe["omat24"] == pytest.approx(2.0)
    assert note.endswith(f"without a prediction for every structure: {R2SCAN_MODEL}.")
    assert references[0]["mad2_r2scan"] is None
    assert references[0]["mptrj"] == pytest.approx(10.0)
    assert "| One | 5.0 | 6.0 |" in reference_tips[0]["mptrj"]["value"]

    assert tips[0]["omat24"]["value"].startswith("| | MAE | RMSE | p95 | max | N |")
    assert "| One | 1.0 | 2.0 | 3.0 | 4.0 | 10 |" in tips[0]["omat24"]["value"]


def test_one_sample_and_filters(app):
    """One sample shows its own MAE, filters hide models and samples."""
    *_, rows, tips, _ = app.view("one", "forces", [R2SCAN_MODEL], None)

    assert [row["MLIP"] for row in rows] == [R2SCAN_MODEL]
    assert rows[0]["omat24"] == pytest.approx(2.0)
    assert "| Two |" not in tips[0]["omat24"]["value"]

    note, *tables = app.view("mean", "forces", None, ["H"])
    assert note == "Hidden, with excluded elements: Two."
    assert not any(tables)

    note, *_ = app.view("one", "stress", None, None)
    assert note == "No bulk stress labels in this dataset."


def test_reference_colours(app):
    """The reference matrix is coloured on one scale, its diagonal stays blank."""
    styles = app.view("one", "forces", None, None)[4]
    ends = get_table_style(
        [{"x": 1}, {"x": 2}], scored_data=[{"x": 1.0}, {"x": 0.0}], normalized=True
    )
    colours = {
        style["if"]["filter_query"]: style["backgroundColor"] for style in styles
    }

    assert {style["backgroundColor"] for style in ends} <= set(colours.values())
    assert not any("backgroundImage" in style for style in styles)

    # yellow for the smallest difference, as in other ML-PEG tables
    assert colours["{matpes_r2scan} = 1.0"] == ends[0]["backgroundColor"]


def test_colours_and_training_reference(app):
    """Only cells against the training reference are coloured, the others are white."""
    *_, rows, tips, styles = app.view("one", "forces", None, None)
    columns = [style for style in styles if style["if"].get("column_id") in STEMS]
    cells = {
        style["if"]["filter_query"]: style["backgroundColor"]
        for style in columns
        if style.get("backgroundColor", "").startswith("rgb")
    }
    white = {
        (style["if"]["filter_query"], style["if"]["column_id"])
        for style in columns
        if style.get("backgroundColor") == "white" and style["color"] == "inherit"
    }
    ends = get_table_style(
        [{"x": 1}, {"x": 2}], scored_data=[{"x": 1.0}, {"x": 0.0}], normalized=True
    )

    # one scale over all coloured cells, yellow for the smallest error
    assert cells == {
        "{omat24} = 1.0": ends[0]["backgroundColor"],
        "{matpes_r2scan} = 2.0": ends[1]["backgroundColor"],
    }
    assert not any("backgroundImage" in style for style in styles)

    # a PBE model is white against the other PBE references too, and a model with
    # an unknown training reference is white in every column
    own = {OMAT_MODEL: "omat24", R2SCAN_MODEL: "matpes_r2scan", OUTLIER: None}
    assert white == {
        (f'{{id}} = "{model}"', stem)
        for model in own
        for stem in STEMS
        if stem != own[model]
    }

    omat = tips[0]
    assert omat["matpes_pbe"]["value"].endswith(
        "Trained on OMat24, reference MatPES PBE."
    )
    assert omat["mptrj"]["value"].endswith(
        "Trained on OMat24, reference MPtrj PBE(+U)."
    )
    assert omat["omat24"]["value"].endswith("|")

    # its errors stay visible, without a colour
    assert rows[2]["omat24"] == 100.0
    assert tips[2]["omat24"]["value"].endswith("Training reference unknown.")


def test_log_colours_and_white_column(app, monkeypatch):
    """Colours follow one log scale, a column without an own model stays white."""
    monkeypatch.setitem(app_errors.TRAINING, R2SCAN_MODEL, ("OMat24", ["omat24"]))
    monkeypatch.setitem(app_errors.TRAINING, OUTLIER, ("OMat24", ["omat24"]))
    styles = app.view("one", "forces", None, None)[-1]
    cells = {style["if"]["filter_query"]: style for style in styles}
    expected = get_table_style(
        [{"x": 1}, {"x": 2}, {"x": 3}],
        scored_data=[{"x": 1.0}, {"x": 1 - math.log(2) / math.log(100)}, {"x": 0.0}],
        normalized=True,
    )

    # errors of 1, 2 and 100 sit at the start, 15 percent and the end of the scale
    assert [
        cells[f"{{omat24}} = {value}"]["backgroundColor"] for value in (1.0, 2.0, 100.0)
    ] == [style["backgroundColor"] for style in expected]

    styles = app.view("one", "forces", [OMAT_MODEL, R2SCAN_MODEL], None)[-1]
    column = [style for style in styles if style["if"].get("column_id") == "matpes_pbe"]
    assert [style.get("backgroundColor") for style in column] == ["white"] * 2


def test_training_reference_column(app, monkeypatch):
    """The column after the name holds the error against the training reference."""
    two = ("MatPES r2SCAN and MPtrj", ["matpes_r2scan", "mptrj"])
    monkeypatch.setitem(app_errors.TRAINING, R2SCAN_MODEL, two)
    one = app.data["samples"]["one"]
    one["forces"]["models"][R2SCAN_MODEL]["mptrj"] = stats(4.0)
    one["stress"] = one["forces"]
    app.data["models"] = [OUTLIER, OMAT_MODEL, R2SCAN_MODEL]

    # sorted by it, smallest first, the unknown training reference last
    in_one = {OMAT_MODEL: 1.0, R2SCAN_MODEL: 3.0, OUTLIER: None}
    in_mean = {OMAT_MODEL: 2.0, OUTLIER: None}
    views = {
        ("one", "forces"): in_one,
        ("one", "stress"): in_one,
        ("mean", "stress"): in_one,
        ("mean", "forces"): in_mean,
    }

    for (sample_key, prop), expected in views.items():
        columns, rows = app.view(sample_key, prop, None, None)[5:7]
        assert [column["name"] for column in columns[:2]] == [
            f"Model, MAE [{app_errors.PROPERTIES[prop][1]}]",
            "Training reference",
        ]
        assert [(row["MLIP"], row["training"]) for row in rows] == list(
            expected.items()
        )

    # on the scale of the coloured cells, from 1 to 4
    styles = app.view("one", "forces", None, None)[-1]
    colours = {
        style["if"]["filter_query"]: style["backgroundColor"]
        for style in styles
        if style["if"].get("column_id") == "training"
    }
    expected = get_table_style(
        [{"x": 1}, {"x": 3}],
        scored_data=[{"x": 1.0}, {"x": 1 - math.log(3) / math.log(4)}],
        normalized=True,
    )
    assert colours == {
        "{training} = 1.0": expected[0]["backgroundColor"],
        "{training} = 3.0": expected[1]["backgroundColor"],
        f'{{id}} = "{OUTLIER}"': "white",
    }

    # also white when the training data is none of the six references
    monkeypatch.setitem(app_errors.TRAINING, OUTLIER, ("MatterSim", []))
    styles = app.view("one", "forces", None, None)[-1]
    assert {"filter_query": f'{{id}} = "{OUTLIER}"', "column_id": "training"} in [
        style["if"] for style in styles if style.get("backgroundColor") == "white"
    ]

    header = app.build_layout().children[-1].tooltip_header
    assert header == {"training": app_errors.TRAINING_TIP}


def test_two_training_references():
    """Both training references of a model keep their colour."""
    assert app_errors.training_note("mace-mpa-0", "alexandria", "sAlex") == (False, "")
    assert app_errors.training_note("mace-mpa-0", "omat24", "OMat24") == (
        True,
        "Trained on MPtrj and sAlex, reference OMat24.",
    )
