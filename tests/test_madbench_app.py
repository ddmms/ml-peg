"""Test the MADBench page with synthetic app data."""

from __future__ import annotations

import json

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
    _, _, references, reference_tips, _, _, rows, tips, _ = app.view(
        "mean", "forces", None, None
    )
    pbe, r2scan, _ = rows

    assert pbe["omat24"] == pytest.approx(2.0)
    assert r2scan["omat24"] is None
    assert references[0]["mad2_r2scan"] is None
    assert references[0]["mptrj"] == pytest.approx(10.0)
    assert "| One | 5.0 | 6.0 |" in reference_tips[0]["mptrj"]["value"]

    assert tips[0]["omat24"]["value"].startswith("| | MAE | RMSE | p95 | max | N |")
    assert "| One | 1.0 | 2.0 | 3.0 | 4.0 | 10 |" in tips[0]["omat24"]["value"]
    assert "| Two | - | - | - | - | 3 of 10 |" in tips[1]["omat24"]["value"]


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
    """Grey cells are not ranked, so the best model on its own reference is yellow."""
    *_, rows, tips, styles = app.view("one", "forces", None, None)
    cells = {
        style["if"]["filter_query"]: style["backgroundColor"]
        for style in styles
        if style.get("backgroundColor", app_errors.GREY) != app_errors.GREY
    }
    grey = {
        (style["if"]["filter_query"], style["if"]["column_id"])
        for style in styles
        if style.get("backgroundColor") == app_errors.GREY
        and style["color"] == "#555555"
    }
    yellow = get_table_style(
        [{"x": 1}, {"x": 2}], scored_data=[{"x": 1.0}, {"x": 0.0}], normalized=True
    )[0]["backgroundColor"]

    # yellow for the smallest error, as in other ML-PEG tables
    assert cells["{omat24} = 1.0"] == yellow

    # the smallest error on MatPES r2SCAN is grey, so the r2SCAN model is yellow
    assert "{matpes_r2scan} = 1.0" not in cells
    assert cells["{matpes_r2scan} = 2.0"] == yellow
    assert not any("backgroundImage" in style for style in styles)

    # a PBE model is grey against the other PBE references too, and a model with
    # an unknown training reference is grey in every column
    own = {OMAT_MODEL: "omat24", R2SCAN_MODEL: "matpes_r2scan", OUTLIER: None}
    assert grey == {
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

    # its errors stay visible, without a rank
    assert rows[2]["omat24"] == 100.0
    assert "{omat24} = 100.0" not in cells
    assert tips[2]["omat24"]["value"].endswith("Training reference unknown.")


def test_rank_colours_and_grey_column(app, monkeypatch):
    """Colours follow ranks, a column without an own model stays all grey."""
    monkeypatch.setitem(app_errors.TRAINING, R2SCAN_MODEL, ("OMat24", ["omat24"]))
    monkeypatch.setitem(app_errors.TRAINING, OUTLIER, ("OMat24", ["omat24"]))
    styles = app.view("one", "forces", None, None)[-1]
    cells = {style["if"]["filter_query"]: style for style in styles}
    expected = get_table_style(
        [{"x": 1}, {"x": 2}, {"x": 3}],
        scored_data=[{"x": 1.0}, {"x": 0.5}, {"x": 0.0}],
        normalized=True,
    )

    # one large error does not flatten the other two colours
    assert [
        cells[f"{{omat24}} = {value}"]["backgroundColor"] for value in (1.0, 2.0, 100.0)
    ] == [style["backgroundColor"] for style in expected]

    styles = app.view("one", "forces", [OMAT_MODEL, R2SCAN_MODEL], None)[-1]
    column = [style for style in styles if style["if"].get("column_id") == "matpes_pbe"]
    assert [style.get("backgroundColor") for style in column] == [app_errors.GREY] * 2


def test_two_training_references():
    """Both training references of a model keep their colour."""
    assert app_errors.training_note("mace-mpa-0", "alexandria", "sAlex") == (False, "")
    assert app_errors.training_note("mace-mpa-0", "omat24", "OMat24") == (
        True,
        "Trained on MPtrj and sAlex, reference OMat24.",
    )
