"""Test tooltips showing metric uncertainties."""

from __future__ import annotations

from dataclasses import fields

import pandas as pd

from ml_peg.analysis.utils.timeseries import MetricEstimate
from ml_peg.app.utils.utils import (
    UNCERTAINTY_CSV_FIELDS,
    add_uncertainty_tooltips,
    build_table_csv_frame,
    filter_rows_by_models,
)

UNCERTAINTIES = {
    "model_1": {
        "MAE": {
            "ci_low": 0.012,
            "ci_high": 0.018,
            "ci_low_ref": 0.01,
            "ci_high_ref": 0.02,
            "n_eff_min": 83.4,
            "method": "autocorrelation (Chodera)",
        }
    },
    "model_2": {"MAE": {"note": "no time series"}},
}
THRESHOLDS = {"MAE": {"good": 0.0, "bad": 0.1, "unit": "g/cm^3"}}


def rows():
    """
    Get table rows.

    Returns
    -------
    list[dict]
        Rows for three models.
    """
    return [
        {"MLIP": "model_1", "id": "model_1", "MAE": 0.015},
        {"MLIP": "model_2", "id": "model_2", "MAE": 0.025},
        {"MLIP": "model_3", "id": "model_3", "MAE": 0.035},
    ]


def test_uncertainty_tooltips():
    """Test confidence intervals are added to the tooltips of metric cells."""
    table_rows = rows()
    tooltips = add_uncertainty_tooltips(
        table_rows,
        [{"MLIP": "config"} for _ in table_rows],
        UNCERTAINTIES,
        THRESHOLDS,
    )

    assert tooltips[0]["MLIP"] == "config"
    assert tooltips[0]["MAE"]["value"].split("  \n") == [
        "95 % CI (sampling): [0.0120, 0.0180] g/cm^3",
        "95 % CI (incl. reference): [0.0100, 0.0200] g/cm^3",
        "Min. effective samples: 83",
        "Uncertainty method: autocorrelation (Chodera)",
    ]
    assert tooltips[1]["MAE"]["value"] == "Uncertainty note: no time series"
    assert "MAE" not in tooltips[2]


def test_uncertainty_tooltips_filtered_rows():
    """Test tooltips follow rows by model ID after filtering."""
    table_rows = filter_rows_by_models(rows(), ["model_2", "model_1"])
    table_rows = [row for row in table_rows if row["id"] != "model_1"]
    tooltips = add_uncertainty_tooltips(
        table_rows, [{} for _ in table_rows], UNCERTAINTIES, THRESHOLDS
    )

    assert [row["id"] for row in table_rows] == ["model_2"]
    assert tooltips[0]["MAE"]["value"] == "Uncertainty note: no time series"


def test_uncertainty_tooltips_hidden():
    """Test tooltips are omitted for normalised views and filtered cells."""
    table_rows = rows()
    tooltips = add_uncertainty_tooltips(
        table_rows,
        [{} for _ in table_rows],
        UNCERTAINTIES,
        THRESHOLDS,
        show_normalized=True,
    )
    assert tooltips == [{}, {}, {}]

    # Cleared by the element filter, so the saved CI no longer applies
    table_rows[0]["MAE"] = None
    # Notes explain why a metric is missing, so are still shown
    table_rows[1]["MAE"] = "NaN"
    tooltips = add_uncertainty_tooltips(
        table_rows, [{} for _ in table_rows], UNCERTAINTIES, THRESHOLDS
    )
    assert tooltips == [
        {},
        {"MAE": {"type": "markdown", "value": "Uncertainty note: no time series"}},
        {},
    ]


EXPORT_COLS = ["MLIP", "MAE"]


def test_csv_uncertainty_columns():
    """Test uncertainties are exported as columns after each metric."""
    frame = build_table_csv_frame(rows(), EXPORT_COLS, UNCERTAINTIES)

    assert list(frame.columns) == [
        "MLIP",
        "MAE",
        "MAE 95 % CI low (sampling)",
        "MAE 95 % CI high (sampling)",
        "MAE 95 % CI low (incl. reference)",
        "MAE 95 % CI high (incl. reference)",
        "MAE Min. effective samples",
        "MAE Uncertainty method",
        "MAE Uncertainty note",
    ]
    assert frame.iloc[0]["MAE 95 % CI low (sampling)"] == 0.012
    assert frame.iloc[0]["MAE Min. effective samples"] == 83.4
    assert frame.iloc[0]["MAE Uncertainty method"] == "autocorrelation (Chodera)"
    assert pd.isna(frame.iloc[0]["MAE Uncertainty note"])
    assert frame.iloc[1]["MAE Uncertainty note"] == "no time series"
    assert frame.iloc[2].drop(["MLIP", "MAE"]).isna().all()


def test_csv_uncertainty_columns_filtered_rows():
    """Test exported uncertainties follow rows by model ID after filtering."""
    table_rows = filter_rows_by_models(rows(), ["model_2", "model_3"])
    frame = build_table_csv_frame(table_rows, EXPORT_COLS, UNCERTAINTIES)

    # Only fields present for the displayed rows are exported
    assert list(frame.columns) == ["MLIP", "MAE", "MAE Uncertainty note"]
    assert list(frame["MLIP"]) == ["model_2", "model_3"]
    assert frame.iloc[0]["MAE Uncertainty note"] == "no time series"
    assert pd.isna(frame.iloc[1]["MAE Uncertainty note"])


def test_csv_uncertainty_columns_hidden():
    """Test uncertainties are omitted for normalised views and filtered cells."""
    plain = pd.DataFrame(rows()).reindex(columns=EXPORT_COLS)
    pd.testing.assert_frame_equal(
        build_table_csv_frame(rows(), EXPORT_COLS, UNCERTAINTIES, show_normalized=True),
        plain,
    )
    pd.testing.assert_frame_equal(build_table_csv_frame(rows(), EXPORT_COLS), plain)
    assert list(build_table_csv_frame([], EXPORT_COLS, UNCERTAINTIES).columns) == (
        EXPORT_COLS
    )

    # Cleared by the element filter, so the saved CI no longer applies
    table_rows = rows()
    table_rows[0]["MAE"] = None
    table_rows[1]["MAE"] = None
    frame = build_table_csv_frame(table_rows, EXPORT_COLS, UNCERTAINTIES)
    assert list(frame.columns) == EXPORT_COLS


def test_uncertainty_labels_match_metric_estimate():
    """Test every uncertainty field of ``MetricEstimate`` has a label in the app."""
    estimate_fields = {field.name for field in fields(MetricEstimate)} - {"value"}
    assert set(UNCERTAINTY_CSV_FIELDS) == estimate_fields
