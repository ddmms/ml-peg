"""Unit tests for per-column decimal formatting of table numbers."""

from __future__ import annotations

from dash.dash_table import DataTable
import pytest

from ml_peg.app.utils import register_callbacks
from ml_peg.app.utils.build_components import build_summary_table
from ml_peg.app.utils.utils import apply_column_decimals, column_decimals
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

# Raw M1 values are hundreds (0 dp) and raw M2 values straddle 0.1 (3 dp), while
# normalising maps M2 onto 0.0272 (4 dp if chosen per column) and M1 onto 0.448.
THRESHOLDS = {
    "M1": {"good": 0.0, "bad": 5000.0, "unit": "meV"},
    "M2": {"good": 0.0, "bad": 1.0, "unit": "eV"},
}
RAW_ROWS = [
    {"MLIP": "model-a", "M1": 2760.0, "M2": 0.9728},
    {"MLIP": "model-b", "M1": 135.0, "M2": 0.5},
]
COLUMNS = [
    {"id": "MLIP", "name": "MLIP"},
    {"id": "M1", "name": "M1", "type": "numeric"},
    {"id": "M2", "name": "M2", "type": "numeric"},
    {"id": "Score", "name": "Score", "type": "numeric"},
]


@pytest.fixture
def benchmark_callback(monkeypatch):
    """Capture a benchmark table's score callback without building an app."""
    registered = {}
    monkeypatch.setattr(
        register_callbacks,
        "callback",
        lambda *a, **k: lambda fn: registered.setdefault(fn.__name__, fn) or fn,
    )
    monkeypatch.setattr(register_callbacks, "clientside_callback", lambda *a, **k: None)
    register_callbacks.register_category_table_callbacks(
        "B1-table", use_thresholds=True
    )
    return registered["update_benchmark_table_scores"]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        # Smallest value 0.355 needs 3 dp for 3 s.f., so 11 shows as 11.000.
        ([11.0, 0.355, 2.004], 3),
        ([0.0272, 0.5], 4),
        ([11.0, 15.2], 1),
        ([1.5, 9.9], 2),
        ([2760.0, 135.0], 0),
        # Capped so a near-zero value can't demand a dozen decimals.
        ([1e-6, 3.0], 4),
        # Zero, NaN strings and None carry no scale information.
        ([0.0, "NaN", None, 0.42], 3),
    ],
)
def test_column_decimals(values: list, expected: int) -> None:
    """Decimals keep the column's smallest non-zero value at 3 s.f."""
    assert column_decimals(values) == expected


def test_column_decimals_without_numbers_falls_back() -> None:
    """A column with no usable numbers still gets a sensible default."""
    assert column_decimals(["NaN", None, 0.0]) == 2


def test_apply_column_decimals_sets_fixed_format_on_numeric_columns() -> None:
    """Numeric columns get one fixed-point format each, others are untouched."""
    columns = [
        {"id": "MLIP", "name": "MLIP"},
        {"id": "MAE", "name": "MAE", "type": "numeric"},
        {"id": "Score", "name": "Score", "type": "numeric"},
    ]
    rows = [
        {"MLIP": "a", "MAE": 11.0, "Score": 0.5},
        {"MLIP": "b", "MAE": 0.355, "Score": 0.0272},
    ]

    result = apply_column_decimals(columns, rows)

    assert "format" not in result[0]
    specifiers = {
        col["id"]: col["format"].to_plotly_json()["specifier"] for col in result[1:]
    }
    assert specifiers == {"MAE": ".3f", "Score": ".4f"}
    assert "format" not in columns[1], "input columns were mutated"


def test_apply_column_decimals_override_applies_to_every_column() -> None:
    """An explicit decimal count overrides the per-column choice."""
    columns = [
        {"id": "MLIP", "name": "MLIP"},
        {"id": "Bulk Crystals Score", "name": "Bulk Crystals Score", "type": "numeric"},
        {"id": "Conformers Score", "name": "Conformers Score", "type": "numeric"},
    ]
    rows = [
        {"MLIP": "a", "Bulk Crystals Score": 0.6824, "Conformers Score": 0.77},
        {"MLIP": "b", "Bulk Crystals Score": 0.0272, "Conformers Score": 0.65},
    ]

    result = apply_column_decimals(columns, rows, decimals=3)

    specifiers = {
        col["id"]: col["format"].to_plotly_json()["specifier"] for col in result[1:]
    }
    assert specifiers == {"Bulk Crystals Score": ".3f", "Conformers Score": ".3f"}


def test_summary_table_columns_share_one_precision() -> None:
    """Summary scores are all 3 dp, even beside a column of tiny scores."""
    mlip = next(iter(get_model_names(current_models)))
    tables = {}
    for name, score in (("bulk", 0.6824), ("conformers", 0.0272)):
        table = DataTable(id=f"{name}-table", data=[{"MLIP": mlip, "Score": score}])
        table.description = f"{name} description"
        tables[name] = table

    summary = build_summary_table(tables, table_id="unit-summary-table")

    specifiers = {
        column["id"]: column["format"].to_plotly_json()["specifier"]
        for column in summary.columns
        if column.get("type") == "numeric"
    }
    assert specifiers == {
        "Score": ".3f",
        "bulk Score": ".3f",
        "conformers Score": ".3f",
    }


def test_benchmark_columns_share_one_precision_when_normalized(
    benchmark_callback,
) -> None:
    """Normalised metrics are all 3 dp. Raw metrics keep their own decimals."""

    def columns_for(toggle_value: list[str] | None) -> dict[str, str]:
        result = benchmark_callback(
            None,
            THRESHOLDS,
            toggle_value,
            None,
            None,
            [dict(row) for row in RAW_ROWS],
            None,
            [dict(column) for column in COLUMNS],
        )
        return {
            column["id"]: column["format"].to_plotly_json()["specifier"]
            for column in result[3]
            if column.get("type") == "numeric"
        }

    # M2 normalises to 0.0272, which alone would ask for 4 dp.
    assert columns_for(["norm"]) == {"M1": ".3f", "M2": ".3f", "Score": ".3f"}
    # Unitful values have no shared scale, so each column still picks its own.
    assert columns_for(None)["M1"] == ".0f"


def test_large_metric_round_trip(benchmark_callback) -> None:
    """A large float sent back as an integer must still render in Dash."""
    large = 632574683216814000000
    result = benchmark_callback(
        None,
        THRESHOLDS,
        None,
        None,
        None,
        [dict(RAW_ROWS[0], M1=large)],
        None,
        [dict(column) for column in COLUMNS],
    )
    assert isinstance(result[0][0]["M1"], float)
    assert result[0][0]["M1"] == float(large)
