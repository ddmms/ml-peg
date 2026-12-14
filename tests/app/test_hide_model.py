"""Unit tests for the per-row "hide model" table control."""

from __future__ import annotations

from dash.dash_table import DataTable

from ml_peg.app.utils.build_components import (
    HIDE_COLUMN_WIDTH,
    LINK_COLUMN_WIDTH,
    build_summary_table,
)
from ml_peg.app.utils.register_callbacks import remaining_after_hide
from ml_peg.app.utils.utils import (
    HIDE_COLUMN_ID,
    SUMMARY_TABLE_ID,
    hide_disabled_style,
    hide_tooltips,
    is_hide_cell,
)


def _column_ids(table: DataTable) -> list[str]:
    """Return the ordered column ids of a table."""
    return [column["id"] for column in table.columns]


def _source_table(rows: list[dict]) -> DataTable:
    """Build a minimal benchmark table for build_summary_table to summarise."""
    table = DataTable(id="unit-source-table", data=rows)
    table.description = "unit"
    table.model_name_map = {}
    return table


def test_summary_table_leads_with_the_hide_column() -> None:
    """The pinned block is hide -> MLIP -> link on the overall summary.

    The sticky ``left`` offsets in theme.css are written in that order.
    """
    source = _source_table([{"MLIP": "mace-mp-0a", "Score": 0.5}])

    table = build_summary_table({"Cat": source})

    assert _column_ids(table)[:3] == [HIDE_COLUMN_ID, "MLIP", "link"]


def test_category_summary_table_leads_with_the_hide_column() -> None:
    """Tables without a docs-link column pin hide -> MLIP."""
    source = _source_table([{"MLIP": "mace-mp-0a", "Score": 0.5}])

    table = build_summary_table({"Cat": source}, table_id="cat-summary-table")

    assert _column_ids(table)[:2] == [HIDE_COLUMN_ID, "MLIP"]


def test_summary_rows_carry_the_canonical_model_key() -> None:
    """DataTable only exposes ``active_cell["row_id"]`` for rows with an "id"."""
    source = _source_table([{"MLIP": "mace-mp-0a", "Score": 0.5}])

    table = build_summary_table({"Cat": source})

    assert all(row["id"] == row["MLIP"] for row in table.data)


def test_summary_table_width_accounts_for_the_hide_column() -> None:
    """The weight grid is sized from total_column_width, so it must include it.

    A missing 30px here drifts every weight box out of line with its column.
    """
    source = _source_table([{"MLIP": "mace-mp-0a", "Score": 0.5}])

    table = build_summary_table({"Cat": source})

    natural = sum(w for w in table.column_widths.values() if w)
    assert table.total_column_width == natural + LINK_COLUMN_WIDTH + HIDE_COLUMN_WIDTH


def test_hide_column_holds_no_row_data() -> None:
    """The column must not add a key to the rows.

    The analysis layer derives a table's metric columns from the keys of its
    first row, so a "hide" key would be scored and weighted as a metric.
    """
    source = _source_table([{"MLIP": "mace-mp-0a", "Score": 0.5}])

    table = build_summary_table({"Cat": source})

    assert all(HIDE_COLUMN_ID not in row for row in table.data)


def test_hide_removes_the_clicked_model() -> None:
    """A click on the hide column drops that row's model from the selection."""
    cell = {"row_id": "mace-mp-0a", "column_id": HIDE_COLUMN_ID, "row": 0}

    assert remaining_after_hide(cell, ["mace-mp-0a", "chgnet"]) == ["chgnet"]


def test_hide_keeps_the_rest_of_the_selection() -> None:
    """Only the clicked model goes: the selection is not collapsed to one table.

    A handler driven by a table's ``data`` would write back only the models that
    table happens to hold; this one subtracts from the global selection.
    """
    cell = {"row_id": "chgnet", "column_id": HIDE_COLUMN_ID, "row": 1}

    remaining = remaining_after_hide(cell, ["mace-mp-0a", "chgnet", "sevennet"])

    assert remaining == ["mace-mp-0a", "sevennet"]


def test_hide_refuses_the_last_visible_model() -> None:
    """Emptying the selection blanks every table in the app, so refuse."""
    cell = {"row_id": "mace-mp-0a", "column_id": HIDE_COLUMN_ID, "row": 0}

    assert remaining_after_hide(cell, ["mace-mp-0a"]) is None


def test_hide_ignores_clicks_on_other_columns() -> None:
    """Metric clicks drive the plots and must not touch the model filter."""
    cell = {"row_id": "mace-mp-0a", "column_id": "Score", "row": 0}

    assert remaining_after_hide(cell, ["mace-mp-0a", "chgnet"]) is None


def test_hide_ignores_a_model_already_hidden() -> None:
    """A stale click must not rewrite the store with an identical selection."""
    cell = {"row_id": "sevennet", "column_id": HIDE_COLUMN_ID, "row": 0}

    assert remaining_after_hide(cell, ["mace-mp-0a", "chgnet"]) is None


def test_hide_ignores_rows_without_a_model_key() -> None:
    """``row_id`` is absent unless the row carries an "id"."""
    cell = {"row_id": None, "column_id": HIDE_COLUMN_ID, "row": 0}

    assert remaining_after_hide(cell, ["mace-mp-0a", "chgnet"]) is None


def test_is_hide_cell_tolerates_no_selection() -> None:
    """Every other active_cell consumer calls this before reading the cell."""
    assert not is_hide_cell(None)
    assert not is_hide_cell({})


def test_control_is_dimmed_only_when_one_model_remains() -> None:
    """The refusal above is signposted rather than silently doing nothing."""
    assert hide_disabled_style(["mace-mp-0a"])
    assert hide_disabled_style(["mace-mp-0a", "chgnet"]) == []


def test_dimming_follows_the_selection_not_the_table() -> None:
    """A benchmark where only one model has results still allows hiding.

    Its table shows a single row while other models stay selected, so dimming
    on row count would disable a control that ``remaining_after_hide`` honours.
    """
    cell = {"row_id": "mace-mp-0a", "column_id": HIDE_COLUMN_ID, "row": 0}
    selected = ["mace-mp-0a", "chgnet"]

    assert remaining_after_hide(cell, selected) == ["chgnet"]
    assert hide_disabled_style(selected) == []


def test_untouched_filter_is_not_dimmed() -> None:
    """Before the filter is first used the selection is every model."""
    assert hide_disabled_style(None) == []


def test_each_control_is_named_for_its_model() -> None:
    """The glyph is drawn in CSS, so the tooltip is its only accessible name."""
    rows = [{"MLIP": "mace-mp-0a"}, {"MLIP": "chgnet"}]

    tooltips = hide_tooltips(rows, None)

    assert [tip[HIDE_COLUMN_ID] for tip in tooltips] == [
        "Hide mace-mp-0a",
        "Hide chgnet",
    ]


def test_naming_the_controls_keeps_existing_tooltips() -> None:
    """Level-of-theory warnings share the per-row tooltip mapping."""
    rows = [{"MLIP": "mace-mp-0a"}]
    existing = [{"MLIP": "trained on DFT"}]

    tooltips = hide_tooltips(rows, existing)

    assert tooltips[0]["MLIP"] == "trained on DFT"
    assert tooltips[0][HIDE_COLUMN_ID] == "Hide mace-mp-0a"


def test_summary_table_id_is_the_one_with_a_link_column() -> None:
    """Guards the assumption the two column-order tests above are split on."""
    source = _source_table([{"MLIP": "mace-mp-0a", "Score": 0.5}])

    table = build_summary_table({"Cat": source}, table_id=SUMMARY_TABLE_ID)

    assert "link" in _column_ids(table)
