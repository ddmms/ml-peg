"""General utility functions for Dash application."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from copy import deepcopy
from functools import lru_cache
import json
from numbers import Number
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from dash.dash_table import DataTable
import dash.dash_table.Format as TableFormat
from matplotlib import colormaps
import numpy as np
import pandas as pd
import yaml

from ml_peg import models as ml_peg_models
from ml_peg.models import MODELS_ROOT
from ml_peg.models.get_models import get_model_names

RESERVED_TABLE_COLUMNS = ("MLIP", "Score", "id", "link", "hide")

# Per-row "hide this model" control, on every table. The column carries no key
# in the row dicts (the glyph is drawn by data/ui/utils/hide_column.css on the
# empty cell), so the analysis layer, which derives a table's metrics from its
# first row's keys, never scores it as one.
HIDE_COLUMN_ID = "hide"
HIDE_COLUMN_WIDTH = 30

#: States of a model's calculations worth reporting, and the colour each is
#: marked in. A model never run has nothing to say, and one that completed needs
#: no explanation.
RUN_STATE_COLOURS = {
    "failed": "#b3261e",
    "incomplete": "#9a6700",
    "stale": "#9a6700",
}
REPORTED_STATES = tuple(RUN_STATE_COLOURS)

# Single source of truth for the default table colour scheme. Referenced by the
# colour-scheme dropdown, its backing store, and every ``cmap_name or ...``
# fallback so the shown scheme and the cell colouring can never disagree.
DEFAULT_COLORMAP = "viridis_r"

# The overall summary table's component id, shared by the builders and the
# callback registrations that special-case it (link column, header padding,
# score-store prefix).
SUMMARY_TABLE_ID = "summary-table"


class ThresholdEntry(TypedDict):
    """Structure describing the normalization thresholds for a metric."""

    good: float
    bad: float
    unit: str
    level_of_theory: NotRequired[str]
    level_of_theory_category: NotRequired[str]


Thresholds = dict[str, ThresholdEntry]


def default_weight_store_data(table: DataTable) -> dict[str, float]:
    """
    Build initial weight-store data covering every configurable table column.

    Missing values are filled with ``1.0``. The category and overall summary
    weight stores are mounted at the top level of the app, rather than inside an
    individual page, so a weight changed from one page (such as a test suite
    page) must still find a complete set for a category page that is not open.

    This sets the store's initial data only. A persisted session store replaces
    it on mount, so the weight callbacks must still cope with absent columns.

    Parameters
    ----------
    table
        Table whose configurable columns need explicit stored weights.

    Returns
    -------
    dict[str, float]
        Weight mapping containing one entry for every non-reserved table column
        (i.e. not Score etc).
    """
    weights = dict(getattr(table, "weights", None) or {})
    for column in table.columns:
        column_id = column.get("id")
        if column_id not in RESERVED_TABLE_COLUMNS:
            weights.setdefault(column_id, 1.0)
    return weights


def store_data_equal(left: Any, right: Any) -> bool:
    """
    Check whether two Dash store values represent the same table state.

    Used before returning callback outputs so unchanged stores can be returned
    as ``dash.no_update``. This treats matching ``NaN`` values as equal because
    table rows can contain missing numeric values, and Python's normal equality
    would otherwise treat unchanged rows as different.

    Parameters
    ----------
    left
        First Dash store value to compare.
    right
        Second Dash store value to compare.

    Returns
    -------
    bool
        Whether both values can be treated as unchanged.
    """
    if left is right:
        return True

    if isinstance(left, Number) and isinstance(right, Number):
        try:
            if np.isnan(left) and np.isnan(right):
                return True
        except TypeError:
            pass
        return left == right

    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return False
        return all(store_data_equal(left[key], right[key]) for key in left)

    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return False
        return all(
            store_data_equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )

    return left == right


def colour_from_cmap(cmap_name: str | None, position: float) -> str:
    """
    Return a CSS RGB colour sampled from a Matplotlib colormap.

    Parameters
    ----------
    cmap_name
        Name of the selected Matplotlib colormap. Falls back to ``viridis_r`` if
        missing or invalid.
    position
        Position in the colormap from 0.0 to 1.0.

    Returns
    -------
    str
        CSS ``rgb(...)`` colour string.
    """
    try:
        cmap = colormaps[cmap_name or DEFAULT_COLORMAP]
    except KeyError:
        cmap = colormaps[DEFAULT_COLORMAP]

    clamped = min(max(position, 0.0), 1.0)
    rgb = tuple(int(255 * channel) for channel in cmap(clamped)[:3])
    return f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})"


def get_threshold_colours(cmap_name: str | None = DEFAULT_COLORMAP) -> dict[str, str]:
    """
    Get good/bad threshold colours for the active table colormap.

    Normalised table cells map a good score of 1.0 to the start of the colormap
    and a bad score of 0.0 to the end of the colormap.

    Parameters
    ----------
    cmap_name
        Name of the selected Matplotlib colormap.

    Returns
    -------
    dict[str, str]
        CSS colours keyed by ``"good"`` and ``"bad"``.
    """
    return {
        "good": colour_from_cmap(cmap_name, 0.0),
        "bad": colour_from_cmap(cmap_name, 1.0),
    }


def build_threshold_input_style(border_colour: str) -> dict[str, str]:
    """
    Build the inline style for a threshold value input.

    Parameters
    ----------
    border_colour
        CSS colour used for the input border.

    Returns
    -------
    dict[str, str]
        Inline Dash style dictionary.
    """
    # The good/bad colour is dynamic (follows the colormap), so pass it to the
    # inner <input>'s border via an inherited CSS variable rather than drawing a
    # second box on the .dash-input-container wrapper (see theme.css).
    return {
        "width": "54px",
        "fontSize": "12px",
        "padding": "2px 4px",
        "boxSizing": "border-box",
        "margin": "0 auto",
        "display": "block",
        "--mlpeg-input-border": border_colour,
    }


def weight_input_style() -> dict[str, str]:
    """
    Build the inline style for a metric weight input.

    Returns
    -------
    dict[str, str]
        Inline Dash style dictionary.
    """
    # No border/radius here: dcc.Input wraps the <input> in a
    # .dash-input-container, and the inner <input> already draws the box (see
    # theme.css). Styling this wrapper too gave a redundant box-in-a-box.
    return {
        "width": "54px",
        "fontSize": "12px",
        "padding": "2px 4px",
        "textAlign": "center",
    }


class _TestSuiteEntryRequired(TypedDict):
    """Keys always present in a test suite attribution badge entry."""

    label: str
    type: str
    color: str
    text_color: str


class TestSuiteEntry(_TestSuiteEntryRequired, total=False):
    """
    Style and link metadata for benchmark test suite attribution badges.

    Inherits the required style keys and adds the optional link, hover and
    description metadata, which individual test suites may omit.
    """

    url: str
    logo: str
    icon: str
    tooltip: str
    description: str
    project_url: str
    paper_url: str
    github: str


def get_mlip_column_width(
    *,
    char_width: int = 9,
    padding: int = 40,
    min_width: int = 150,
) -> int:
    """
    Return a single shared MLIP-column width for all app tables.

    Parameters
    ----------
    char_width
        Approximate pixel width per character.
    padding
        Extra padding to add to the widest model label.
    min_width
        Minimum width for the MLIP column in pixels.

    Returns
    -------
    int
        Fixed pixel width large enough for the longest base model name with a
        little extra room for display suffixes such as ``-D3``.
    """
    longest_name = max((len(name) for name in get_model_names()), default=0)
    return max(min_width, longest_name * char_width + padding + 30)


def calculate_column_widths(
    columns: list[str],
    widths: dict[str, float] | None = None,
    *,
    char_width: int = 9,
    padding: int = 40,
    min_metric_width: int = 140,
) -> dict[str, int]:
    """
    Calculate column widths based on column titles with minimum width enforcement.

    Parameters
    ----------
    columns
        List of column names from DataTable.
    widths
        Dictionary of column widths. Default is {}.
    char_width
        Approximate pixel width per character.
    padding
        Extra padding to add to calculated width.
    min_metric_width
        Minimum width for metric columns in pixels.

    Returns
    -------
    dict[str, int]
        Mapping of column IDs to pixel widths.
    """
    widths = widths if widths else {}
    # Fixed widths for static columns
    widths.setdefault(
        "MLIP",
        get_mlip_column_width(
            char_width=char_width,
            padding=padding,
            min_width=150,
        ),
    )
    widths.setdefault("Score", 100)

    for col in columns:
        if col not in ("MLIP", "Score"):
            # Calculate width based on column title length
            calculated_width = len(col) * char_width + padding
            # Enforce minimum width
            widths.setdefault(col, max(calculated_width, min_metric_width))

    return widths


def is_numeric_column(rows: list[dict], column_id: str) -> bool:
    """
    Determine whether a column contains numeric values.

    Parameters
    ----------
    rows
        Table rows to inspect.
    column_id
        Column identifier to check.

    Returns
    -------
    bool
        ``True`` when any non-null entry is numeric, otherwise ``False``.
    """
    for row in rows:
        value = row.get(column_id)
        if value is None:
            continue
        if isinstance(value, int | float):
            return True
        try:
            float(value)
        except (TypeError, ValueError):
            return False
        else:
            return True
    return False


# Decimal places for table numbers: enough for the column's smallest non-zero
# value to keep this many significant figures, within these bounds.
TABLE_SIG_FIGS = 3
MAX_TABLE_DECIMALS = 4
DEFAULT_TABLE_DECIMALS = 2

# Fixed decimals for tables whose columns are all 0-1 scores.
SCORE_TABLE_DECIMALS = 3


def column_decimals(values: Sequence[object]) -> int:
    """
    Choose one decimal count for a table column.

    Every value in a column is shown with the same number of decimals, chosen so
    the smallest non-zero magnitude still shows ``TABLE_SIG_FIGS`` significant
    figures (e.g. 11.000 alongside 0.355, not 11.0 alongside 0.355).

    Parameters
    ----------
    values
        Column values. Non-numeric entries (``"NaN"``, ``None``) and zeros are
        ignored, as they carry no scale information.

    Returns
    -------
    int
        Decimal places, between 0 and ``MAX_TABLE_DECIMALS``.
    """
    magnitudes = [
        abs(value)
        for value in values
        if isinstance(value, int | float)
        and not isinstance(value, bool)
        and np.isfinite(value)
        and value != 0
    ]
    if not magnitudes:
        return DEFAULT_TABLE_DECIMALS
    leading = int(np.floor(np.log10(min(magnitudes))))
    return int(np.clip(TABLE_SIG_FIGS - 1 - leading, 0, MAX_TABLE_DECIMALS))


def apply_column_decimals(
    columns: Sequence[Mapping[str, object]],
    rows: Sequence[Mapping[str, object]] | None,
    decimals: int | None = None,
) -> list[dict[str, object]]:
    """
    Give each numeric column a fixed decimal format.

    Parameters
    ----------
    columns
        DataTable column definitions. Only ``type: "numeric"`` columns change.
    rows
        Rows the table will display, used to pick each column's decimals.
        Ignored when ``decimals`` is set.
    decimals
        Decimal places for every numeric column, for tables whose columns hold
        the same kind of quantity. Default is None, choosing them per column.

    Returns
    -------
    list[dict[str, object]]
        Copies of the column definitions with ``format`` set on numeric columns.
    """
    rows = rows or []
    updated = []
    for column in columns:
        column_copy = dict(column)
        if column_copy.get("type") == "numeric":
            column_id = column_copy.get("id")
            column_dp = (
                decimals
                if decimals is not None
                else column_decimals([row.get(column_id) for row in rows])
            )
            column_copy["format"] = TableFormat.Format(
                precision=column_dp, scheme=TableFormat.Scheme.fixed
            )
        updated.append(column_copy)
    return updated


def clean_thresholds(
    raw_thresholds: dict[str, dict[str, object]] | None,
) -> Thresholds:
    """
    Convert raw normalization mappings into ``good``/``bad`` bounds with units.

    Parameters
    ----------
    raw_thresholds
        Raw normalization structure read from json file.

    Returns
    -------
    Thresholds
        Mapping containing float thresholds and unit strings.
    """
    if raw_thresholds is None:
        raise TypeError("Threshold metadata must be provided as a dictionary.")

    thresholds: Thresholds = {}

    for metric, bounds in raw_thresholds.items():
        try:
            good_val = float(bounds["good"])
            bad_val = float(bounds["bad"])
            raw_unit = bounds.get("unit")
            unit_val = str(raw_unit) if raw_unit not in (None, "") else None
            raw_level = bounds.get("level_of_theory", bounds.get("level"))
            level_val = str(raw_level) if raw_level not in (None, "") else None
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Threshold entries must include 'good', 'bad', and 'unit': {bounds}"
            ) from exc
        if not unit_val:
            raise ValueError(f"Unit must be a non-empty string for metric '{metric}'.")

        entry: dict[str, float | str | None] = {
            "good": good_val,
            "bad": bad_val,
            "unit": unit_val,
        }

        if level_val:
            entry["level_of_theory"] = level_val

        if category := bounds.get("level_of_theory_category"):
            entry["level_of_theory_category"] = category
        thresholds[metric] = entry

    return thresholds


def is_missing_score(score: object) -> bool:
    """
    Check whether a metric score holds no usable value.

    ``None`` and ``NaN`` both mean "no result", and which one a cell holds
    depends on where it came from, not on the model, so scoring treats them
    alike.

    Parameters
    ----------
    score
        Metric score to check.

    Returns
    -------
    bool
        `True` if the score is missing, otherwise `False`.
    """
    if score is None or score == "NaN":
        return True
    return isinstance(score, float) and np.isnan(score)


def clean_weights(raw_weights: dict[str, float] | None) -> dict[str, float]:
    """
    Convert potentially non-numeric weight values into floats.

    Parameters
    ----------
    raw_weights
        Mapping from metric name to supplied weight.

    Returns
    -------
    dict[str, float]
        Dictionary containing only numeric weight values.
    """
    if not raw_weights:
        return {}

    weights: dict[str, float] = {}
    for metric, value in raw_weights.items():
        try:
            weights[metric] = float(value)
        except (TypeError, ValueError):
            continue
    return weights


def clean_table_data(rows: list[dict], weights: dict[str, float] | None = None):
    """
    Ensure data does not exceed int limits, and invalidate affected scores.

    A metric that is missing or out of range makes the row's overall score
    meaningless, so it is set to NaN. Metrics that contribute to no model's score
    leave it alone, matching `calc_table_scores`: those weighted zero, and those
    missing for every model.

    Parameters
    ----------
    rows
        List of table rows to clean.
    weights
        Weight for each metric. Default is 1.0 for each metric.
    """
    weights = weights or {}

    # Listed up front: ``row["Score"]`` is assigned below, which would otherwise
    # risk mutating a row while iterating it. Rows need not share their keys, so
    # take every metric any row has, and treat one a row lacks as missing.
    metrics = {key for row in rows for key in row if key not in RESERVED_TABLE_COLUMNS}

    for row in rows:
        for key in metrics:
            value = row.get(key)
            if value is None or (
                isinstance(value, int | float)
                and (value > np.iinfo(np.int64).max or value < np.iinfo(np.int64).min)
            ):
                row[key] = "NaN"

    scored_metrics = [
        key
        for key in metrics
        if weights.get(key, 1.0) != 0
        and any(not is_missing_score(row.get(key)) for row in rows)
    ]

    for row in rows:
        if any(is_missing_score(row.get(key)) for key in scored_metrics):
            row["Score"] = "NaN"


def none_to_nan(rows: list[dict]) -> None:
    """
    Replace None values with NaN.

    Parameters
    ----------
    rows
        List of table rows to replace None values in.
    """
    for row in rows:
        for key, value in row.items():
            if value is None or (isinstance(value, float) and np.isnan(value)):
                row[key] = "NaN"


def hide_column_spec() -> dict[str, str]:
    """
    Column definition for the per-row "hide model" control.

    Returns
    -------
    dict[str, str]
        DataTable column definition. No ``type`` is set, so the column is skipped
        by ``apply_column_decimals`` and ``format_metric_columns``.
    """
    return {"id": HIDE_COLUMN_ID, "name": ""}


def hide_cell_conditional() -> dict[str, object]:
    """
    Fixed-width ``style_cell_conditional`` entry for the hide column.

    Returns
    -------
    dict[str, object]
        Style rule pinning the column to ``HIDE_COLUMN_WIDTH``. The width must be
        fixed: theme.css offsets the other pinned columns by it.
    """
    width = f"{HIDE_COLUMN_WIDTH}px"
    return {
        "if": {"column_id": HIDE_COLUMN_ID},
        "width": width,
        "minWidth": width,
        "maxWidth": width,
        "textAlign": "center",
        "padding": "0",
    }


def hide_disabled_style(selected_models: Sequence[str] | None = None) -> list[dict]:
    """
    Style rules dimming the hide control when only one model is selected.

    Hiding the last selected model would blank every table, so the control
    refuses (``remaining_after_hide``); dimming signposts that.

    Judged on the global selection, not on the table's own rows: a benchmark
    where only one model has results still shows a single row while others
    remain selected, and hiding that one is allowed.

    Parameters
    ----------
    selected_models
        Models currently selected in the global model filter. ``None`` means
        the filter is untouched, so every model is selected.

    Returns
    -------
    list[dict]
        A single ``style_data_conditional`` rule, or an empty list while more
        than one model is selected.
    """
    if selected_models is None:
        # Bare get_model_names() returns the whole YAML, ignoring --models.
        selected = get_model_names(ml_peg_models.current_models)
    else:
        selected = selected_models
    if len(selected) > 1:
        return []
    return [
        {
            "if": {"column_id": HIDE_COLUMN_ID},
            "opacity": "0.25",
            "cursor": "not-allowed",
        }
    ]


def hide_tooltips(
    rows: Sequence[Mapping[str, Any]] | None,
    tooltip_data: list[dict] | None,
) -> list[dict]:
    """
    Name the hide column's cells on hover, per row.

    The glyph is drawn in CSS, so the cell carries no text to hover over and
    say what it does. Dash does not bind tooltip content to a cell's accessible
    name; that is the control's own ``aria-label``, from hide_column_button.js.

    Parameters
    ----------
    rows
        Rows the table is about to display.
    tooltip_data
        Existing per-row tooltip mapping (level-of-theory warnings), one entry
        per row. Modified in place when it is the right length.

    Returns
    -------
    list[dict]
        Tooltip rows including the hide column's entries.
    """
    rows = rows or []
    if not tooltip_data or len(tooltip_data) != len(rows):
        tooltip_data = [{} for _ in rows]
    for row, tooltips in zip(rows, tooltip_data, strict=True):
        model = row.get("MLIP") or row.get("id")
        if model:
            tooltips[HIDE_COLUMN_ID] = f"Hide {model}"
    return tooltip_data


def is_hide_cell(active_cell: Mapping[str, Any] | None) -> bool:
    """
    Check whether a table's ``active_cell`` is a click on the hide control.

    Every other ``active_cell`` consumer (plots, structure viewers, heatmaps)
    must ignore such a click, so what they display survives it.

    Parameters
    ----------
    active_cell
        Dash ``active_cell`` payload.

    Returns
    -------
    bool
        `True` if the hide column was clicked.
    """
    return bool(active_cell) and active_cell.get("column_id") == HIDE_COLUMN_ID


def filter_rows_by_models(
    rows: list[dict] | None,
    selected_models: Sequence[str] | None,
) -> list[dict]:
    """
    Filter table rows to only those whose model identifier is selected.

    Parameters
    ----------
    rows
        Table rows containing an ``MLIP`` display name and optionally an ``id``
        canonical model key.
    selected_models
        Model identifiers to keep. ``None`` returns the original rows unchanged.

    Returns
    -------
    list[dict]
        Filtered rows preserving original order.
    """
    if not rows:
        return []
    if selected_models is None:
        return rows
    selected = {m for m in selected_models if m}
    if not selected:
        return []
    return [
        row
        for row in rows
        if (row.get("MLIP") in selected) or (row.get("id") in selected)
    ]


def row_has_no_results(
    row: dict[str, str | float | None], columns: set[str] | None = None
) -> bool:
    """
    Check whether a table row has no result in any metric column.

    Parameters
    ----------
    row
        Table row to check.
    columns
        Only consider these columns, e.g. those a table displays. Default is
        every column in the row.

    Returns
    -------
    bool
        `True` if no metric column holds a value, otherwise `False`.
    """
    for key, value in row.items():
        if key in RESERVED_TABLE_COLUMNS:
            continue
        if columns is not None and key not in columns:
            continue
        if value is None or value == "NaN" or value == "":
            continue
        if isinstance(value, float) and np.isnan(value):
            continue
        return False
    return True


def drop_empty_model_rows(
    rows: list[dict[str, str | float | None]] | None,
    columns: set[str] | None = None,
    run_states: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, str | float | None]]:
    """
    Drop model rows if no metric column has a value.

    A model whose calculations failed, or were interrupted, is kept despite having
    no results, as dropping it would make it indistinguishable from one that was
    never run.

    Parameters
    ----------
    rows
        Table rows to be filtered.
    columns
        Only consider these columns, e.g. those a table displays. Default is
        every column in the row.
    run_states
        State of each model's calculations, keyed by model name. Default is `None`,
        dropping every empty row.

    Returns
    -------
    list[dict[str, str | float | None]]
        Filtered rows that have at least one metric result, or something to report.
    """
    if not rows:
        return []
    run_states = run_states or {}
    return [
        row
        for row in rows
        if not row_has_no_results(row, columns)
        or (run_states.get(str(row.get("id")), {}).get("state") in REPORTED_STATES)
    ]


def build_run_state_warnings(
    rows: list[dict[str, Any]] | None,
    run_states: dict[str, dict[str, str]] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Generate styles and tooltips reporting how a model's calculations went.

    Parameters
    ----------
    rows
        Table rows currently displayed in the DataTable.
    run_states
        State of each model's calculations, keyed by model name.

    Returns
    -------
    tuple[list[dict[str, Any]], list[dict[str, Any]]]
        Conditional styles marking the rows, and one tooltip dict per row.
    """
    styles: list[dict[str, Any]] = []
    tooltips: list[dict[str, Any]] = [{} for _ in rows or []]
    if not rows or not run_states:
        return styles, tooltips

    for index, row in enumerate(rows):
        model = str(row.get("id"))
        reported = run_states.get(model, {})
        state = reported.get("state")
        if state not in REPORTED_STATES:
            continue

        note = reported.get("note") or ""
        lines = [f"**Calculations {state}**", f"- {note}" if note else ""]
        if state in ("failed", "incomplete"):
            lines.append("- Any missing results are not a model limitation")
        tooltips[index]["MLIP"] = {
            "type": "markdown",
            "value": "\n".join(line for line in lines if line),
        }

        filter_query = "{id} = " + json.dumps(model)
        styles.append(
            {
                "if": {"column_id": "MLIP", "filter_query": filter_query},
                "fontStyle": "italic",
                "color": RUN_STATE_COLOURS[state],
            }
        )

    return styles, tooltips


def merge_tooltip_rows(
    *tooltip_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Merge tooltips built for the same rows, joining any that share a column.

    Parameters
    ----------
    *tooltip_rows
        Tooltip dicts per row, as built by each source of tooltips.

    Returns
    -------
    list[dict[str, Any]]
        One tooltip dict per row, combining every source.
    """
    merged: list[dict[str, Any]] = [{} for _ in max(tooltip_rows, key=len, default=[])]
    for rows in tooltip_rows:
        for index, tooltips in enumerate(rows):
            for column, tooltip in tooltips.items():
                existing = merged[index].get(column)
                if existing is None:
                    merged[index][column] = tooltip
                    continue
                # Both markdown, so the sections read as one tooltip
                merged[index][column] = {
                    "type": "markdown",
                    "value": f"{existing['value']}\n\n{tooltip['value']}",
                }
    return merged


def get_scores(
    raw_rows: list[dict],
    scored_rows: list[dict],
    thresholds: Thresholds | None,
    toggle_value: list[str] | None,
) -> list[dict]:
    """
    Build table rows, with either unitful or unitless scores as requested.

    Parameters
    ----------
    raw_rows
        Unitful metric values.
    scored_rows
        Rows with calculated unitless scores.
    thresholds
        Normalisation thresholds, or ``None`` for raw metrics.
    toggle_value
        Current state of the “Show normalized values” toggle.

    Returns
    -------
    list[dict]
        Rows to render in the DataTable.
    """
    show_normalized = bool(toggle_value) and toggle_value[0] == "norm"
    if not (show_normalized and thresholds):
        return raw_rows

    return scored_rows


WARNING_ICON_URLS = {
    "dft": (
        'url("data:image/svg+xml;utf8,'
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'>"
        "<path fill='%23d9534f' d='M8 1.1 15.2 14H0.8Z'/>"
        "<path fill='%23212121' "
        "d='M7.25 11.9h1.5V13h-1.5zM7.36 5.2h1.28l.3 5.4h-1.88z'/>"
        '</svg>")'
    ),
    "high_level": (
        'url("data:image/svg+xml;utf8,'
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'>"
        "<path fill='%23f0ad4e' d='M8 1.1 15.2 14H0.8Z'/>"
        "<path fill='%23212121' "
        "d='M7.25 11.9h1.5V13h-1.5zM7.36 5.2h1.28l.3 5.4h-1.88z'/>"
        '</svg>")'
    ),
    "experimental": (
        'url("data:image/svg+xml;utf8,'
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'>"
        "<path fill='%235cb85c' d='M8 1.1 15.2 14H0.8Z'/>"
        "<path fill='%23212121' "
        "d='M7.25 11.9h1.5V13h-1.5zM7.36 5.2h1.28l.3 5.4h-1.88z'/>"
        '</svg>")'
    ),
}
WARNING_CATEGORY_PRIORITY = {"dft": 3, "high_level": 2, "experimental": 1}
WARNING_CATEGORY_DESCRIPTIONS = {
    "dft": "DFT functional mismatch",
    "high_level": "High-level theory mismatch",
    "experimental": "Experimental reference mismatch",
}
DEFAULT_WARNING_CATEGORY = "dft"

# Labels for the fields of ``MetricEstimate`` shown in tooltips and exported to
# CSVs. Confidence intervals map (low, high) fields to the kind of interval.
UNCERTAINTY_INTERVALS = {
    ("ci_low", "ci_high"): "sampling",
    ("ci_low_ref", "ci_high_ref"): "incl. reference",
}
UNCERTAINTY_LABELS = {
    "n_eff_min": "Min. effective samples",
    "method": "Uncertainty method",
    "note": "Uncertainty note",
}
# Uncertainty fields exported to table CSVs, and the suffix of each column name
UNCERTAINTY_CSV_FIELDS = {
    **{
        field: f"95 % CI {bound} ({kind})"
        for fields, kind in UNCERTAINTY_INTERVALS.items()
        for field, bound in zip(fields, ("low", "high"), strict=True)
    },
    **UNCERTAINTY_LABELS,
}

# Tokens grouped by category keeps the classification simple.
CATEGORY_TOKENS = {
    "experimental": ("experimental",),
    "high_level": ("ccsd(t)", "mp2", "dlpno-ccsd(t)/cbs", "dmc"),
    "dft": ("pbe", "r2scan"),
}


def _categorize_benchmark_level(level: str | None) -> str | None:
    """
    Infer the warning icon category for a benchmark level.

    Parameters
    ----------
    level
        Raw benchmark level-of-theory string.

    Returns
    -------
    str | None
        Canonical category key (``"dft"``, ``"high_level"``, or
        ``"experimental"``). Returns ``DEFAULT_WARNING_CATEGORY`` when the level
        is missing or unknown.
    """
    if not level:
        return DEFAULT_WARNING_CATEGORY

    normalized = str(level).strip().lower()

    for category, tokens in CATEGORY_TOKENS.items():
        if any(token in normalized for token in tokens):
            return category

    return DEFAULT_WARNING_CATEGORY


def add_uncertainty_tooltips(
    rows: Sequence[Mapping[str, Any]],
    tooltip_rows: list[dict[str, Any]],
    uncertainties: Mapping[str, Mapping[str, Mapping[str, Any]]] | None,
    thresholds: Mapping[str, Mapping[str, Any]] | None = None,
    show_normalized: bool = False,
) -> list[dict[str, Any]]:
    """
    Add confidence intervals to the tooltips of metric cells.

    Parameters
    ----------
    rows
        Table rows currently displayed, each with an ``id`` of the model name.
    tooltip_rows
        Tooltip data for each row, updated in place.
    uncertainties
        Uncertainty information keyed by model name, then metric name.
    thresholds
        Metric thresholds, used for units. Default is `None`.
    show_normalized
        Whether normalised scores are displayed. Confidence intervals are in the
        units of the raw metrics, so are not added if `True`. Default is `False`.

    Returns
    -------
    list[dict[str, Any]]
        Updated tooltip data for each row.
    """
    if not uncertainties or show_normalized:
        return tooltip_rows
    thresholds = thresholds or {}

    for row, tooltip_row in zip(rows, tooltip_rows, strict=True):
        for metric, info in uncertainties.get(row.get("id"), {}).items():
            # Cells cleared by the element filter no longer show the saved metric
            if row.get(metric) is None:
                continue
            decimals = column_decimals([r.get(metric) for r in rows])
            unit = (thresholds.get(metric) or {}).get("unit")
            unit = f" {unit}" if unit else ""

            lines = []
            for (low, high), kind in UNCERTAINTY_INTERVALS.items():
                if low in info:
                    lines.append(
                        f"95 % CI ({kind}): [{info[low]:.{decimals}f}, "
                        f"{info[high]:.{decimals}f}]{unit}"
                    )
            for field, label in UNCERTAINTY_LABELS.items():
                if field in info:
                    value = info[field]
                    if field == "n_eff_min":
                        value = f"{value:.0f}"
                    lines.append(f"{label}: {value}")
            tooltip_row[metric] = {"type": "markdown", "value": "  \n".join(lines)}
    return tooltip_rows


def build_table_csv_frame(
    rows: Sequence[Mapping[str, Any]] | None,
    export_cols: Sequence[str],
    uncertainties: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    show_normalized: bool = False,
) -> pd.DataFrame:
    """
    Build the data frame exported when a table is downloaded as CSV.

    Each metric with uncertainties is followed by a column for each uncertainty
    field that any row has, matching the information shown in the cell tooltips.

    Parameters
    ----------
    rows
        Table rows currently displayed, each with an ``id`` of the model name.
    export_cols
        Columns to export, in order.
    uncertainties
        Uncertainty information keyed by model name, then metric name. Default is
        `None`.
    show_normalized
        Whether normalised scores are displayed. Confidence intervals are in the
        units of the raw metrics, so are not exported if `True`. Default is `False`.

    Returns
    -------
    pd.DataFrame
        Table data to export.
    """
    rows = rows or []
    frame = pd.DataFrame(list(rows)).reindex(columns=export_cols)
    if not uncertainties or show_normalized:
        return frame

    columns = {}
    for metric in export_cols:
        columns[metric] = frame[metric]
        # Cells cleared by the element filter no longer show the saved metric, so
        # their saved uncertainties no longer apply
        metric_info = [
            uncertainties.get(row.get("id"), {}).get(metric, {})
            if row.get(metric) is not None
            else {}
            for row in rows
        ]
        for field, suffix in UNCERTAINTY_CSV_FIELDS.items():
            if any(field in info for info in metric_info):
                columns[f"{metric} {suffix}"] = [
                    info.get(field) for info in metric_info
                ]
    return pd.DataFrame(columns, index=frame.index)


def build_level_of_theory_warnings(
    rows: list[dict[str, Any]] | None,
    model_theory_levels: dict[str, str | None] | None,
    metric_levels: dict[str, str | None] | None,
    model_configs: dict[str, dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Generate inline styles and tooltips for MLIP column metadata.

    Parameters
    ----------
    rows
        Table rows currently displayed in the DataTable.
    model_theory_levels
        Mapping of model name to configured level of theory.
    metric_levels
        Mapping of metric name to benchmark level of theory.
    model_configs
        Mapping of model name to stored configuration details.

    Returns
    -------
    tuple[list[dict[str, Any]], list[dict[str, Any]]]
        A tuple of (warning_styles, tooltip_rows):
        - warning_styles: List of conditional style dicts for warning icons
        - tooltip_rows: List of tooltip data dicts, one per row
    """
    if not rows:
        return [], []

    model_theory_levels = model_theory_levels or {}
    metric_levels = {
        metric: level
        for metric, level in (metric_levels or {}).items()
        if level and level != "Reference free"
    }
    model_configs = model_configs or {}

    warning_styles: list[dict[str, Any]] = []
    tooltip_rows: list[dict[str, Any]] = [{} for _ in rows]

    def _stringify(value: Any) -> str:
        """
        Return a readable string for tooltip values.

        Parameters
        ----------
        value
            Arbitrary value to stringify.

        Returns
        -------
        str
            JSON-formatted output for containers, otherwise ``str(value)``.
        """
        if isinstance(value, dict | list | tuple):
            try:
                return json.dumps(value, sort_keys=True)
            except (TypeError, ValueError):
                return str(value)
        return str(value)

    def _section(title: str, lines: list[str]) -> list[str]:
        """
        Build a markdown section with a heading and bullet lines.

        Parameters
        ----------
        title
            Section heading to display in bold.
        lines
            Sequence of line items to include beneath the heading.

        Returns
        -------
        list[str]
            Formatted lines including the heading and a trailing blank line.
        """
        cleaned = [line for line in lines if line]
        if not cleaned:
            return []
        section: list[str] = [f"**{title}**"]
        section.extend(cleaned)
        section.append("")
        return section

    def _get_model_config(mlip: str) -> tuple[dict[str, Any], str | None]:
        """
        Retrieve the stored configuration and theory level for a model.

        Parameters
        ----------
        mlip
            Model identifier used in the table.

        Returns
        -------
        tuple[dict[str, Any], str | None]
            Tuple of (config, level_of_theory) where config falls back to the
            registry entry when missing.
        """
        model_theory_level = model_theory_levels.get(mlip)
        config = model_configs.get(mlip) or {}
        if not isinstance(config, dict):
            config = {}
        if not config:
            fallback_cfg = load_model_registry_configs().get(mlip) or {}
            if isinstance(fallback_cfg, dict):
                config = fallback_cfg
        if model_theory_level is None and isinstance(config, dict):
            model_theory_level = config.get("level_of_theory")
        return config, model_theory_level

    def _build_overview_lines(
        mlip: str, config: dict[str, Any], model_theory_level: str | None
    ) -> list[str]:
        """
        Create the overview section describing model metadata.

        Parameters
        ----------
        mlip
            Model identifier to display.
        config
            Configuration mapping for the model.
        model_theory_level
            Stored level-of-theory metadata for the model.

        Returns
        -------
        list[str]
            Render-ready markdown lines describing the model overview.
        """
        level_display = (
            _stringify(model_theory_level)
            if model_theory_level not in (None, "")
            else "n/a"
        )
        overview_lines = [
            f"- **Model:** `{mlip}`",
            f"- **Level of theory:** `{level_display}`",
        ]

        for key in ("module", "class_name", "device"):
            value = config.get(key)
            if value:
                label = {"module": "Module", "class_name": "Class", "device": "Device"}[
                    key
                ]
                overview_lines.append(f"- **{label}:** `{value}`")

        kwargs = config.get("kwargs")
        kwarg_items: list[tuple[str, Any]] = []
        if isinstance(kwargs, Mapping):
            kwarg_items = [
                (key, value) for key, value in kwargs.items() if value not in (None, "")
            ]
        elif kwargs not in (None, {}):
            kwarg_items = [("value", kwargs)]

        if kwarg_items:
            overview_lines.append("- **Kwargs:**")
            for key, value in sorted(kwarg_items):
                overview_lines.append(f"  - `{key}`: `{_stringify(value)}`")
        else:
            overview_lines.append("- **Kwargs:** (none)")

        return overview_lines

    def _build_other_settings(config: dict[str, Any]) -> list[str]:
        """
        Build additional settings lines from configuration values.

        Parameters
        ----------
        config
            Model configuration dictionary.

        Returns
        -------
        list[str]
            Markdown formatted lines for non-core configuration entries.
        """
        other_keys = {
            key: value
            for key, value in config.items()
            if key
            not in {
                "module",
                "class_name",
                "device",
                "level_of_theory",
                "args",
                "kwargs",
            }
        }
        if other_keys:
            return [
                f"- `{key}`: `{_stringify(value)}`"
                for key, value in sorted(other_keys.items())
            ]
        return []

    def _find_level_mismatches(
        model_theory_level: str | None,
    ) -> tuple[list[tuple[str, str]], str | None]:
        """
        Detect benchmark metrics whose levels differ from the model metadata.

        Parameters
        ----------
        model_theory_level
            Level-of-theory configured for the model.

        Returns
        -------
        tuple[list[tuple[str, str]], str | None]
            Pair containing the mismatched metrics and the warning category
            with the highest priority.
        """
        mismatch_metrics: list[tuple[str, str]] = []
        row_warning_category = None
        row_priority = 0

        for metric_name, metric_level in metric_levels.items():
            if model_theory_level is None or model_theory_level != metric_level:
                mismatch_metrics.append((metric_name, metric_level))
                category = _categorize_benchmark_level(metric_level)
                priority = WARNING_CATEGORY_PRIORITY.get(
                    category, WARNING_CATEGORY_PRIORITY[DEFAULT_WARNING_CATEGORY]
                )
                if priority > row_priority:
                    row_priority = priority
                    row_warning_category = category

        return mismatch_metrics, row_warning_category

    def _build_alignment_lines(
        model_theory_level: str | None, mismatch_metrics: list[tuple[str, str]]
    ) -> list[str]:
        """
        Build markdown rows describing benchmark alignment status.

        Parameters
        ----------
        model_theory_level
            Stored level-of-theory metadata for the model.
        mismatch_metrics
            Sequence of (metric, level) entries that do not match the model.

        Returns
        -------
        list[str]
            Markdown formatted lines for the benchmark alignment section.
        """
        if not metric_levels:
            return []

        level_display = (
            _stringify(model_theory_level)
            if model_theory_level not in (None, "")
            else "n/a"
        )

        if mismatch_metrics:
            align_lines = [
                f"- Model level: `{level_display}`",
                "- Benchmark metrics:",
            ]
            for metric_name, metric_level in mismatch_metrics:
                level_repr = _stringify(metric_level) if metric_level else "n/a"
                category = _categorize_benchmark_level(metric_level)
                category_label = WARNING_CATEGORY_DESCRIPTIONS.get(
                    category, "Level mismatch"
                )
                align_lines.append(
                    f"  - {metric_name}: `{level_repr}` (**{category_label}**)"
                )
            return align_lines
        return [
            f"- Model level: `{level_display}`",
            "- All benchmark metrics match the model level.",
        ]

    # Process each row to build tooltips and warning styles
    for idx, row in enumerate(rows):
        mlip = row.get("MLIP")
        if not isinstance(mlip, str):
            continue

        # Get model configuration and level of theory
        config, model_theory_level = _get_model_config(mlip)

        # Build tooltip sections
        overview_lines = _build_overview_lines(mlip, config, model_theory_level)
        other_lines = _build_other_settings(config)
        mismatch_metrics, row_warning_category = _find_level_mismatches(
            model_theory_level
        )
        align_lines = _build_alignment_lines(model_theory_level, mismatch_metrics)

        # Assemble tooltip
        tooltip_sections: list[str] = []
        tooltip_sections.extend(_section("Model Overview", overview_lines))
        if other_lines:
            tooltip_sections.extend(_section("Additional Settings", other_lines))
        if align_lines:
            tooltip_sections.extend(_section("Benchmark Alignment", align_lines))

        while tooltip_sections and tooltip_sections[-1] == "":
            tooltip_sections.pop()

        tooltip_rows[idx]["MLIP"] = {
            "type": "markdown",
            "value": "\n".join(tooltip_sections),
        }

        # Add warning icon if mismatches exist
        if mismatch_metrics:
            row_id = row.get("id", mlip)
            filter_query = "{id} = " + json.dumps(str(row_id))
            icon_key = row_warning_category or DEFAULT_WARNING_CATEGORY
            icon_url = WARNING_ICON_URLS.get(
                icon_key, WARNING_ICON_URLS[DEFAULT_WARNING_CATEGORY]
            )
            warning_styles.append(
                {
                    "if": {"column_id": "MLIP", "filter_query": filter_query},
                    "backgroundImage": icon_url,
                    "backgroundRepeat": "no-repeat",
                    "backgroundPosition": "8px center",
                    "backgroundSize": "14px 14px",
                    "paddingLeft": "38px",
                }
            )

    return warning_styles, tooltip_rows


def base_column_label(column: Mapping[str, object]) -> str:
    """
    Extract the base metric label from a column definition.

    Parameters
    ----------
    column
        Dash DataTable column definition.

    Returns
    -------
    str
        Base label without unit suffix. Falls back to column ID when the name is
        unavailable.
    """
    name = column.get("name")
    if isinstance(name, str):
        return name.split(" [", 1)[0]

    column_id = column.get("id")
    if isinstance(column_id, str):
        return column_id

    raise TypeError("Column definitions must include a string 'name' or 'id' value.")


def format_metric_columns(
    columns: Sequence[Mapping[str, object]] | None,
    thresholds: Thresholds | None,
    show_normalized: bool,
) -> list[dict[str, object]] | None:
    """
    Generate updated column labels based on unit metadata and toggle state.

    Parameters
    ----------
    columns
        Current DataTable columns configuration.
    thresholds
        Normalisation thresholds keys by metric name.
    show_normalized
        Whether the table is displaying normalized (unitless) values.

    Returns
    -------
    list[dict[str, object]] | None
        Updated column definitions with unit-aware labels. Returns `None` when
        `columns` is `None`.
    """
    if columns is None:
        return None

    thresholds = thresholds or {}
    updated_columns: list[dict[str, object]] = []

    for column in columns:
        column_copy: MutableMapping[str, object] = dict(column)
        column_id = column_copy.get("id")

        if (
            not isinstance(column_id, str)
            or column_id in RESERVED_TABLE_COLUMNS
            or column_id not in thresholds
        ):
            updated_columns.append(column_copy)
            continue

        base_label = base_column_label(column)
        unit = thresholds[column_id].get("unit")

        if unit:
            if show_normalized:
                column_copy["name"] = f"{base_label} [-]"
            else:
                column_copy["name"] = f"{base_label} [{unit}]"

        updated_columns.append(column_copy)

    return updated_columns


def _swap_tooltip_unit(text: str, unit: str, replacement: str) -> str:
    """
    Replace a unit substring within tooltip text with a new label.

    Parameters
    ----------
    text
        Original tooltip text.
    unit
        Unit string to replace.
    replacement
        Replacement string (e.g. "[-]").

    Returns
    -------
    str
        Tooltip string with updated unit descriptor.
    """
    if not text or not unit:
        return text

    pattern = f" [{unit}]"
    if pattern not in text:
        return text
    return text.replace(pattern, f" [{replacement}]", 1)


def format_tooltip_headers(
    tooltip_header: dict[str, str] | None,
    thresholds: Thresholds | None,
    show_normalized: bool,
) -> dict[str, Any] | None:
    """
    Update tooltip headers to reflect unitless normalised values.

    Parameters
    ----------
    tooltip_header
        Original tooltip header mapping.
    thresholds
        Normalisation thresholds containing unit metadata.
    show_normalized
        Whether normalised values are currently displayed.

    Returns
    -------
    dict[str, str] | None
        Updated tooltip header mapping.
    """
    if tooltip_header is None:
        return None

    thresholds = thresholds or {}

    updated: dict[str, Any] = {}
    for key, entry in tooltip_header.items():
        if key in RESERVED_TABLE_COLUMNS:
            updated[key] = entry
            continue

        text_val: str | None = None

        if isinstance(entry, dict):
            raw_value = entry.get("value")
            if isinstance(raw_value, str):
                text_val = raw_value
        elif isinstance(entry, str):
            text_val = entry

        if text_val is None:
            updated[key] = entry
            continue

        unit = thresholds.get(key, {}).get("unit")
        if unit and unit not in ("", "-"):
            base_text = _swap_tooltip_unit(text_val, unit, unit)
            if show_normalized:
                text_val = base_text.replace(f"[{unit}]", "[-]", 1)
            else:
                text_val = base_text

        if isinstance(entry, dict):
            new_entry = entry.copy()
            new_entry["value"] = text_val
            updated[key] = new_entry
        else:
            updated[key] = text_val

    return updated


@lru_cache(maxsize=1)
def load_model_registry_configs() -> dict[str, Any]:
    """
    Load model configurations from the models registry YAML.

    Returns
    -------
    dict[str, Any]
        Mapping of model name to configuration dictionary.
    """
    try:
        with open(MODELS_ROOT / "models.yml", encoding="utf8") as handle:
            data = yaml.safe_load(handle) or {}
            if isinstance(data, dict):
                return data
    except FileNotFoundError:
        pass
    return {}


def normalize_test_suite_id(test_suite_id: str) -> str:
    """
    Normalize test suite identifiers.

    Parameters
    ----------
    test_suite_id
        Raw test suite identifier from app metadata.

    Returns
    -------
    str
        Normalized test suite identifier.

    Raises
    ------
    ValueError
        If ``test_suite_id`` is not a non-empty string.
    """
    if not isinstance(test_suite_id, str) or not (cleaned := test_suite_id.strip()):
        raise ValueError("Test suite identifiers must be non-empty strings.")
    return cleaned


@lru_cache(maxsize=1)
def load_test_suite_registry() -> dict[str, TestSuiteEntry]:
    """
    Load test suite badge metadata from ``test_suites.yml``.

    Returns
    -------
    dict[str, TestSuiteEntry]
        Mapping of test suite IDs to display configuration.
    """
    registry: dict[str, TestSuiteEntry] = {}
    config_path = Path(__file__).with_name("test_suites.yml")
    with config_path.open(encoding="utf8") as handle:
        loaded = yaml.safe_load(handle)

    if not isinstance(loaded, dict):
        raise ValueError("test_suites.yml must map test suite IDs to config entries.")

    for test_suite_id, raw_entry in loaded.items():
        normalized_id = normalize_test_suite_id(test_suite_id)
        if not isinstance(raw_entry, dict):
            raise ValueError(
                f"test_suites.yml entry for '{normalized_id}' must be a dictionary."
            )
        try:
            label = raw_entry["label"].strip()
            color = raw_entry["color"].strip()
            text_color = raw_entry["text_color"].strip()
        except (KeyError, AttributeError) as exc:
            raise ValueError(
                f"test_suites.yml entry for '{normalized_id}' must include string "
                "'label', 'color', and 'text_color' fields."
            ) from exc
        if not label or not color or not text_color:
            raise ValueError(
                f"test_suites.yml entry for '{normalized_id}' contains empty "
                "'label', 'color', or 'text_color' values."
            )

        entry_type = raw_entry.get("type")
        entry_type = (
            entry_type.strip()
            if isinstance(entry_type, str) and entry_type.strip()
            else "test_suite"
        )

        registry_entry: TestSuiteEntry = {
            "label": label,
            "type": entry_type,
            "color": color,
            "text_color": text_color,
        }

        url = raw_entry.get("url")
        if isinstance(url, str) and url.strip():
            registry_entry["url"] = url.strip()
        logo = raw_entry.get("logo")
        if isinstance(logo, str) and logo.strip():
            registry_entry["logo"] = logo.strip()
        icon = raw_entry.get("icon")
        if isinstance(icon, str) and icon.strip():
            registry_entry["icon"] = icon.strip()
        tooltip = raw_entry.get("tooltip")
        if isinstance(tooltip, str) and tooltip.strip():
            registry_entry["tooltip"] = tooltip.strip()
        for key in ("description", "project_url", "paper_url", "github"):
            value = raw_entry.get(key)
            if isinstance(value, str) and value.strip():
                registry_entry[key] = value.strip()

        registry[normalized_id] = registry_entry

    return registry


def get_test_suite_config(test_suite_id: str) -> TestSuiteEntry:
    """
    Resolve test suite metadata for badge and filter rendering.

    Parameters
    ----------
    test_suite_id
        Test suite identifier from benchmark app metadata.

    Returns
    -------
    TestSuiteEntry
        Style, label, and optional URL metadata for the test suite.

    Raises
    ------
    ValueError
        If ``test_suite_id`` is empty or is not present in ``test_suites.yml``.
    """
    normalized_id = normalize_test_suite_id(test_suite_id)
    registry = load_test_suite_registry()
    try:
        return deepcopy(registry[normalized_id])
    except KeyError as exc:
        known_ids = ", ".join(sorted(registry))
        raise ValueError(
            f"Unknown test suite identifier '{normalized_id}'. "
            f"Known test suite IDs: {known_ids}."
        ) from exc


def test_suite_sort_key(test_suite_id: str) -> tuple[int, str]:
    """
    Sort key ordering test suites before papers, alphabetically by label within each.

    Parameters
    ----------
    test_suite_id
        Test suite identifier from benchmark app metadata.

    Returns
    -------
    tuple[int, str]
        Group rank (0 for test suites, 1 for papers) and lowercased label.
    """
    config = get_test_suite_config(test_suite_id)
    is_paper = config.get("type") == "paper"
    return (1 if is_paper else 0, config["label"].casefold())
