"""Utility functions for building app components."""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from importlib import metadata
from pathlib import Path
import time

from dash import Input, Output, callback, html
from dash.dash_table import DataTable
from dash.dcc import Checklist, Download, Dropdown, Loading, Store
from dash.dcc import Input as DCC_Input
from dash.development.base_component import Component
from dash.html import H2, H3, Br, Button, Details, Div, Label, Span, Summary
import yaml

from ml_peg import __version__
from ml_peg.analysis.utils.utils import Thresholds, calc_table_scores, get_table_style
from ml_peg.app.utils.build_credits import build_benchmark_credit_components
from ml_peg.app.utils.model_order import order_model_rows
from ml_peg.app.utils.reference_weights import reference_weights
from ml_peg.app.utils.register_callbacks import (
    register_category_table_callbacks,
    register_download_callbacks,
    register_normalization_callbacks,
    register_summary_table_callbacks,
    register_weight_callbacks,
)
from ml_peg.app.utils.site_update import site_updated_at
from ml_peg.app.utils.speed import (
    SPEED_LEVELS,
    SPEED_ORDER,
    summarise_speeds,
)
from ml_peg.app.utils.utils import (
    HIDE_COLUMN_ID,
    HIDE_COLUMN_WIDTH,
    RESERVED_TABLE_COLUMNS,
    SCORE_TABLE_DECIMALS,
    SUMMARY_TABLE_ID,
    apply_column_decimals,
    build_level_of_theory_warnings,
    build_threshold_input_style,
    calculate_column_widths,
    get_mlip_column_width,
    get_test_suite_config,
    get_threshold_colours,
    hide_cell_conditional,
    hide_column_spec,
    hide_disabled_style,
    hide_tooltips,
    is_missing_score,
    load_model_registry_configs,
    row_has_no_results,
    weight_input_style,
)
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names
from ml_peg.utils.citations import BenchmarkCredits

# Width (px) of the docs-link column of the summary table (see build_app.py).
# kept so the weights row can be translated to align with cols
LINK_COLUMN_WIDTH = 36

# Max width of the interactive zone below a table (plots, structure viewers, ...).
# Bounds it so it does not stretch to the largest table width by default, while
# still growing with the wider content area on large monitors (kept below full
# table width so plots/WEAS viewers don't dominate).
# Coupled: --content-max in theme.css caps the whole content column at
# clamp(1400px, 92vw, 2560px) — retune the two together.
INTERACTIVE_ZONE_MAX_WIDTH = "1900px"

# Models to include as summary-table rows
MODELS = get_model_names(current_models)


def build_suite_heading(category: str) -> H2:
    """
    Build the divider and heading above a category in a test suite.

    Parameters
    ----------
    category
        Display name of the category.

    Returns
    -------
    H2
        Category heading.
    """
    return H2(
        category,
        style={
            "borderTop": "1px solid var(--mlpeg-divider)",
            "paddingTop": "24px",
            "color": "var(--mlpeg-heading)",
            "fontSize": "30px",
            "margin": "32px 0 12px",
        },
    )


def build_benchmark_card(
    name: str, layout: object, open_default: bool, action: object | None = None
) -> Div:
    """
    Build a collapsible benchmark card that lazy-mounts its body.

    The heavy benchmark body (table + plot + scoring controls) is mounted only
    when the card is expanded (injected by the ``toggle_benchmark`` callback), so
    category and test suite pages hydrate instantly instead of rendering every
    benchmark up front. Per-benchmark ``dcc.Store``s stay globally mounted, so
    the summary table and cross-benchmark callbacks keep working regardless.

    Kept here (rather than in ``build_app``) so both category and test suite pages
    can build lazy-mounted cards without a circular import.

    Parameters
    ----------
    name
        Benchmark display name; also the card's pattern-matching index.
    layout
        Precomputed benchmark layout, pre-mounted only when ``open_default``.
    open_default
        Whether the card starts expanded (used for the first card on a page).
    action
        Optional control drawn in the header beside the toggle, e.g. a remove
        button. It sits outside the toggle, since buttons cannot nest.

    Returns
    -------
    Div
        Collapsible benchmark card.
    """
    header_class = "mlpeg-bench-header"
    if open_default:
        header_class += " mlpeg-bench-header--open"
    return Div(
        [
            Button(
                [
                    Span(name, className="mlpeg-bench-title"),
                    Span(
                        className="mlpeg-bench-chevron",
                        **{"aria-hidden": "true"},
                    ),
                ],
                id={"type": "bench-toggle", "index": name},
                n_clicks=0,
                className=header_class,
                **{"aria-expanded": "true" if open_default else "false"},
            ),
            Div(
                layout if open_default else None,
                id={"type": "bench-body", "index": name},
                className="mlpeg-bench-body",
            ),
            *([action] if action is not None else []),
        ],
        className="mlpeg-bench-card"
        + (" mlpeg-bench-card--action" if action is not None else ""),
    )


def build_collapse_controls() -> Div:
    """
    Build the "Collapse all" button shown above benchmark cards.

    Shared by category and test suite pages (only one page is mounted at a time via
    the router, so the fixed button ids never collide).

    Returns
    -------
    Div
        Right-aligned row containing the collapse control.
    """
    return Div(
        [
            Button(
                "Collapse all",
                id="collapse-all-benchmarks",
                n_clicks=0,
                className="mlpeg-expand-btn",
            ),
        ],
        className="mlpeg-expand-controls",
    )


def _format_summary_column_header(column_id: str) -> str:
    """
    Format summary-table headers for more compact wrapping.

    Non-static summary columns always place ``Score`` on its own line. Longer
    multi-word titles are split across two title lines first, yielding a compact
    three-line header.

    Parameters
    ----------
    column_id
        Summary-table column identifier.

    Returns
    -------
    str
        Header label with explicit newline breaks.
    """
    if column_id in {"MLIP", "Score"} or not column_id.endswith(" Score"):
        return column_id

    title = column_id.removesuffix(" Score")
    if len(title) > 14 and " " in title:
        words = title.split()
        split_index = min(
            range(1, len(words)),
            key=lambda index: abs(
                len(" ".join(words[:index])) - len(" ".join(words[index:]))
            ),
        )
        title = "\n".join(
            [" ".join(words[:split_index]), " ".join(words[split_index:])]
        )
    return f"{title}\nScore"


def build_summary_table(
    tables: dict[str, DataTable],
    table_id: str = SUMMARY_TABLE_ID,
    description: str | None = None,
    weights: dict[str, float] | None = None,
    header_labels: dict[str, str] | None = None,
) -> DataTable:
    """
    Build summary table from a set of tables.

    Parameters
    ----------
    tables
        Dictionary of tables to be summarised.
    table_id
        ID of table being built. Default is 'summary-table'.
    description
        Description of summary table. Default is None.
    weights
        Weights for each column. Default is `None`, which sets all weights to 1.
        Columns whose table has no rows are forced to 0 regardless.
    header_labels
        Optional mapping of table key to display header text. Column ids are
        unchanged, so only the rendered header differs. Default is None.

    Returns
    -------
    DataTable
        Summary table with scores from tables being summarised.
    """
    summary_data = {}
    category_columns = []  # Track all category columns
    for category_name, table in tables.items():
        # Prepare rows for all current models
        if not summary_data:
            summary_data = {model: {} for model in MODELS}

        category_col = f"{category_name} Score"
        category_columns.append(category_col)

        table_name_map = getattr(table, "model_name_map", {}) or {}
        for row in table.data:
            # Category tables may include models not to be included
            # Table headings are of the form "[category] Score"
            # ``original_name`` refers to the original model identifier
            # (no display suffix)
            original_name = table_name_map.get(row["MLIP"], row["MLIP"])
            if original_name in summary_data:
                summary_data[original_name][category_col] = row["Score"]

    # Preserve absent benchmark results as NaN so aggregate scores remain missing.
    data = []
    for mlip in summary_data:
        # DataTable only exposes ``active_cell["row_id"]``, which the hide
        # control reads, for rows carrying an explicit "id".
        row = {"MLIP": mlip, "id": mlip}
        for category_col in category_columns:
            row[category_col] = summary_data[mlip].get(category_col, "NaN")
        data.append(row)

    # Set weight to 0 if a column scores nothing, so it does not NaN every row's
    # score. Judged on the projected rows, since a score belonging to a model
    # this summary excludes still leaves the column empty here.
    unscored_columns = {
        column
        for column in category_columns
        if all(is_missing_score(row[column]) for row in data)
    }
    if unscored_columns:
        weights = dict(weights or {})
        for column in unscored_columns:
            weights[column] = 0.0

    data = order_model_rows(calc_table_scores(data, weights=weights))

    columns_headers = ("MLIP", "Score") + tuple(key + " Score" for key in tables)

    # Map each column id to its visible header text (labels + line wrapping)
    display_headers = {}
    for column_id in columns_headers:
        header = column_id
        if (
            header not in {"MLIP", "Score"}
            and header.endswith(" Score")
            and header_labels
        ):
            key = header.removesuffix(" Score")
            if key in header_labels:
                header = header_labels[key] + " Score"
        if table_id != SUMMARY_TABLE_ID:
            display_headers[column_id] = _format_summary_column_header(header)
        elif header in {"MLIP", "Score"} or not header.endswith(" Score"):
            display_headers[column_id] = header
        else:
            display_headers[column_id] = "\n".join(
                [*header.removesuffix(" Score").split(), "Score"]
            )

    columns = [
        {"name": display_headers[header], "id": header} for header in columns_headers
    ]
    tooltip_header = {}
    for header, summarised in tables.items():
        tooltip = summarised.description
        # A table with rows but no scores has results; its contents are just
        # weighted 0, so it is not waiting on data.
        if not summarised.data:
            note = (
                "Data is still being collected for this benchmark, so it is weighted 0."
            )
        elif f"{header} Score" in unscored_columns:
            note = "Nothing here contributes to a score, so it is weighted 0."
        else:
            note = ""
        if note:
            tooltip = f"{tooltip} {note}" if tooltip else note
        tooltip_header[header + " Score"] = tooltip

    for column in columns:
        column_id = column["id"]
        if column_id != "MLIP":
            column["type"] = "numeric"
    # Every column is a 0-1 score, so all share one decimal count.
    columns = apply_column_decimals(columns, data, decimals=SCORE_TABLE_DECIMALS)

    # Pass the weights so zero-weighted columns are dimmed in the first paint,
    # rather than only once the sync callback re-styles the table on mount.
    style = get_table_style(data, weights=weights)
    registry_configs = load_model_registry_configs()
    row_models: list[str] = []
    for row in data:
        mlip = row.get("MLIP")
        if isinstance(mlip, str) and mlip not in row_models:
            row_models.append(mlip)
    model_configs = {mlip: (registry_configs.get(mlip) or {}) for mlip in row_models}
    model_levels = {
        mlip: (model_configs[mlip].get("level_of_theory")) for mlip in row_models
    }
    warning_styles, tooltip_rows = build_level_of_theory_warnings(
        data,
        model_levels,
        {},
        model_configs,
    )
    style_with_warnings = style + warning_styles

    summary_header_padding = 12 if table_id == SUMMARY_TABLE_ID else 24
    header_cell_padding = "4px" if table_id == SUMMARY_TABLE_ID else "8px"
    column_widths = {"MLIP": get_mlip_column_width(), "Score": 100}
    for column_id in columns_headers:
        if column_id in {"MLIP", "Score"}:
            continue
        longest_line = max(
            len(line) for line in display_headers[column_id].splitlines()
        )
        column_widths[column_id] = min(
            max(longest_line * 9 + summary_header_padding, 100), 150
        )

    style_cell_conditional = []
    for column_id, width in column_widths.items():
        col_width = f"{width}px"
        alignment = "left" if column_id == "MLIP" else "center"
        style_cell_conditional.append(
            {
                "if": {"column_id": column_id},
                "width": col_width,
                "minWidth": col_width,
                "maxWidth": col_width,
                "textAlign": alignment,
            }
        )

    tooltip_header["Score"] = "Weighted average of scores (higher is better)"

    # Per-model docs link, on the overall summary table only, rendered as an
    # icon just after the model name. Its styling lives in
    # ml_peg/app/data/utils/link_column.css (auto-loaded as a Dash asset);
    # NaN/level-of-theory greying is kept off for the link column.
    if table_id == SUMMARY_TABLE_ID:
        models_url = "https://ddmms.github.io/ml-peg/user_guide/models.html"
        for row in data:
            anchor = row.get("MLIP")
            row["link"] = (
                # Empty link text: the cell's icon is drawn by CSS
                # (link_column.css), because a colour-emoji glyph ignores
                # CSS color and cannot follow the theme. The title supplies
                # the accessible name, per-model so the rows are
                # distinguishable to assistive tech.
                f'[]({models_url}#{anchor} "{anchor} documentation")' if anchor else ""
            )
        columns.insert(1, {"id": "link", "name": "", "presentation": "markdown"})
        style_cell_conditional.append(
            {
                "if": {"column_id": "link"},
                "width": f"{LINK_COLUMN_WIDTH}px",
                "minWidth": f"{LINK_COLUMN_WIDTH}px",
                "maxWidth": f"{LINK_COLUMN_WIDTH}px",
                "textAlign": "left",
                "padding": "0",
                "borderLeft": "none",
            }
        )
        style_cell_conditional.append(
            {"if": {"column_id": "MLIP"}, "borderRight": "none"}
        )
        style_with_warnings = style_with_warnings + [
            {
                "if": {"column_id": "link"},
                # Theme-aware token (mirrors the sync_summary_table callback) so the
                # link cell doesn't flash white against a dark table on first paint.
                "backgroundColor": "var(--mlpeg-link-cell-bg, #ffffff)",
                "backgroundImage": "none",
            }
        ]

    # Per-row "hide model" control, leftmost. Inserted after the link column
    # above, so the pinned block is hide -> MLIP -> link.
    columns.insert(0, hide_column_spec())
    style_cell_conditional.append(hide_cell_conditional())
    style_with_warnings = style_with_warnings + hide_disabled_style()
    tooltip_rows = hide_tooltips(data, tooltip_rows)

    table = DataTable(
        data=data,
        columns=columns,
        id=table_id,
        markdown_options={"link_target": "_blank"},
        sort_action="native",
        sort_as_null=["NaN"],
        style_data_conditional=style_with_warnings,
        style_cell_conditional=style_cell_conditional,
        style_header={
            "whiteSpace": "pre-line",
            "height": "auto",
            "minHeight": "70px",
            "textAlign": "center",
            "verticalAlign": "middle",
            "lineHeight": "1.4",
            "padding": header_cell_padding,
        },
        style_header_conditional=[
            {
                "if": {"column_id": "MLIP"},
                "textAlign": "left",
            }
        ],
        tooltip_data=tooltip_rows,
        tooltip_delay=100,
        tooltip_duration=None,
        tooltip_header=tooltip_header,
        editable=False,
        fill_width=False,
    )
    table.column_widths = column_widths
    # Natural total width so table_wrapper_style can cap the shared wrapper to the
    # (non-stretching) table's own width — otherwise the width:100% weight grid
    # stretches past the fixed table and the boxes drift out of alignment. The
    # 36px link track exists only on the global summary-table (see the link column
    # inserted above and the grid's link spacer in build_weight_components).
    link_width = LINK_COLUMN_WIDTH if table_id == SUMMARY_TABLE_ID else 0
    table.total_column_width = (
        sum(w for w in column_widths.values() if w) + link_width + HIDE_COLUMN_WIDTH
    )
    table.description = description
    table.model_levels_of_theory = model_levels
    table.metric_levels_of_theory = {}
    table.model_configs = model_configs
    table.weights = weights
    return table


# How far a table may stretch past its natural column widths before it stops
# filling and instead centres in the remaining space. Keeps a few-column table
# from ballooning one column ("last column too long") while still using the width.
STRETCH_CAP_FACTOR = 1.4


def table_wrapper_style(table: object, total: int | None = None) -> dict[str, str]:
    """
    Style for the div wrapping a table (+ its controls) inside .mlpeg-table-scroll.

    Caps the wrapper width, so many-column tables fill the page while few-column
    tables stay tidy and left-aligned instead of stretching a single column too
    wide. Stretching tables (``fill_width=True``) may grow to
    ``STRETCH_CAP_FACTOR`` × natural width; fixed-width tables (``fill_width=False``,
    e.g. the summary tables) are capped at their natural width so the width:100%
    weight/threshold grid can't stretch past them. The cap lives on the shared
    wrapper so the table and its weight/threshold grids stay aligned.

    Parameters
    ----------
    table
        A DataTable carrying ``total_column_width`` (natural sum of column widths).
    total
        Natural width to use instead of the table's, e.g. when some of its
        columns are hidden.

    Returns
    -------
    dict[str, str]
        Inline style for the wrapper div.
    """
    style = {"width": "100%"}
    total = total or getattr(table, "total_column_width", None)
    if total:
        # fill_width tables stretch to fill the wrapper, so let the cap exceed
        # their natural width; fixed-width (fill_width=False) tables do not
        # stretch, so cap the wrapper at their natural width or the width:100%
        # weight grid stretches past the table and misaligns (few-column
        # category pages, e.g. Molecular Crystals).
        stretches = getattr(table, "fill_width", True)
        factor = STRETCH_CAP_FACTOR if stretches else 1.0
        width = f"{int(factor * total)}px"
        style["maxWidth"] = width
        if not stretches:
            # A fixed-width summary table must keep its natural width when the
            # viewport narrows. The outer .mlpeg-table-scroll then scrolls it;
            # shrinking this wrapper instead makes Dash remeasure and collapse a
            # horizontally scrolled table during resize.
            style["width"] = width
    return style


def grid_template_from_widths(
    widths: dict[str, int],
    column_order: list[str],
) -> str:
    """
    Compose a CSS grid template string from column widths.

    Parameters
    ----------
    widths
        Mapping of column names to pixel widths.
    column_order
        Ordered metric columns rendered after the ``MLIP`` and ``Score`` columns.

    Returns
    -------
    str
        CSS grid template using ``minmax(px, fr)`` tracks: each column stretches
        proportionally to fill the container (matching the table's proportional
        columns) but never shrinks below its pixel floor, so on narrow screens the
        grid and table scroll together in lockstep.
    """
    tracks: list[tuple[str, int]] = [
        ("MLIP", widths["MLIP"]),
        ("Score", widths["Score"]),
    ]
    tracks.extend((col, widths[col]) for col in column_order)

    # No space inside minmax() so callers can still split the template on " ".
    return " ".join(
        f"minmax({max(width, 40)}px,{max(width, 40)}fr)" for _, width in tracks
    )


def build_weight_input(
    input_id: str,
    default_value: float | None,
    show_label: bool = False,
) -> Div:
    """
    Build numeric input for a metric weight.

    Parameters
    ----------
    input_id
        ID for text box input component.
    default_value
        Default value for the text box input.
    show_label
        Whether to show the "Weight:" label (only for first column).

    Returns
    -------
    Div
        Div wrapping the input box.
    """
    wrapper_style: dict[str, str] = {
        "display": "flex",
        "justifyContent": "center",
        "alignItems": "center",
        "boxSizing": "border-box",
        "border": "1px solid transparent",
        "position": "relative",
    }
    wrapper_style.update(
        {
            "width": "100%",
            "minWidth": "0",
            "maxWidth": "100%",
            "height": "100%",
        }
    )

    children = []
    if show_label:
        children.append(
            Label(
                "Weight:",
                style={
                    "fontSize": "13px",
                    "color": "var(--mlpeg-muted)",
                    "textAlign": "right",
                    "position": "absolute",
                    "right": "calc(50% + 31px)",
                },
            )
        )

    children.append(
        DCC_Input(
            id=input_id,
            type="number",
            value=default_value,
            step=0.01,
            debounce=True,
            className="mlpeg-weight-input",
            style=weight_input_style(),
        )
    )

    return Div(children, id=f"{input_id}-cell", style=wrapper_style)


def weight_grid_template(
    table: DataTable,
    columns: list[str],
    column_widths: dict[str, int] | None = None,
) -> str:
    """
    Build the grid template lining weight inputs up with a table's columns.

    Parameters
    ----------
    table
        Table the inputs sit under, checked for hide and link columns.
    columns
        Metric columns to lay out, in table order.
    column_widths
        Optional pixel widths of the table's columns.

    Returns
    -------
    str
        CSS grid template, one track per rendered table column.
    """
    widths = calculate_column_widths(columns, column_widths)
    tracks = grid_template_from_widths(widths, columns).split(" ")

    # grid_template_from_widths covers MLIP, Score and the metrics. Reserve a
    # track for each extra column, so the weight boxes stay aligned.
    if any(col.get("id") == "link" for col in table.columns):
        tracks.insert(1, f"minmax({LINK_COLUMN_WIDTH}px,{LINK_COLUMN_WIDTH}fr)")
    if any(col.get("id") == HIDE_COLUMN_ID for col in table.columns):
        # Fixed, not minmax(px,fr): the table column is pinned, so a growable
        # track would take a share of a fill_width table's stretch that the
        # column never gets.
        tracks.insert(0, f"{HIDE_COLUMN_WIDTH}px")

    return " ".join(tracks)


def build_weight_components(
    header: str,
    table: DataTable,
    *,
    use_thresholds: bool = False,
    include_download_controls: bool = True,
    column_widths: dict[str, int] | None = None,
    thresholds: Thresholds | None = None,
    reset_id: str | None = None,
) -> Div:
    """
    Build weight sliders, text boxes and reset button.

    Parameters
    ----------
    header
        Header for above sliders.
    table
        DataTable to build weight components for.
    use_thresholds
        Whether this table also exposes normalization thresholds. When True,
        weight callbacks will reuse the raw-data store and normalization store to
        recompute Scores consistently.
    include_download_controls
        Whether to render download controls in the Score column slot.
    column_widths
        Optional mapping of table column IDs to pixel widths used to align the
        inputs with the rendered table.
    thresholds
        Threshold metadata used when ``use_thresholds`` is ``True``.
    reset_id
        Button the clientside editor resets on, instead of the visible reset
        button, for tables whose reset is handled by their own callback.
        Default is None, the visible reset button.

    Returns
    -------
    Div
        Div containing header, weight sliders, text boxes and reset button.
    """
    if use_thresholds and thresholds is None:
        raise ValueError(
            "Threshold metadata must be provided when use_thresholds=True."
        )
    # Identify metric columns (exclude reserved columns)
    columns = [
        col["id"]
        for col in table.columns
        if col.get("id") not in RESERVED_TABLE_COLUMNS
    ]

    if not columns:
        return Div()

    input_ids = [f"{table.id}-{col}" for col in columns]

    # Set default weights
    weights = table.weights if table.weights else {}
    for column in columns:
        weights.setdefault(column, 1.0)

    grid_template = weight_grid_template(table, columns, column_widths)

    def _spacer() -> Div:
        """
        Build an empty grid cell.

        Returns
        -------
        Div
            Transparent filler occupying one track.
        """
        return Div(style={"border": "1px solid transparent"})

    has_hide = any(col.get("id") == HIDE_COLUMN_ID for col in table.columns)
    has_link = any(col.get("id") == "link" for col in table.columns)
    hide_spacer = [_spacer()] if has_hide else []
    link_spacer = [_spacer()] if has_link else []

    metric_levels = getattr(table, "metric_levels_of_theory", None)
    weight_inputs = [
        build_weight_input(
            input_id=f"{input_id}-input",
            default_value=weights[column],
            show_label=(i == 0),
        )
        for i, (column, input_id) in enumerate(zip(columns, input_ids, strict=True))
    ]

    if use_thresholds:
        for control, prefix in zip(weight_inputs, input_ids, strict=True):
            control.style.update(flexDirection="column", justifyContent="flex-start")
            control.children.append(
                Span(
                    "Excluded by reference filter",
                    id=f"{prefix}-reference-note",
                    className="mlpeg-reference-note",
                    hidden=True,
                )
            )

        @callback(
            [Output(f"{prefix}-reference-note", "hidden") for prefix in input_ids],
            Input("reference-filter", "data", allow_optional=True),
        )
        def hide_reference_notes(selected):
            """
            Show exclusions independently of each metric's saved weight.

            Parameters
            ----------
            selected
                Applied reference methods.

            Returns
            -------
            list[bool]
                Whether to hide each metric's exclusion note.
            """
            mask = reference_weights(None, columns, metric_levels, selected)
            return [mask is None or mask[column] != 0 for column in columns]

    container = Div(
        [
            *hide_spacer,
            Div(
                [
                    Div(
                        header,
                        style={
                            "fontWeight": "bold",
                            "fontSize": "13px",
                            "padding": "2px 4px",
                            "color": "var(--mlpeg-heading)",
                            "whiteSpace": "nowrap",
                            "boxSizing": "border-box",
                            "border": "1px solid transparent",
                        },
                    ),
                    Button(
                        "Reset",
                        id=f"{table.id}-reset-button",
                        n_clicks=0,
                        className="mlpeg-scoring-reset",
                        style={
                            "fontSize": "11px",
                            "padding": "4px 10px",
                            "marginTop": "0px",
                            "marginLeft": "4px",
                            "backgroundColor": "transparent",
                            "color": "var(--mlpeg-accent)",
                            "border": "1px solid var(--mlpeg-accent-soft-border)",
                            "borderRadius": "6px",
                            "width": "fit-content",
                            "cursor": "pointer",
                        },
                    ),
                    Div(
                        "Press Enter or click away to apply new weights or thresholds",
                        style={
                            "fontSize": "11px",
                            "color": "var(--mlpeg-muted)",
                            "fontStyle": "normal",
                            "marginTop": "2px",
                            # Wrapped lines come out roughly equal in length.
                            "textWrap": "balance",
                        },
                    ),
                ],
                className="mlpeg-scoring-label",
                style={
                    "display": "flex",
                    "flexDirection": "column",
                    "alignItems": "flex-start",
                    "gap": "4px",
                    "boxSizing": "border-box",
                    "width": "100%",
                    "minWidth": "0",
                    "maxWidth": "100%",
                    "border": "1px solid transparent",  # #dee2e6 or transparent
                },
            ),
            *link_spacer,
            build_download_controls(table.id)
            if include_download_controls
            else Div(
                "",
                style={
                    "width": "100%",
                    "minWidth": "0",
                    "maxWidth": "100%",
                    "boxSizing": "border-box",
                    "border": "1px solid transparent",
                },
            ),
            *weight_inputs,
        ],
        id=f"{table.id}-weight-grid",
        className="mlpeg-scoring-grid",
        style={
            "display": "grid",
            "gridTemplateColumns": grid_template,
            "alignItems": "start",
            "columnGap": "0px",
            "rowGap": "4px",
            "marginTop": "-5px",
            "padding": "2px 0px",
            # Flat on the controls panel — no own background/border/radius so it
            # doesn't read as a box nested inside the panel's box.
            "backgroundColor": "transparent",
            "border": "1px solid transparent",
            "width": "100%",
            "minWidth": "0",
            "boxSizing": "border-box",
        },
    )

    layout = [container]

    model_levels = getattr(table, "model_levels_of_theory", None)
    model_configs = getattr(table, "model_configs", None)
    run_states = getattr(table, "model_run_states", None)
    uncertainties = getattr(table, "uncertainties", None)

    # Callbacks to update table scores when table weight dicts change
    if table.id == SUMMARY_TABLE_ID:
        register_summary_table_callbacks(
            initial_rows=table.data,
            model_levels=model_levels,
            metric_levels=metric_levels,
            model_configs=model_configs,
            prefix=SUMMARY_TABLE_ID,
            run_states=run_states,
        )
    elif table.id == "test-suite-summary-table":
        register_summary_table_callbacks(
            initial_rows=table.data,
            model_levels=model_levels,
            metric_levels=metric_levels,
            model_configs=model_configs,
            prefix="test-suite-summary-table",
            run_states=run_states,
        )
    elif table.id.endswith("-test-suite-summary-table"):
        register_category_table_callbacks(
            table_id=table.id,
            use_thresholds=use_thresholds,
            model_levels=model_levels,
            metric_levels=metric_levels,
            model_configs=model_configs,
            scores_store_id="test-suite-summary-table-scores-store",
            summary_suffix="-test-suite-summary-table",
            run_states=run_states,
        )
    else:
        register_category_table_callbacks(
            table_id=table.id,
            use_thresholds=use_thresholds,
            model_levels=model_levels,
            metric_levels=metric_levels,
            model_configs=model_configs,
            run_states=run_states,
            uncertainties=uncertainties,
        )

    register_weight_callbacks(
        table.id, columns, input_ids, getattr(table, "weights", None), reset_id
    )

    register_download_callbacks(table.id, uncertainties=uncertainties)

    return Div(layout)


def build_download_controls(table_id: str, *, row: bool = False) -> Div:
    """
    Build minimal table download controls.

    Parameters
    ----------
    table_id
        ID of the table to export.
    row
        When True, arrange the dropdown and button horizontally.

    Returns
    -------
    Div
        Download controls and target components.
    """
    if row:
        container_style = {
            "display": "flex",
            "flexDirection": "row",
            "alignItems": "flex-end",
            "gap": "8px",
            "flexShrink": "0",
            "marginBottom": "16px",
        }
    else:
        container_style = {
            "display": "flex",
            "flexDirection": "column",
            "alignItems": "center",
            "gap": "6px",
            "width": "100%",
            "padding": "2px 0px",
        }

    return Div(
        [
            Dropdown(
                id=f"{table_id}-download-format",
                className="download-format table-download-format",
                options=[
                    {"label": "CSV", "value": "csv"},
                    {"label": "PNG", "value": "png"},
                    {"label": "SVG", "value": "svg"},
                ],
                value="csv",
                clearable=False,
                searchable=False,
                style={
                    "width": "76px",
                    "height": "30px",
                    "fontSize": "12px",
                },
            ),
            Button(
                "Download table",
                id=f"{table_id}-download-button",
                className="download-button table-download-button",
                n_clicks=0,
                style={
                    "width": "118px",
                },
            ),
            Download(id=f"{table_id}-download"),
            Store(id=f"{table_id}-download-request", storage_type="memory"),
        ],
        style=container_style,
    )


def _progress_ring(size_class: str = "") -> Div:
    """
    Build the determinate progress ring (climbs 0→~92%, shows a live percentage).

    Reuses the startup loader's CSS ring (.mlpeg-progress-ring / -arc / -num in
    loading.css). The climb is time-based, not real backend progress — combined
    with the loaders' ``delay_show`` it only appears when an operation actually
    takes a while, giving a reassuring "percent loading" cue for slow updates.

    Parameters
    ----------
    size_class
        Extra class for sizing (e.g. ``"mlpeg-progress-ring--sm"``); empty = default.

    Returns
    -------
    Div
        The ring element (arc + centre percentage).
    """
    classes = "mlpeg-progress-ring" + (f" {size_class}" if size_class else "")
    return Div(
        [
            Div(className="mlpeg-progress-arc"),
            html.Span(className="mlpeg-progress-num"),
        ],
        className=classes,
    )


def build_page_loading_spinner() -> Div:
    """
    Build the initial page-load spinner overlay.

    Returns
    -------
    Div
        Page-wide loading overlay with a determinate percentage ring and status text.
    """
    return Div(
        [
            _progress_ring(),
            Div("Loading…", className="mlpeg-loader-text"),
        ],
        style={
            "position": "absolute",
            "top": "0",
            "right": "0",
            "bottom": "0",
            "left": "0",
            "minHeight": "420px",
            "display": "flex",
            "alignItems": "center",
            "justifyContent": "flex-start",
            "flexDirection": "column",
            "gap": "14px",
            "paddingTop": "96px",
            "boxSizing": "border-box",
            "backgroundColor": "var(--mlpeg-overlay, rgba(255, 255, 255, 0.78))",
            "zIndex": "1400",
            "pointerEvents": "auto",
        },
    )


def build_table_loading_spinner() -> Div:
    """
    Build a compact table loading spinner.

    Returns
    -------
    Div
        Table-sized loading overlay with a determinate percentage ring.
    """
    return Div(
        _progress_ring("mlpeg-progress-ring--sm"),
        className="mlpeg-table-spinner",
        style={
            "position": "absolute",
            "top": "0",
            "right": "0",
            "bottom": "0",
            "left": "0",
            "display": "flex",
            "alignItems": "center",
            "justifyContent": "center",
            "backgroundColor": "var(--mlpeg-overlay-soft, rgba(255, 255, 255, 0.65))",
            "zIndex": "1200",
            "pointerEvents": "auto",
        },
    )


def build_filter_overlay(table_id: str, child, delay_hide: int = 250) -> Loading:
    """
    Wrap a table in a filter-aware loading overlay.

    The overlay id uses the ``{"type": "filter-overlay", "index": table_id}``
    pattern so a single callback can drive every table's spinner. ``display``
    starts as ``"auto"`` (driven by ``target_components`` for weight/threshold
    and post-recompute renders); the filter-loading callback flips it to
    ``"show"`` for the duration of an "Apply" recompute, then back to ``"auto"``.

    Parameters
    ----------
    table_id
        Id of the wrapped DataTable, used for both the overlay pattern index and
        the loading target component.
    child
        Component tree to render under the overlay.
    delay_hide
        Milliseconds to keep the spinner up after loading ends. A larger value
        bridges the gaps between the several quick updates that a summary table
        receives as scores propagate, so the user sees one spinner not several.

    Returns
    -------
    Loading
        Loading wrapper scoped to the table.
    """
    return Loading(
        child,
        id={"type": "filter-overlay", "index": table_id},
        fullscreen=False,
        custom_spinner=build_table_loading_spinner(),
        parent_className="mlpeg-table-loading",
        target_components={table_id: ["data", "style_data_conditional"]},
        show_initially=False,
        # Hold off ~150ms before showing the spinner: fast re-styles (weights,
        # colours, model filter — often <150ms) then finish without ever
        # flashing a spinner, so quick edits feel instant. delay_hide bridges
        # the several quick updates a table gets as scores propagate.
        delay_show=150,
        delay_hide=delay_hide,
        overlay_style={"visibility": "visible", "opacity": 1},
        parent_style={"position": "relative", "width": "100%"},
    )


def build_loading_summary_table(table: DataTable) -> Loading:
    """
    Wrap a summary DataTable with a local loading spinner.

    Parameters
    ----------
    table
        Summary table to show as loading while Dash applies filters and updates
        its rendered data.

    Returns
    -------
    Loading
        Loading wrapper scoped to applied filter changes and table updates.
    """
    # Render a copy without models that have no scores. The sync callbacks drop
    # them too, but only after mount, so painting them first flashed a fully
    # hatched-out table. ``table.data`` itself stays complete: it seeds the
    # computed stores, which need every row (scores can flip to/from NaN).
    keep = [i for i, row in enumerate(table.data or []) if not row_has_no_results(row)]
    visible = copy(table)
    visible.data = [table.data[i] for i in keep]
    tooltips = getattr(table, "tooltip_data", None)
    if tooltips:
        # Tooltips are matched to rows by index, so filter them in step.
        visible.tooltip_data = [tooltips[i] for i in keep if i < len(tooltips)]
    # Longer delay_hide than the default: a summary table gets several quick
    # updates in a row as category scores propagate, so bridge the gaps into one
    # spinner instead of several flashes.
    return build_filter_overlay(table.id, Div(visible), delay_hide=600)


def build_plot_download_controls(graph_id: str) -> Div:
    """
    Build plot download controls for CSV, PNG, SVG, and HTML exports.

    Parameters
    ----------
    graph_id
        ID of the Plotly graph to export.

    Returns
    -------
    Div
        Download controls and target components.
    """
    return Div(
        [
            Dropdown(
                id={"type": "plot-download-format", "index": graph_id},
                className="download-format plot-download-format",
                options=[
                    {"label": "CSV", "value": "csv"},
                    {"label": "PNG", "value": "png"},
                    {"label": "SVG", "value": "svg"},
                    {"label": "HTML", "value": "html"},
                ],
                value="csv",
                clearable=False,
                searchable=False,
                style={
                    "width": "76px",
                    "height": "30px",
                    "fontSize": "12px",
                },
            ),
            Button(
                "Download plot",
                id={"type": "plot-download-button", "index": graph_id},
                className="download-button plot-download-button",
                n_clicks=0,
                style={
                    "width": "112px",
                },
            ),
            Download(id={"type": "plot-download", "index": graph_id}),
            Store(
                id={"type": "plot-download-target", "index": graph_id},
                storage_type="memory",
                data=graph_id,
            ),
        ],
        style={
            "display": "flex",
            "flexDirection": "row",
            "alignItems": "flex-end",
            "gap": "8px",
            "flexShrink": "0",
            "marginTop": "12px",
            "marginBottom": "0px",
        },
    )


def build_data_download_controls(
    control_id: str,
    *,
    formats: Sequence[tuple[str, str]] | None = None,
    button_label: str = "Download data",
) -> Div:
    """
    Build compact data download dropdown controls.

    Parameters
    ----------
    control_id
        Prefix used for the dropdown, button, and ``dcc.Download`` IDs.
    formats
        ``(label, value)`` pairs for the format dropdown. Defaults to CSV/JSON.
    button_label
        Text shown on the download button.

    Returns
    -------
    Div
        Download controls with IDs ``{control_id}-format``,
        ``{control_id}-button``, and ``{control_id}-download``.
    """
    formats = formats or (("CSV", "csv"), ("JSON", "json"))
    return Div(
        [
            Dropdown(
                id=f"{control_id}-format",
                className="download-format data-download-format",
                options=[{"label": label, "value": value} for label, value in formats],
                value=formats[0][1],
                clearable=False,
                searchable=False,
                style={
                    "width": "84px",
                    "height": "30px",
                    "fontSize": "12px",
                },
            ),
            Button(
                button_label,
                id=f"{control_id}-button",
                className="download-button data-download-button",
                n_clicks=0,
                style={
                    "width": "120px",
                },
            ),
            Download(id=f"{control_id}-download"),
            Loading(
                Div(
                    id=f"{control_id}-status",
                    style={"width": "32px", "height": "32px"},
                ),
                type="circle",
                style={
                    "display": "inline-flex",
                    "justifyContent": "center",
                    "minWidth": "32px",
                    "width": "32px",
                },
            ),
        ],
        style={
            "display": "flex",
            "flexDirection": "row",
            "alignItems": "flex-end",
            "gap": "8px",
            "flexShrink": "0",
            "marginTop": "4px",
            "marginBottom": "0px",
        },
    )


def build_faqs() -> Div:
    """
    Build FAQ section with collapsible dropdowns from YAML file.

    Returns
    -------
    Div
        Styled FAQ section with questions as dropdown titles and answers inside.
    """
    # Load FAQs from YAML file
    faqs_path = Path(__file__).parent / "faqs.yml"

    try:
        with open(faqs_path, encoding="utf8") as f:
            faqs_data = yaml.safe_load(f)
    except FileNotFoundError:
        return Div(
            "FAQs file not found",
            style={
                "color": "var(--mlpeg-bad)",
                "padding": "10px",
                "fontStyle": "italic",
            },
        )

    if not faqs_data or not isinstance(faqs_data, list):
        return Div("No FAQs available")

    # Build FAQ dropdowns
    faq_components = []

    for faq in faqs_data:
        question = faq.get("question", "")
        answer = faq.get("answer", "")
        docs_url = faq.get("docs_url")

        if not question or not answer:
            continue

        # Build answer content with optional docs link
        answer_content = [answer]
        if docs_url:
            answer_content.append(
                Div(
                    html.A(
                        "View documentation →",
                        href=docs_url,
                        target="_blank",
                        style={
                            "color": "var(--mlpeg-accent)",
                            "textDecoration": "none",
                            "fontWeight": "600",
                            "fontSize": "13px",
                        },
                    ),
                    style={"marginTop": "8px"},
                )
            )

        faq_components.append(
            Details(
                [
                    Summary(
                        question,
                        style={
                            "cursor": "pointer",
                            "fontWeight": "bold",
                            "padding": "10px",
                            "backgroundColor": "var(--mlpeg-surface-2)",
                            "border": "1px solid var(--mlpeg-border)",
                            "borderRadius": "4px",
                            "marginBottom": "8px",
                        },
                    ),
                    Div(
                        answer_content,
                        style={
                            "padding": "10px 15px",
                            "backgroundColor": "var(--mlpeg-surface)",
                            "border": "1px solid var(--mlpeg-border)",
                            "borderTop": "none",
                            "borderRadius": "0 0 4px 4px",
                            "marginTop": "-8px",
                            "marginBottom": "8px",
                        },
                    ),
                ],
                style={
                    "marginBottom": "8px",
                },
            )
        )

    return Div(
        [
            H2(
                "Frequently Asked Questions",
                style={"marginTop": "30px"},
            ),
            Div(faq_components),
        ]
    )


def build_footer() -> html.Footer:
    """
    Build shared footer with author, copyright, and repository link.

    Returns
    -------
    html.Footer
        Styled footer component rendered at the bottom of each tab.
    """
    updated_at = site_updated_at()
    copyright_first_year = "2025"
    current_year = str(time.localtime().tm_year)
    copyright_owners = metadata.metadata("ml-peg")["author"]

    copyright_year_string = (
        current_year
        if current_year == copyright_first_year
        else f"{copyright_first_year}-{current_year}"
    )
    copyright_txt = [
        f"Copyright © {copyright_year_string}, {copyright_owners} and ",
        html.A(
            "Contributors",
            href="https://ddmms.github.io/ml-peg/contributors.html",
            target="_blank",
            rel="noopener noreferrer",
        ),
        ". All rights reserved",
    ]

    return html.Footer(
        [
            Div(
                [
                    html.Span(copyright_txt, style={"fontWeight": "800"}),
                ],
                style={
                    "display": "flex",
                    "justifyContent": "center",
                    "flexWrap": "wrap",
                    "gap": "6px",
                },
            ),
            Div(
                html.A(
                    "GPL-3.0 license",
                    href="https://github.com/ddmms/ml-peg/blob/main/LICENSE",
                    target="_blank",
                ),
                style={"marginTop": "4px", "fontWeight": "800"},
            ),
            Div(
                html.A(
                    [
                        html.Img(
                            src=(
                                "https://github.githubassets.com/images/modules/logos_page/"
                                "GitHub-Mark.png"
                            ),
                            alt="GitHub",
                            width="16",
                            height="16",
                            style={
                                "marginRight": "6px",
                                "verticalAlign": "middle",
                                "display": "block",
                            },
                        ),
                        html.Span("View on GitHub"),
                    ],
                    href="https://github.com/ddmms/ml-peg",
                    target="_blank",
                    style={
                        "color": "var(--mlpeg-accent)",
                        "textDecoration": "none",
                        "fontWeight": "800",
                        "display": "inline-flex",
                        "alignItems": "center",
                    },
                ),
                style={"marginTop": "6px"},
            ),
            Div(
                [
                    html.Span(f"ML-PEG v{__version__}", id="site-version"),
                    html.Span("·", **{"aria-hidden": "true"})
                    if updated_at is not None
                    else None,
                    html.Span(
                        [
                            "Last updated: ",
                            html.Time(
                                updated_at.strftime("%d %b %Y, %H:%M UTC"),
                                dateTime=updated_at.isoformat(),
                            ),
                        ],
                        id="site-last-updated",
                        title=(
                            "Latest application build or benchmark results update "
                            "(UTC)."
                        ),
                    )
                    if updated_at is not None
                    else None,
                ],
                id="site-build-info",
                style={
                    "marginTop": "8px",
                    "color": "var(--mlpeg-muted)",
                    "display": "flex",
                    "justifyContent": "center",
                    "flexWrap": "wrap",
                    "gap": "6px",
                },
            ),
        ],
        style={
            "marginTop": "24px",
            "padding": "14px 12px",
            "color": "var(--mlpeg-heading)",
            "fontSize": "12px",
            "textAlign": "center",
            "borderTop": "1px solid var(--mlpeg-border)",
            "background": "var(--mlpeg-surface-2)",
            "borderRadius": "6px",
        },
    )


def build_test_suite_badge(test_suite_id: str) -> Component:
    """
    Build a visual test suite attribution badge.

    Parameters
    ----------
    test_suite_id
        Test suite identifier for the benchmark.

    Returns
    -------
    Component
        Styled badge, wrapped as a link when test suite docs URL is configured.
    """
    config = get_test_suite_config(test_suite_id)
    label = config["label"]
    color = config["color"]
    text_color = config["text_color"]
    logo = config.get("logo")
    icon = config.get("icon")
    tooltip = config.get("tooltip")
    url = config.get("url")

    badge_style = {
        "display": "inline-flex",
        "alignItems": "center",
        "padding": "2px 8px",
        "borderRadius": "999px",
        "fontSize": "11px",
        "fontWeight": "600",
        "letterSpacing": "0.02em",
        "textTransform": "uppercase",
        "backgroundColor": color,
        "color": text_color,
        "lineHeight": "1.8",
    }

    badge_children: list[Component] = []
    if logo:
        badge_children.append(
            html.Img(
                src=logo,
                alt=f"{label} logo",
                style={
                    "width": "14px",
                    "height": "14px",
                    "borderRadius": "50%",
                    "objectFit": "cover",
                },
            )
        )
    if icon:
        badge_children.append(html.Span(icon, **{"aria-hidden": "true"}))
    badge_children.append(html.Span(label))
    badge = html.Span(
        badge_children,
        style={
            **badge_style,
            "gap": "6px",
        },
    )
    if url:
        return html.A(
            badge,
            href=url,
            target="_blank",
            style={"textDecoration": "none"},
            title=tooltip or f"Open {label} website",
        )
    if tooltip:
        badge.title = tooltip
    return badge


def build_speed_badge(speed: str | None) -> Component | None:
    """
    Build a badge showing a benchmark's computational cost.

    Parameters
    ----------
    speed
        Speed level name, or None when the benchmark carries no speed marker.

    Returns
    -------
    Component | None
        Styled badge, or None when there is no recognised level to show.
    """
    config = SPEED_LEVELS.get(speed) if speed else None
    if config is None:
        return None

    segment_style = {
        "display": "inline-flex",
        "alignItems": "center",
        "padding": "2px 8px",
        "lineHeight": "1.8",
    }
    return html.Span(
        [
            html.Span(
                "Test speed",
                style={
                    **segment_style,
                    "backgroundColor": "var(--mlpeg-surface-3)",
                    "color": "var(--mlpeg-ink-2)",
                    "borderRadius": "999px 0 0 999px",
                },
            ),
            html.Span(
                config["label"],
                style={
                    **segment_style,
                    "backgroundColor": config["color"],
                    "color": config["text_color"],
                    "borderRadius": "0 999px 999px 0",
                },
            ),
        ],
        className="speed-badge",
        style={
            "display": "inline-flex",
            "alignItems": "stretch",
            "fontSize": "11px",
            "fontWeight": "600",
            "letterSpacing": "0.02em",
            "textTransform": "uppercase",
        },
        # Drawn by speed_badge.css rather than the native `title` attribute,
        # whose show delay browsers do not let us configure.
        **{"data-tooltip": config["tooltip"]},
    )


def build_speed_panel(
    speeds: dict[str, str | None], title_font_size: str | None = None
) -> Div:
    """
    Build a panel summarising benchmark speed classifications.

    Parameters
    ----------
    speeds
        Mapping of ``<category>/<benchmark>`` to speed level, with None for
        benchmarks carrying no speed marker.
    title_font_size
        Optional CSS font size for the panel heading. Default is None.

    Returns
    -------
    Div
        Panel listing benchmark counts and typical runtime ranges.
    """
    counts = summarise_speeds(speeds.values())

    row_heading_style = {
        "fontSize": "12px",
        "fontWeight": "600",
        "color": "var(--mlpeg-muted)",
        "padding": "6px 18px 6px 0",
        "textAlign": "left",
        "whiteSpace": "nowrap",
    }
    speed_heading_style = {
        "fontSize": "11px",
        "fontWeight": "600",
        "letterSpacing": "0.04em",
        "textTransform": "uppercase",
        "color": "var(--mlpeg-muted)",
        "padding": "6px 12px",
        "textAlign": "center",
        "whiteSpace": "nowrap",
    }
    panel_contents = Div(
        html.Table(
            [
                html.Tr(
                    [html.Th("Test speed", style=row_heading_style)]
                    + [
                        html.Th(
                            SPEED_LEVELS[level]["label"],
                            style=speed_heading_style,
                        )
                        for level in SPEED_ORDER
                    ]
                ),
                html.Tr(
                    [html.Th("Typical GPU runtime per test", style=row_heading_style)]
                    + [
                        html.Td(
                            SPEED_LEVELS[level]["runtime"],
                            style={
                                "fontSize": "12px",
                                "color": "var(--mlpeg-muted)",
                                "padding": "6px 12px",
                                "textAlign": "center",
                                "whiteSpace": "nowrap",
                            },
                        )
                        for level in SPEED_ORDER
                    ]
                ),
                html.Tr(
                    [html.Th("Number of tests", style=row_heading_style)]
                    + [
                        html.Td(
                            str(counts.get(level, 0)),
                            style={
                                "fontSize": "26px",
                                "fontWeight": "700",
                                "color": "var(--mlpeg-heading)",
                                "lineHeight": "1.1",
                                "padding": "6px 12px",
                                "textAlign": "center",
                            },
                        )
                        for level in SPEED_ORDER
                    ]
                ),
            ],
            style={"borderCollapse": "collapse"},
        ),
        style={"overflowX": "auto"},
    )

    return Div(
        [
            H2(
                "Test speeds",
                style={
                    "color": "var(--mlpeg-heading)",
                    "marginTop": "30px",
                    **({"fontSize": title_font_size} if title_font_size else {}),
                },
            ),
            Div(
                panel_contents,
                style={
                    "backgroundColor": "var(--mlpeg-surface)",
                    "border": "1px solid var(--mlpeg-border)",
                    "borderRadius": "12px",
                    "padding": "16px 20px",
                    "marginBottom": "12px",
                    "width": "fit-content",
                    # Cap at the container so narrow screens scroll the table
                    # inside the card instead of overflowing the page.
                    "maxWidth": "min(820px, 100%)",
                    "boxSizing": "border-box",
                },
            ),
        ]
    )


def build_no_results_notice() -> Div:
    """
    Build the notice shown in place of a benchmark table holding no results.

    Returns
    -------
    Div
        Notice explaining that the benchmark produced no results.
    """
    return Div(
        [
            Div(
                "No results found",
                style={
                    "fontWeight": "600",
                    "color": "var(--mlpeg-heading)",
                    "marginBottom": "4px",
                },
            ),
            Div(
                "Data is still being collected for this benchmark, so "
                "its table is hidden, and it is weighted 0.",
                style={"color": "var(--mlpeg-muted)", "fontSize": "13px"},
            ),
        ],
        style={
            "backgroundColor": "var(--mlpeg-surface)",
            "border": "1px solid var(--mlpeg-border)",
            "borderRadius": "12px",
            "padding": "16px 20px",
            "marginTop": "12px",
            "maxWidth": "min(820px, 100%)",
            "boxSizing": "border-box",
        },
    )


# Style for links embedded in a disclaimer box, so they stay legible against the
# amber background instead of using the default browser link colours.
DISCLAIMER_LINK_STYLE = {
    "color": "#8a5a00",
    "fontWeight": "600",
    "textDecoration": "underline",
}


def build_disclaimer(text: str | list[str | Component]) -> Div:
    """
    Build a highlighted disclaimer box.

    Parameters
    ----------
    text
        Body of the disclaimer, either as a string or as a list of strings and
        components, allowing inline links. The bold "Disclaimer:" label is added
        automatically, so it should not be repeated here.

    Returns
    -------
    Div
        Styled callout containing the disclaimer.
    """
    body = text if isinstance(text, list) else [text]
    return Div(
        [
            html.Span("⚠", style={"lineHeight": "1.5"}, **{"aria-hidden": "true"}),
            Div([html.Strong("Disclaimer: "), *body], style={"lineHeight": "1.5"}),
        ],
        style={
            "display": "flex",
            "alignItems": "flex-start",
            "gap": "10px",
            "backgroundColor": "#fff8e5",
            "border": "1px solid #f0d48a",
            "borderLeft": "4px solid #e0a300",
            "borderRadius": "6px",
            "padding": "10px 14px",
            "marginBottom": "8px",
            "maxWidth": "900px",
            "fontSize": "13px",
            "color": "#5c4600",
        },
    )


def build_test_layout(
    name: str,
    description: str,
    test_suite_ids: Sequence[str],
    table: DataTable,
    thresholds: Thresholds,
    extra_components: list[Component] | None = None,
    docs_url: str | None = None,
    column_widths: dict[str, int] | None = None,
    speed: str | None = None,
    credits: BenchmarkCredits | None = None,
    disclaimer: str | list[str | Component] | None = None,
) -> Div:
    """
    Build app layout for a test.

    A benchmark with no results keeps its heading, description, credits and docs
    link, but shows a notice in place of the table, controls and extra components.

    Parameters
    ----------
    name
        Name of test.
    description
        Description of test.
    test_suite_ids
        Test suite identifiers used to render attribution badges.
    table
        Dash Table with metric results. Can include a `weights` attribute to be used by
        `build_weight_components`.
    thresholds
        Normalization metadata (metric -> (good, bad, unit)) supplied via the
        analysis pipeline. Inline threshold controls are rendered automatically.
    extra_components
        List of Dash Components to include after the metrics table.
    docs_url
        URL to online documentation, linked below the benchmark credits. Default is
        None, which omits the link.
    column_widths
        Optional column-width mapping inferred from analysis output. Used to align
        threshold controls beneath the table columns when available.
    speed
        Benchmark speed level used to render a cost badge. Default is None, which
        renders no badge.
    credits
        Benchmark citations and benchmark contributors. Default is None.
    disclaimer
        Text or inline components for a highlighted disclaimer below the description.
        Default is None, in which case no box is shown.

    Returns
    -------
    Div
        Layout for test layout.
    """
    layout_contents = [
        Div(
            [
                H2(name, style={"margin": "0"}),
                *[
                    build_test_suite_badge(test_suite_id)
                    for test_suite_id in test_suite_ids
                ],
            ],
            style={
                "display": "flex",
                "alignItems": "center",
                "flexWrap": "wrap",
                "gap": "10px",
            },
        ),
    ]

    speed_badge = build_speed_badge(speed)
    if speed_badge is not None:
        layout_contents.append(Div(speed_badge, style={"margin": "8px 0 0"}))

    layout_contents.extend(
        [
            H3(description),
            *([build_disclaimer(disclaimer)] if disclaimer else []),
            build_benchmark_credit_components(
                credits,
                test_suite_ids=test_suite_ids,
                name=name,
            ),
        ]
    )

    if docs_url:
        layout_contents.append(
            html.A(
                "View documentation \u2192",
                href=docs_url,
                target="_blank",
                className="mlpeg-doc-link",
            )
        )

    # Every row is dropped by drop_empty_model_rows when no model has results, so
    # the table, its scoring controls and its plots would all render blank.
    if not table.data:
        layout_contents.append(build_no_results_notice())
        return Div(layout_contents)

    metric_columns = [
        col["id"]
        for col in table.columns
        if col.get("id") not in RESERVED_TABLE_COLUMNS
    ]

    layout_contents.append(
        Store(
            id=f"{table.id}-raw-tooltip-store",
            storage_type="session",
            data=table.tooltip_header,
        )
    )

    threshold_controls = build_threshold_inputs(
        table_columns=metric_columns,
        thresholds=thresholds,
        table_id=table.id,
        column_widths=column_widths,
    )

    # Add metric-weight controls for every benchmark table
    metric_weights = build_weight_components(
        header="Weights",
        table=table,
        use_thresholds=thresholds is not None,
        include_download_controls=False,
        column_widths=column_widths,
        thresholds=thresholds,
    )

    # Build the controls element before the table wrapper so both can go into the
    # same fit-content div. The controls use width:100% of that wrapper, which
    # equals the table width, keeping the columns aligned.
    # Open by default (review feedback: weights & thresholds should be visible at a
    # glance, not hidden behind a click). The cost is bounded because the controls
    # live inside a benchmark card body, mounted only when that card is expanded.
    controls_visual = Details(
        [
            Summary(
                [
                    Span("Adjust scoring", className="mlpeg-controls-title"),
                    Span("weights and thresholds", className="mlpeg-controls-hint"),
                ],
                className="mlpeg-controls-summary",
            ),
            Div(
                [
                    Div(threshold_controls, style={"marginBottom": "0px"}),
                    Div(metric_weights, style={"marginTop": "0"}),
                ],
                className="mlpeg-controls-panel",
            ),
        ],
        open=True,
        className="mlpeg-controls-details",
    )

    table_section = [
        build_download_controls(table.id, row=True),
        build_filter_overlay(table.id, Div(table)),
        Br(),
        controls_visual,
    ]
    layout_contents.append(
        Div(
            Div(table_section, style=table_wrapper_style(table)),
            className="mlpeg-table-scroll",
        )
    )

    if extra_components:
        # Plot + structure-viewer placeholders, stacked (figure above structure) in
        # the interactive-zone max-width (#720). Rendered raw: wrapping each in its
        # own loading overlay made the structure viewer REPLACE the plot on a point
        # click instead of appearing below it (review: struct-replaces-plot). The
        # buffer-spinner-on-slow-render polish is dropped in favour of correctness.
        layout_contents.append(
            Div(extra_components, style={"maxWidth": INTERACTIVE_ZONE_MAX_WIDTH})
        )

    return Div(layout_contents)


def build_threshold_inputs(
    table_columns: list[str],
    thresholds: Thresholds,
    table_id: str,
    column_widths: dict[str, int] | None = None,
) -> Div:
    """
    Build inline Good/Bad threshold inputs aligned to the table columns.

    Parameters
    ----------
    table_columns : list[str]
        Ordered metric column names in the table.
    thresholds : Thresholds
        Default (good, bad) threshold ranges keyed by metric column.
    table_id : str
        Identifier prefix for threshold inputs and related controls.
    column_widths : dict[str, int] or None
        Optional pixel widths used to align the grid with the table columns.

    Returns
    -------
    Div
        Container with threshold inputs and associated controls.
    """
    widths = calculate_column_widths(table_columns, column_widths)
    grid_template = grid_template_from_widths(widths, table_columns)

    # Benchmark tables lead with a "hide" column; the spacer filling this
    # track is the first cell appended below. Fixed width, matching the pinned
    # table column.
    grid_template = f"{HIDE_COLUMN_WIDTH}px {grid_template}"

    container_style = {
        "display": "grid",
        "gridTemplateColumns": grid_template,
        "alignItems": "start",
        "justifyItems": "center",
        "columnGap": "0px",
        "rowGap": "0px",
        "marginTop": "0px",
        "padding": "2px 0px",
        # Flat on the controls panel — no own background/border/radius (avoids a
        # box nested inside the panel's box).
        "backgroundColor": "transparent",
        "border": "1px solid transparent",
        "width": "100%",
        "minWidth": "0",
        "boxSizing": "border-box",
    }

    cells: list[Div] = []
    default_thresholds: Thresholds = {}
    threshold_colours = get_threshold_colours()

    def _spacer() -> Div:
        """
        Build an empty grid cell.

        Returns
        -------
        Div
            Transparent filler occupying one track.
        """
        return Div(
            "",
            style={
                "width": "100%",
                "minWidth": "0",
                "maxWidth": "100%",
                "boxSizing": "border-box",
                "border": "1px solid transparent",
            },
        )

    # Hide column.
    cells.append(_spacer())
    cells.append(
        Div(
            [
                Div(
                    "Thresholds",
                    style={
                        "fontWeight": "bold",
                        "fontSize": "13px",
                        "padding": "2px 4px",
                        "whiteSpace": "nowrap",
                        "boxSizing": "border-box",
                        "color": "var(--mlpeg-heading)",
                        "border": "1px solid transparent",
                    },
                ),
                Button(
                    "Reset",
                    id=f"{table_id}-reset-thresholds-button",
                    n_clicks=0,
                    className="mlpeg-scoring-reset",
                    style={
                        "fontSize": "11px",
                        "padding": "4px 10px",
                        "marginTop": "0px",
                        "marginLeft": "4px",
                        "backgroundColor": "transparent",
                        "color": "var(--mlpeg-accent)",
                        "border": "1px solid var(--mlpeg-accent-soft-border)",
                        "borderRadius": "6px",
                        "width": "fit-content",
                        "cursor": "pointer",
                    },
                ),
                # Toggle to view normalized metric values in the table
                Checklist(
                    id=f"{table_id}-normalized-toggle",
                    options=[{"label": "Show normalised scores", "value": "norm"}],
                    value=[],
                    style={"marginTop": "6px", "fontSize": "11px"},
                    inputStyle={"marginRight": "6px"},
                    labelStyle={"display": "inline-flex", "alignItems": "center"},
                ),
            ],
            className="mlpeg-scoring-label",
            style={
                "display": "flex",
                "flexDirection": "column",
                "alignItems": "flex-start",
                "justifyContent": "center",
                "padding": "1px 2px",
                "justifySelf": "start",
                "width": "100%",
                "minWidth": "0",
                "maxWidth": "100%",
                "boxSizing": "border-box",
                "border": "1px solid transparent",
            },
        )
    )
    # Score column.
    cells.append(_spacer())

    for metric in table_columns:
        bounds = thresholds.get(metric)
        good_val, bad_val, unit_label = bounds["good"], bounds["bad"], bounds["unit"]
        default_thresholds[metric] = {
            "good": good_val,
            "bad": bad_val,
            "unit": unit_label,
        }

        first_metric = metric == table_columns[0]

        good_children = [
            Label(
                "Good:" if first_metric else "",
                style={
                    "fontSize": "13px",
                    "color": "var(--mlpeg-muted)",
                    "textAlign": "right",
                    "position": "absolute",
                    "right": "calc(50% + 31px)",
                },
            ),
            DCC_Input(
                id=f"{table_id}-{metric}-good-threshold",
                className="mlpeg-threshold-input",
                type="number",
                value=good_val,
                step=0.0001,
                debounce=True,
                style=build_threshold_input_style(threshold_colours["good"]),
            ),
        ]
        if unit_label:
            good_children.append(
                html.Span(
                    f"[{unit_label}]",
                    style={
                        "fontSize": "11px",
                        "color": "var(--mlpeg-muted)",
                        "position": "absolute",
                        "left": "calc(50% + 28px)",
                        "top": "50%",
                        "transform": "translateY(-50%)",
                        "whiteSpace": "nowrap",
                    },
                )
            )

        bad_children = [
            Label(
                "Bad:" if first_metric else "",
                style={
                    "fontSize": "13px",
                    "color": "var(--mlpeg-muted)",
                    "textAlign": "right",
                    "position": "absolute",
                    "right": "calc(50% + 31px)",
                    "top": "50%",
                    "transform": "translateY(-50%)",
                    "whiteSpace": "nowrap",
                },
            ),
            DCC_Input(
                id=f"{table_id}-{metric}-bad-threshold",
                className="mlpeg-threshold-input",
                type="number",
                value=bad_val,
                step=0.0001,
                debounce=True,
                style=build_threshold_input_style(threshold_colours["bad"]),
            ),
        ]
        if unit_label:
            bad_children.append(
                html.Span(
                    f"[{unit_label}]",
                    style={
                        "fontSize": "11px",
                        "color": "var(--mlpeg-muted)",
                        "position": "absolute",
                        "left": "calc(50% + 28px)",
                        "top": "50%",
                        "transform": "translateY(-50%)",
                        "whiteSpace": "nowrap",
                    },
                )
            )

        cells.append(
            Div(
                [
                    Div(
                        good_children,
                        style={
                            "position": "relative",
                            "width": "100%",
                            "padding": "4px 32px",
                            "boxSizing": "border-box",
                            "display": "flex",
                            "justifyContent": "center",
                            "alignItems": "center",
                            "marginBottom": "2px",
                        },
                    ),
                    Div(
                        bad_children,
                        style={
                            "position": "relative",
                            "width": "100%",
                            "padding": "4px 32px",
                            "boxSizing": "border-box",
                            "display": "flex",
                            "justifyContent": "center",
                            "alignItems": "center",
                        },
                    ),
                ],
                style={
                    "display": "flex",
                    "flexDirection": "column",
                    "alignItems": "center",
                    "justifyContent": "center",
                    "padding": "2px 0",
                    "width": "100%",
                    "minWidth": "0",
                    "maxWidth": "100%",
                    "height": "100%",
                    "boxSizing": "border-box",
                    "border": "1px solid transparent",
                },
            )
        )

    # Register callbacks for these metrics, pass default_thresholds for reset
    register_normalization_callbacks(
        table_id,
        table_columns,
        default_thresholds,
        register_toggle=False,
    )

    return Div(
        [
            Div(
                cells,
                id=f"{table_id}-threshold-grid",
                className="mlpeg-scoring-grid",
                style=container_style,
            )
        ]
    )
