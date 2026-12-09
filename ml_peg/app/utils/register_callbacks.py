"""Register callbacks relating to interative weights."""

from __future__ import annotations

from copy import deepcopy
import json
import time
from typing import Any, Literal

import dash
from dash import (
    ALL,
    MATCH,
    ClientsideFunction,
    Dash,
    Input,
    Output,
    Patch,
    State,
    callback,
    clientside_callback,
    ctx,
    dcc,
    no_update,
)
from dash.dash_table import DataTable
from dash.exceptions import PreventUpdate

from ml_peg.analysis.utils.utils import (
    calc_metric_scores,
    calc_table_scores,
    get_table_style,
    update_score_style,
)
from ml_peg.app.utils.model_order import order_model_rows, register_model_order_reset
from ml_peg.app.utils.reference_weights import ReferenceSelection, reference_weights
from ml_peg.app.utils.utils import (
    DEFAULT_COLORMAP,
    HIDE_COLUMN_ID,
    SCORE_TABLE_DECIMALS,
    SUMMARY_TABLE_ID,
    Thresholds,
    add_uncertainty_tooltips,
    apply_column_decimals,
    build_level_of_theory_warnings,
    build_run_state_warnings,
    build_table_csv_frame,
    build_threshold_input_style,
    clean_thresholds,
    drop_empty_model_rows,
    filter_rows_by_models,
    format_metric_columns,
    format_tooltip_headers,
    get_scores,
    get_threshold_colours,
    hide_disabled_style,
    hide_tooltips,
    is_hide_cell,
    merge_tooltip_rows,
    store_data_equal,
)
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

# The implicit selection before the model filter is first touched.
MODELS = get_model_names(current_models)

THRESHOLD_INPUT_STEP = 0.0001
THRESHOLD_ROUND_DIGITS = 10

# Callbacks taking whole table stores re-upload 6-104 kB per interaction. Gzip in
# the browser (~5x on this JSON); Dash's 5,000 byte threshold skips small payloads.
COMPRESS_STORES = {"compress_payload": True}


def enforce_threshold_direction(
    *,
    edited_field: Literal["good", "bad"],
    good: float,
    bad: float,
    default_good: float,
    default_bad: float,
    min_gap: float = THRESHOLD_INPUT_STEP,
) -> tuple[float, float]:
    """
    Preserve the original good/bad threshold direction after a user edit.

    Edits are now corrected in the browser, by ``correctBounds`` in
    ``settings_editors.js``, so nothing in the app calls this. It is retained
    deliberately as the reference implementation that
    ``test_threshold_correction_matches_python`` checks the browser against:
    delete it and that test has nothing left to compare to.

    Parameters
    ----------
    edited_field
        Which threshold input the user changed.
    good
        Candidate good threshold value after the edit.
    bad
        Candidate bad threshold value after the edit.
    default_good
        Original good threshold from benchmark metadata.
    default_bad
        Original bad threshold from benchmark metadata.
    min_gap
        Minimum allowed separation between the two thresholds.

    Returns
    -------
    tuple[float, float]
        Corrected ``(good, bad)`` thresholds.
    """
    if default_good == default_bad:
        return round(good, THRESHOLD_ROUND_DIGITS), round(bad, THRESHOLD_ROUND_DIGITS)

    good_is_higher = default_good > default_bad
    if good_is_higher and good <= bad:
        if edited_field == "good":
            bad = good - min_gap
        else:
            good = bad + min_gap
    elif not good_is_higher and good >= bad:
        if edited_field == "good":
            bad = good + min_gap
        else:
            good = bad - min_gap

    return round(good, THRESHOLD_ROUND_DIGITS), round(bad, THRESHOLD_ROUND_DIGITS)


# Both summary and category registration call register_hide_model_callbacks, so
# a table reached by each would otherwise raise DuplicateCallback.
_HIDE_CALLBACKS_REGISTERED: set[str] = set()

# `active_cell` after a hide click: must change (or re-clicking the control
# never fires) but stay a hide cell, so the other consumers' `is_hide_cell`
# guards ignore the echo. Row -1 matches no rendered cell, which Dash's own
# keyboard navigation cannot resolve: data/ui/utils/hide_column_keys.js holds
# the keys until a real cell is clicked.
HIDE_CELL_CONSUMED = {
    "row": -1,
    "column": -1,
    "column_id": HIDE_COLUMN_ID,
    "row_id": None,
}


def remaining_after_hide(
    active_cell: dict[str, Any] | None,
    selected_models: list[str] | None,
) -> list[str] | None:
    """
    Work out the model selection left after a click on the hide control.

    Parameters
    ----------
    active_cell
        Clicked cell in a table.
    selected_models
        Models currently selected in the global model filter. ``None`` means the
        filter is untouched, so every model is selected.

    Returns
    -------
    list[str] | None
        Remaining models, or `None` when the click changes nothing: a click
        outside the hide column, a row with no model key, a model already
        hidden, or the last visible one — emptying the selection would blank
        every table in the app.
    """
    if not is_hide_cell(active_cell):
        return None

    # Rows carry the canonical model key as "id", so this is sort-independent,
    # unlike a positional row index.
    model = active_cell.get("row_id")
    if not model:
        return None

    current = list(selected_models) if selected_models is not None else list(MODELS)
    remaining = [name for name in current if name != model]
    if not remaining or remaining == current:
        return None
    return remaining


def register_hide_model_callbacks(table_id: str) -> None:
    """
    Register the per-row "hide model" control for one table.

    Clicking the hide column removes that row's model from
    ``selected-models-store``, the store the model filter dropdown writes, so
    the existing sync callbacks fan the change out to every table.

    Driven by ``active_cell`` rather than ``row_deletable``/``data``: a table's
    ``data`` also changes when the element filter recomputes or a model drops
    out for want of results, which a diff cannot tell from a user deletion.

    Parameters
    ----------
    table_id
        ID of the table to register the control for.
    """
    if table_id in _HIDE_CALLBACKS_REGISTERED:
        return
    _HIDE_CALLBACKS_REGISTERED.add(table_id)

    @callback(
        Output("selected-models-store", "data", allow_duplicate=True),
        Output(table_id, "active_cell", allow_duplicate=True),
        Output(table_id, "selected_cells", allow_duplicate=True),
        Input(table_id, "active_cell"),
        State("selected-models-store", "data"),
        prevent_initial_call=True,
    )
    def hide_model(
        active_cell: dict[str, Any] | None,
        selected_models: list[str] | None,
    ) -> tuple[list[str], Any, list]:
        """
        Remove the clicked row's model from the global selection.

        Parameters
        ----------
        active_cell
            Clicked cell in the table.
        selected_models
            Models currently selected in the global model filter.

        Returns
        -------
        tuple[list[str], dict[str, Any], list]
            Remaining models, ``HIDE_CELL_CONSUMED``, and an empty selection.
        """
        remaining = remaining_after_hide(active_cell, selected_models)
        if remaining is None:
            raise PreventUpdate
        # `selected_cells` draws the highlight, `active_cell` only the focus
        # ring, so both have to go.
        return remaining, dict(HIDE_CELL_CONSUMED), []


def apply_level_of_theory_warnings(
    rows: list[dict[str, Any]],
    base_style: list[dict[str, Any]],
    model_levels: dict[str, str | None] | None = None,
    metric_levels: dict[str, str | None] | None = None,
    model_configs: dict[str, Any] | None = None,
    selected_models: list[str] | None = None,
    run_states: dict[str, dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Append level-of-theory warnings and tooltip rows to existing table styles.

    Parameters
    ----------
    rows
        Table rows currently being displayed.
    base_style
        Existing conditional style rules for those rows.
    model_levels
        Mapping from model name to its level-of-theory metadata.
    metric_levels
        Mapping from metric column name to its benchmark level-of-theory metadata.
    model_configs
        Optional configuration metadata for each model.
    selected_models
        Models currently selected in the global model filter, used to decide
        whether the hide control is still available.
    run_states
        State of each model's calculations, keyed by model name. Rebuilt here
        rather than kept from the loaded table, as the tooltips are replaced
        wholesale whenever rows are rewritten.

    Returns
    -------
    tuple[list[dict[str, Any]], list[dict[str, Any]]]
        Augmented style rules and tooltip rows.
    """
    warning_styles, tooltip_rows = build_level_of_theory_warnings(
        rows, model_levels, metric_levels, model_configs
    )
    style_with_warnings = base_style + warning_styles
    tooltip_data = tooltip_rows if tooltip_rows else [{} for _ in rows]

    # Why a model has no results outlives any reweighting or filtering of the
    # table, so it is reapplied here rather than only when the table is loaded
    run_state_styles, run_state_tooltips = build_run_state_warnings(rows, run_states)
    style_with_warnings = style_with_warnings + run_state_styles
    tooltip_data = merge_tooltip_rows(tooltip_data, run_state_tooltips)

    # Every sync callback that rewrites a table's rows comes through here, so
    # the hide column's naming and dimming are applied once rather than in each.
    style_with_warnings = style_with_warnings + hide_disabled_style(selected_models)
    tooltip_data = hide_tooltips(rows, tooltip_data)
    return style_with_warnings, tooltip_data


def register_summary_table_callbacks(
    initial_rows: list[dict] | None = None,
    model_levels: dict[str, str | None] | None = None,
    metric_levels: dict[str, str | None] | None = None,
    model_configs: dict[str, Any] | None = None,
    prefix: str = SUMMARY_TABLE_ID,
    run_states: dict[str, dict[str, str]] | None = None,
) -> None:
    """
    Register callbacks to update summary table.

    Parameters
    ----------
    initial_rows
        Starting full summary rows. These are used to seed the summary-table
        cache before any callback has written updated rows to it.
    model_levels
        Mapping from model name to its level of theory badge text.
    metric_levels
        Mapping from metric column name to its level of theory badge text.
    model_configs
        Optional metadata/configuration dictionary for each model.
    prefix
        Selects which top-level summary table these callbacks update, so the same
        logic serves both the overall categories summary ("summary-table") and
        the test suites summary ("test-suite-summary-table"). It is the table's id
        and the prefix of its `-scores-store`, `-weight-store`, and
        `-computed-store`. Default is "summary-table".
    run_states
        State of each model's calculations, keyed by model name, so that why a
        model has no results survives the table being rewritten.
    """
    register_model_order_reset(prefix)
    default_rows = deepcopy(initial_rows) if initial_rows else []

    register_hide_model_callbacks(prefix)

    @callback(
        Output(f"{prefix}-computed-store", "data", allow_duplicate=True),
        Input(f"{prefix}-scores-store", "data"),
        Input(f"{prefix}-weight-store", "data"),
        State(f"{prefix}-computed-store", "data"),
        prevent_initial_call=True,
        **COMPRESS_STORES,
    )
    def update_summary_computed_store(
        stored_scores: dict[str, dict[str, float]] | None,
        stored_weights: dict[str, float],
        computed_store: list[dict] | None,
    ) -> list[dict]:
        """
        Update cached summary rows when category scores or summary weights change.

        Parameters
        ----------
        stored_scores
            Latest category-summary scores, grouped by category column.
        stored_weights
            Current weights applied to the overall summary table.
        computed_store
            Cached full summary rows. When available, these are updated and
            reused as the source of truth.

        Returns
        -------
        list[dict]
            Updated unfiltered rows written back to the cached summary store.
        """
        source_data = deepcopy(computed_store or default_rows)
        if not source_data:
            raise PreventUpdate

        # Update table from stored scores
        if stored_scores:
            for row in source_data:
                for tab, values in stored_scores.items():
                    if row["MLIP"] in values:
                        row[tab] = values[row["MLIP"]]

        updated_rows, _ = update_score_style(source_data, stored_weights)
        return updated_rows

    @callback(
        Output(prefix, "data", allow_duplicate=True),
        Output(prefix, "style_data_conditional", allow_duplicate=True),
        Output(prefix, "tooltip_data", allow_duplicate=True),
        Input("selected-models-store", "data"),
        Input(f"{prefix}-computed-store", "data"),
        Input("cmap-store", "data"),
        State(f"{prefix}-weight-store", "data"),
        Input("model-order-store", "data", allow_optional=True),
        prevent_initial_call="initial_duplicate",
        optional=True,
        **COMPRESS_STORES,
    )
    def sync_summary_table(
        selected_models: list[str] | None,
        computed_store: list[dict] | None,
        cmap_name: str | None,
        stored_weights: dict[str, float] | None,
        model_order: dict | None = None,
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """
        Sync the visible summary table from cached unfiltered rows.

        Parameters
        ----------
        selected_models
            Models currently selected in the global model filter.
        computed_store
            Cached full summary rows for the overall summary table.
        cmap_name
            Matplotlib colormap name from the cmap store.
        stored_weights
            Current column weights, used to dim any zero-weight column.
        model_order
            Global alphabetical/random ordering mode and stable random seed.

        Returns
        -------
        tuple[list[dict], list[dict], list[dict]]
            Filtered rows, style rules, and tooltip rows for the visible table.
        """
        if not computed_store:
            raise PreventUpdate

        visible_rows = drop_empty_model_rows(computed_store)
        filtered_rows = order_model_rows(
            filter_rows_by_models(visible_rows, selected_models), model_order
        )
        base_style = (
            get_table_style(
                filtered_rows,
                cmap_name=cmap_name or DEFAULT_COLORMAP,
                weights=stored_weights,
                score_rows=visible_rows,
            )
            if filtered_rows
            else []
        )
        style_with_warnings, tooltip_data = apply_level_of_theory_warnings(
            filtered_rows,
            base_style,
            model_levels=model_levels,
            metric_levels=metric_levels,
            model_configs=model_configs,
            selected_models=selected_models,
            run_states=run_states,
        )
        # Keep the model-link column on the plain surface (theme-aware), even
        # on greyed no-data rows.
        style_with_warnings = style_with_warnings + [
            {
                "if": {"column_id": "link"},
                "backgroundColor": "var(--mlpeg-link-cell-bg, #ffffff)",
                "backgroundImage": "none",
            }
        ]
        return filtered_rows, style_with_warnings, tooltip_data


def register_category_table_callbacks(
    table_id: str,
    use_thresholds: bool = False,
    model_levels: dict[str, str | None] | None = None,
    metric_levels: dict[str, str | None] | None = None,
    model_configs: dict[str, Any] | None = None,
    uncertainties: dict[str, Any] | None = None,
    scores_store_id: str = "summary-table-scores-store",
    summary_suffix: str = "-summary-table",
    run_states: dict[str, dict[str, str]] | None = None,
) -> None:
    """
    Register callback to update table scores when stored values change.

    Parameters
    ----------
    table_id
        ID for table to update.
    use_thresholds
        If `True`, also watch the per-metric normalization store and recompute
        scores using the configured thresholds. This should only be used for benchmark
        tables.
    model_levels
        Mapping of model name -> level of theory metadata.
    metric_levels
        Mapping of metric name -> level of theory metadata.
    model_configs
        Optional configuration metadata for each model.
    uncertainties
        Optional metric uncertainties, keyed by model name then metric name.
    scores_store_id
        ID of the global scores store this summary table writes into. Default is
        "summary-table-scores-store" (the overall summary's inputs).
    summary_suffix
        Only a table whose id ends with this suffix writes to the scores store
        (the summary tables, not the benchmark tables this is also registered
        for). The suffix is stripped from the id to derive the score column key.
        Default is "-summary-table".
    run_states
        State of each model's calculations, keyed by model name, so that why a
        model has no results survives the table being rewritten.
    """
    register_model_order_reset(table_id)
    register_hide_model_callbacks(table_id)

    @callback(
        Output(table_id, "data", allow_duplicate=True),
        Output(table_id, "style_data_conditional", allow_duplicate=True),
        Output(table_id, "tooltip_data", allow_duplicate=True),
        Input(f"{table_id}-raw-data-store", "data"),
        State(f"{table_id}-computed-store", "data"),
        State(f"{table_id}-weight-store", "data"),
        State(f"{table_id}-thresholds-store", "data"),
        State(f"{table_id}-normalized-toggle", "value"),
        State("selected-models-store", "data"),
        State("cmap-store", "data"),
        State(f"{table_id}-raw-tooltip-store", "data"),
        State(table_id, "columns"),
        State("model-order-store", "data", allow_optional=True),
        State("reference-filter", "data", allow_optional=True),
        prevent_initial_call=True,
        optional=True,
        **COMPRESS_STORES,
    )
    def update_table_from_store(
        stored_raw_data: list[dict] | None,
        stored_computed_data: list[dict] | None,
        weights: dict[str, float] | None,
        thresholds: dict | None,
        toggle_value: list[str] | None,
        selected_models: list[str] | None,
        cmap_name: str | None,
        raw_tooltips: dict[str, str] | None,
        current_columns: list[dict] | None,
        model_order: dict | None = None,
        references: ReferenceSelection = None,
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """
        Update visible table from cached data when the raw data store changes.

        Parameters
        ----------
        stored_raw_data
            Stored raw table data.
        stored_computed_data
            Stored computed table data.
        weights
            Stored weights for the table.
        thresholds
            Stored thresholds for the table.
        toggle_value
            Value of toggle to show normalised values.
        selected_models
            List of model names currently selected in the model filter.
        cmap_name
            Colourmap name from the cmap store.
        raw_tooltips
            Stored raw tooltip text for the table.
        current_columns
            Current table columns.
        model_order
            Global alphabetical/random ordering mode and stable random seed.
        references
            Reference groups selected for scoring.

        Returns
        -------
        tuple[list[dict], list[dict], list[dict]]
            Updated rows, styles and aligned tooltips for the visible table.
        """
        if use_thresholds:
            weights = reference_weights(
                weights,
                (column["id"] for column in current_columns or []),
                metric_levels,
                references,
            )
        display_rows = get_scores(
            stored_raw_data, stored_computed_data, thresholds, toggle_value
        )
        scored_rows = calc_metric_scores(stored_raw_data, thresholds=thresholds)
        filtered_rows = order_model_rows(
            filter_rows_by_models(display_rows, selected_models), model_order
        )
        filtered_scores = order_model_rows(
            filter_rows_by_models(scored_rows, selected_models), model_order
        )
        style = (
            get_table_style(
                filtered_rows,
                scored_data=filtered_scores,
                cmap_name=cmap_name or DEFAULT_COLORMAP,
                weights=weights,
                score_rows=display_rows,
            )
            if filtered_rows
            else []
        )
        style, tooltip_data = apply_level_of_theory_warnings(
            filtered_rows,
            style,
            model_levels=model_levels,
            metric_levels=metric_levels,
            model_configs=model_configs,
            selected_models=selected_models,
            run_states=run_states,
        )
        tooltip_data = add_uncertainty_tooltips(
            filtered_rows,
            tooltip_data,
            uncertainties,
            thresholds,
            show_normalized=bool(toggle_value) and toggle_value[0] == "norm",
        )
        return filtered_rows, style, tooltip_data

    # Benchmark tables
    if use_thresholds:

        @callback(
            Output(table_id, "data", allow_duplicate=True),
            Output(table_id, "style_data_conditional", allow_duplicate=True),
            Output(table_id, "tooltip_data", allow_duplicate=True),
            Output(table_id, "columns", allow_duplicate=True),
            Output(table_id, "tooltip_header", allow_duplicate=True),
            Output(f"{table_id}-computed-store", "data", allow_duplicate=True),
            Output(f"{table_id}-raw-data-store", "data", allow_duplicate=True),
            Input(f"{table_id}-weight-store", "data"),
            Input(f"{table_id}-thresholds-store", "data"),
            Input(f"{table_id}-normalized-toggle", "value"),
            Input("selected-models-store", "data"),
            Input("cmap-store", "data"),
            State(f"{table_id}-raw-data-store", "data"),
            State(f"{table_id}-computed-store", "data"),
            State(f"{table_id}-raw-tooltip-store", "data"),
            State(table_id, "columns"),
            Input("model-order-store", "data", allow_optional=True),
            State("reference-filter", "data", allow_optional=True),
            # "initial_duplicate" (not True): a benchmark table re-mounted on
            # navigation must re-derive its scores from the persisted weight/
            # threshold stores, otherwise it shows the build-time default and a
            # user's edits appear to reset when they return to the page (review:
            # weight-persistence race). The cost is a redundant initial recompute
            # per off-screen benchmark — accepted as the original, correct value.
            prevent_initial_call="initial_duplicate",
            optional=True,
            **COMPRESS_STORES,
        )
        def update_benchmark_table_scores(
            stored_weights: dict[str, float] | None,
            stored_threshold: dict | None,
            toggle_value: list[str] | None,
            selected_models: list[str] | None,
            cmap_name: str | None,
            stored_raw_data: list[dict] | None,
            stored_computed_data: list[dict] | None,
            raw_tooltips: dict[str, str] | None,
            current_columns: list[dict] | None,
            model_order: dict | None = None,
            references: ReferenceSelection = None,
        ) -> tuple[
            list[dict],
            list[dict],
            list[dict],
            list[dict],
            dict[str, str] | None,
            list[dict],
            list[dict],
        ]:
            """
            Update table when stored weights/threshold change, or page is changed.

            Parameters
            ----------
            stored_weights
                Stored weights dictionary for table metrics.
            stored_threshold
                Stored thresholds dictionary for table metric thresholds.
            toggle_value
                Value of toggle to show normalised values.
            selected_models
                List of model names currently selected in the model filter.
            stored_raw_data
                Table data.
            stored_computed_data
                Latest table rows emitted by the table.
            model_order
                Global alphabetical/random ordering mode and stable random seed.
            references
                Reference groups selected for scoring.
            """
            if not stored_raw_data or current_columns is None:
                raise PreventUpdate

            thresholds = clean_thresholds(stored_threshold)
            stored_weights = reference_weights(
                stored_weights,
                (column["id"] for column in current_columns),
                metric_levels,
                references,
            )
            show_normalized = bool(toggle_value) and toggle_value[0] == "norm"
            trigger_id = ctx.triggered_id

            # Page changes and toggle flips reuse the cached scored rows rather than
            # recalculating scores, we only re-score when weights/thresholds change.
            if (
                trigger_id in (f"{table_id}-normalized-toggle", "cmap-store")
                and stored_computed_data
            ):
                # Colour/normalise flips don't change scores, but the computed-store
                # is only warmed to calc_metric_scores(raw, thresholds) by the
                # weights/thresholds branch below, which does not fire on the very
                # first paint (initial_duplicate) — so before the user's first weight
                # edit the store still holds the raw baked rows. Recompute the scores
                # here so colouring and the normalised view are correct on the very
                # first colour/toggle flip (get_table_style colouring stays memoized).
                scored_rows = calc_metric_scores(stored_raw_data, thresholds=thresholds)
                display_rows = get_scores(
                    stored_raw_data, scored_rows, thresholds, toggle_value
                )
                filtered_rows = order_model_rows(
                    filter_rows_by_models(display_rows, selected_models), model_order
                )
                filtered_scores = order_model_rows(
                    filter_rows_by_models(scored_rows, selected_models), model_order
                )
                style = (
                    get_table_style(
                        filtered_rows,
                        scored_data=filtered_scores,
                        cmap_name=cmap_name or DEFAULT_COLORMAP,
                        weights=stored_weights,
                        score_rows=display_rows,
                    )
                    if filtered_rows
                    else []
                )
                style, tooltip_data = apply_level_of_theory_warnings(
                    filtered_rows,
                    style,
                    model_levels=model_levels,
                    metric_levels=metric_levels,
                    model_configs=model_configs,
                    selected_models=selected_models,
                    run_states=run_states,
                )
                tooltip_data = add_uncertainty_tooltips(
                    filtered_rows,
                    tooltip_data,
                    uncertainties,
                    thresholds,
                    show_normalized=show_normalized,
                )
                columns = apply_column_decimals(
                    format_metric_columns(current_columns, thresholds, show_normalized),
                    filtered_rows,
                    decimals=SCORE_TABLE_DECIMALS if show_normalized else None,
                )
                tooltips = format_tooltip_headers(
                    raw_tooltips, thresholds, show_normalized
                )
                return (
                    filtered_rows,
                    style,
                    tooltip_data,
                    columns,
                    tooltips,
                    stored_computed_data,
                    stored_raw_data,
                )

            # Update overall table score for new weights and thresholds
            metrics_data = calc_table_scores(
                stored_raw_data, stored_weights, thresholds
            )
            # Update stored scores per metric
            scored_rows = calc_metric_scores(stored_raw_data, thresholds)
            # Select between unitful and unitless data
            display_rows = get_scores(
                metrics_data, scored_rows, thresholds, toggle_value
            )
            filtered_rows = order_model_rows(
                filter_rows_by_models(display_rows, selected_models), model_order
            )
            filtered_scores = order_model_rows(
                filter_rows_by_models(scored_rows, selected_models), model_order
            )
            style = (
                get_table_style(
                    filtered_rows,
                    scored_data=filtered_scores,
                    cmap_name=cmap_name or DEFAULT_COLORMAP,
                    weights=stored_weights,
                    score_rows=display_rows,
                )
                if filtered_rows
                else []
            )
            style, tooltip_data = apply_level_of_theory_warnings(
                filtered_rows,
                style,
                model_levels=model_levels,
                metric_levels=metric_levels,
                model_configs=model_configs,
                selected_models=selected_models,
                run_states=run_states,
            )
            tooltip_data = add_uncertainty_tooltips(
                filtered_rows,
                tooltip_data,
                uncertainties,
                thresholds,
                show_normalized=show_normalized,
            )
            columns = apply_column_decimals(
                format_metric_columns(current_columns, thresholds, show_normalized),
                filtered_rows,
                decimals=SCORE_TABLE_DECIMALS if show_normalized else None,
            )
            tooltips = format_tooltip_headers(raw_tooltips, thresholds, show_normalized)

            return (
                filtered_rows,
                style,
                tooltip_data,
                columns,
                tooltips,
                scored_rows,
                metrics_data,
            )

    else:
        # Group scores have one writer: register_benchmark_to_group_callback.
        # A second weight-only writer could restore stale benchmark rows when
        # its response arrives after a newer benchmark score.
        @callback(
            Output(table_id, "data", allow_duplicate=True),
            Output(table_id, "style_data_conditional", allow_duplicate=True),
            Output(table_id, "tooltip_data", allow_duplicate=True),
            Input(f"{table_id}-computed-store", "data"),
            Input("selected-models-store", "data"),
            Input("cmap-store", "data"),
            Input(f"{table_id}-weight-store", "data"),
            # Tables whose columns change at runtime (custom suites) only drop
            # rows empty across the columns they show.
            Input(table_id, "columns"),
            Input("model-order-store", "data", allow_optional=True),
            # "initial_duplicate": re-sync the rendered table from its computed
            # store on re-mount so edits persist across navigation.
            prevent_initial_call="initial_duplicate",
            optional=True,
        )
        def sync_table_from_computed_store(
            computed_store: list[dict] | None,
            selected_models: list[str] | None,
            cmap_name: str | None,
            stored_weights: dict[str, float] | None,
            columns: list[dict] | None,
            model_order: dict | None = None,
        ) -> tuple[list[dict], list[dict], list[dict]]:
            """
            Sync the visible category table from its cached unfiltered rows.

            Parameters
            ----------
            computed_store
                Cached unfiltered rows for the category summary.
            selected_models
                Currently selected model names.
            cmap_name
                Selected colour scale.
            stored_weights
                Current weights, including zero-weight column styling.
            columns
                Columns the table displays.
            model_order
                Global alphabetical/random ordering mode and stable random seed.

            Returns
            -------
            tuple[list[dict], list[dict], list[dict]]
                Filtered rows, style rules, and tooltip rows for the visible table.
            """
            if not computed_store:
                raise PreventUpdate

            filtered_rows = drop_empty_model_rows(
                order_model_rows(
                    filter_rows_by_models(computed_store, selected_models), model_order
                ),
                {column["id"] for column in columns} if columns else None,
            )
            style = (
                get_table_style(
                    filtered_rows,
                    cmap_name=cmap_name or DEFAULT_COLORMAP,
                    weights=stored_weights,
                    score_rows=computed_store,
                )
                if filtered_rows
                else []
            )
            style, tooltip_data = apply_level_of_theory_warnings(
                filtered_rows,
                style,
                model_levels=model_levels,
                metric_levels=metric_levels,
                model_configs=model_configs,
                selected_models=selected_models,
                run_states=run_states,
            )
            return filtered_rows, style, tooltip_data

    # Only summary tables write to the global scores store
    if table_id.endswith(summary_suffix):

        @callback(
            Output(scores_store_id, "data", allow_duplicate=True),
            Input(f"{table_id}-computed-store", "data"),
            State(scores_store_id, "data"),
            prevent_initial_call="initial_duplicate",
            **COMPRESS_STORES,
        )
        def update_scores_store(
            computed_rows: list[dict] | None,
            scores_data: dict[str, dict[str, float]],
        ) -> dict[str, dict[str, float]]:
            """
            Update stored scores values when weights update.

            Parameters
            ----------
            computed_rows
                Cached full rows for the category summary table.
            scores_data
                Stored overall-summary inputs, keyed by category score column.

            Returns
            -------
            dict[str, dict[str, float]]
                Updated summary-score mapping.
            """
            if not computed_rows:
                raise PreventUpdate

            # Summary table IDs are of form "[key]{summary_suffix}"
            category_key = table_id.removesuffix(summary_suffix) + " Score"

            new_scores = {
                row["MLIP"]: row["Score"] for row in computed_rows if row.get("MLIP")
            }
            current_scores = (scores_data or {}).get(category_key)

            if current_scores == new_scores:
                return no_update

            patch = Patch()
            patch[category_key] = new_scores

            return patch


def register_benchmark_to_group_callback(
    all_tables: dict[str, dict[str, DataTable]],
    group_to_id: dict[str, str],
    table_id_suffix: str = "-summary-table",
) -> None:
    """
    Propagate benchmark Scores into each group's summary table columns.

    Parameters
    ----------
    all_tables
        Benchmark tables grouped by group key (category title or test suite id).
    group_to_id
        Mapping of group key to the id-prefix used in its summary table id.
    table_id_suffix
        Suffix appended to the id-prefix to form the summary table id. Default is
        "-summary-table".
    """
    all_info: dict[str, dict[str, dict]] = {}
    for group, tables in all_tables.items():
        all_info[group] = {}
        for test_name, benchmark_table in tables.items():
            all_info[group][test_name] = {
                "benchmark_table_id": benchmark_table.id,
                "benchmark_column": test_name + " Score",
                "model_name_map": getattr(benchmark_table, "model_name_map", {}),
            }

    # De-duplicate benchmark computed-store Inputs (a benchmark may be in >1 group)
    # For test suites, a benchmark can be tagged with several test suites, and Dash
    # errors if the same Input appears twice in one callback, so list each once.
    benchmark_ids: list[str] = []
    seen: set[str] = set()
    for _group, group_info in sorted(all_info.items()):
        for _test, info in sorted(group_info.items()):
            bid = info["benchmark_table_id"]
            if bid not in seen:
                seen.add(bid)
                benchmark_ids.append(bid)

    outputs = []
    state_inputs = []
    for group, _group_info in sorted(all_info.items()):
        group_table_id = f"{group_to_id[group]}{table_id_suffix}"
        outputs.append(
            Output(f"{group_table_id}-computed-store", "data", allow_duplicate=True)
        )
        state_inputs.append(Input(f"{group_table_id}-weight-store", "data"))
        state_inputs.append(State(f"{group_table_id}-computed-store", "data"))

    benchmark_inputs = [Input(f"{bid}-computed-store", "data") for bid in benchmark_ids]

    @callback(
        outputs,
        state_inputs + benchmark_inputs,
        prevent_initial_call=True,
        **COMPRESS_STORES,
    )
    def update_group_from_benchmark(*args) -> list:
        """
        Update cached group summary rows from all benchmarks' cached scores.

        Parameters
        ----------
        *args
            Per-group weight Inputs and computed-store States followed by the
            de-duplicated benchmark computed-store Inputs.

        Returns
        -------
        list
            Refreshed cached rows (or ``no_update``) for each group summary table.
        """
        n_state = len(state_inputs)
        states = list(args[:n_state])
        benchmark_vals = args[n_state:]
        bench_by_id = dict(zip(benchmark_ids, benchmark_vals, strict=True))

        state_iter = iter(states)
        patched_outputs = []

        for _group, group_info in sorted(all_info.items()):
            group_weights = next(state_iter)
            current_rows = next(state_iter)

            # A group whose computed-store is empty/None (e.g. cleared session
            # state) has nothing to propagate into — skip it rather than iterate
            # None (TypeError) or strict-zip a length mismatch below.
            if not current_rows:
                patched_outputs.append(no_update)
                continue

            updated_rows = [row.copy() for row in current_rows]
            updated_by_mlip = {row["MLIP"]: row for row in updated_rows}
            benchmark_changed = False

            for _test, info in sorted(group_info.items()):
                benchmark_rows = bench_by_id.get(info["benchmark_table_id"])
                if not benchmark_rows:
                    continue

                name_map = info["model_name_map"]
                benchmark_column = info["benchmark_column"]
                scored = set()

                for row in benchmark_rows:
                    display_name = row.get("MLIP")
                    original_name = name_map.get(display_name, display_name)
                    if original_name not in updated_by_mlip:
                        continue

                    scored.add(original_name)
                    new_score = row.get("Score")
                    target_row = updated_by_mlip[original_name]

                    if target_row.get(benchmark_column) != new_score:
                        target_row[benchmark_column] = new_score
                        benchmark_changed = True

                # A partially filtered benchmark can list a model it usually
                # hides, so a dropped row takes its score with it. Reset to the
                # "NaN" of a benchmark holding no row, not the None of a filtered
                # one; only numeric scores came from a row that has since gone
                for model, target_row in updated_by_mlip.items():
                    if model in scored:
                        continue
                    if isinstance(target_row.get(benchmark_column), (int, float)):
                        target_row[benchmark_column] = "NaN"
                        benchmark_changed = True

            weight_id = f"{group_to_id[_group]}{table_id_suffix}-weight-store"
            weights_changed = f"{weight_id}.data" in ctx.triggered_prop_ids
            if not benchmark_changed and not weights_changed:
                patched_outputs.append(no_update)
                continue

            # Recompute overall group scores
            rescored_rows, _ = update_score_style(updated_rows, group_weights)

            patch = Patch()
            score_changed = False

            for idx, (old_row, new_row) in enumerate(
                zip(current_rows, rescored_rows, strict=True)
            ):
                # Patch benchmark columns
                for key, value in new_row.items():
                    if key in {"MLIP", "Score"}:
                        continue

                    if old_row.get(key) != value:
                        patch[idx][key] = value
                        score_changed = True

                # Patch overall score
                if old_row.get("Score") != new_row.get("Score"):
                    patch[idx]["Score"] = new_row.get("Score")
                    score_changed = True

            if score_changed:
                patched_outputs.append(patch)
            else:
                patched_outputs.append(no_update)

        return patched_outputs


def register_weight_callbacks(
    table_id: str,
    columns: list[str],
    input_ids: list[str],
    default_weights: dict[str, float] | None = None,
    reset_id: str | None = None,
) -> None:
    """
    Register a local editor for a group of weight controls that mount together.

    Parameters
    ----------
    table_id
        Table owning the shared weight store.
    columns
        Weight keys in the same order as the controls.
    input_ids
        Control prefixes without the ``-input`` suffix. Global and page controls
        form separate groups because they mount independently.
    default_weights
        Weights restored by reset. Unspecified weights default to one.
    reset_id
        Alternative reset button mounted with this group of controls.
    """
    if not columns:
        return
    config = {
        "columns": columns,
        "inputs": [f"{prefix}-input" for prefix in input_ids],
        "defaults": default_weights or {},
        "reset": reset_id or f"{table_id}-reset-button",
    }
    clientside_callback(
        f"""function(stored, ...values) {{
            return window.dash_clientside.settingsEditors.weights(
                {json.dumps(config)}, stored, ...values);
        }}""",
        [
            Output(f"{table_id}-weight-store", "data", allow_duplicate=True),
            *[Output(control, "value") for control in config["inputs"]],
        ],
        Input(f"{table_id}-weight-store", "data"),
        [Input(control, "value") for control in config["inputs"]],
        Input(config["reset"], "n_clicks"),
        [
            State(control, prop)
            for control in config["inputs"]
            for prop in ("n_submit", "n_blur")
        ],
        # No optional=True: clientside_callback drops it (it forwards only
        # `hidden` to insert_callback), so it would read as a guarantee that is
        # not there. These controls mount per page, and the apps' own
        # suppress_callback_exceptions=True is what keeps that from erroring.
        prevent_initial_call="initial_duplicate",
    )


def register_normalization_callbacks(
    table_id: str,
    metrics: list[str],
    default_thresholds: Thresholds,
    register_toggle: bool = True,
) -> None:
    """
    Register callbacks for normalization threshold controls.

    Parameters
    ----------
    table_id
        ID for table to update.
    metrics
        List of metric names that have normalization thresholds.
    default_thresholds
        Default threshold mapping used for resets.
    register_toggle
        Whether to register the raw/normalized display toggle callback. Default is
        `True`.
    """
    cleaned_defaults = clean_thresholds(default_thresholds)

    if metrics:
        config = {
            "metrics": metrics,
            "inputs": [
                f"{table_id}-{metric}-{field}-threshold"
                for metric in metrics
                for field in ("good", "bad")
            ],
            "defaults": cleaned_defaults,
            "reset": f"{table_id}-reset-thresholds-button",
            "step": THRESHOLD_INPUT_STEP,
            "digits": THRESHOLD_ROUND_DIGITS,
        }
        clientside_callback(
            f"""function(stored, ...values) {{
                return window.dash_clientside.settingsEditors.thresholds(
                    {json.dumps(config)}, stored, ...values);
            }}""",
            [
                Output(f"{table_id}-thresholds-store", "data", allow_duplicate=True),
                *[Output(control, "value") for control in config["inputs"]],
            ],
            Input(f"{table_id}-thresholds-store", "data"),
            [Input(control, "value") for control in config["inputs"]],
            Input(config["reset"], "n_clicks"),
            [
                State(control, prop)
                for control in config["inputs"]
                for prop in ("n_submit", "n_blur")
            ],
            # No optional=True: clientside_callback drops it (see
            # register_weight_callbacks).
            prevent_initial_call="initial_duplicate",
        )

    if metrics:
        threshold_style_outputs = [
            output
            for metric in metrics
            for output in (
                Output(f"{table_id}-{metric}-good-threshold", "style"),
                Output(f"{table_id}-{metric}-bad-threshold", "style"),
            )
        ]

        @callback(
            *threshold_style_outputs,
            Input("cmap-store", "data"),
            prevent_initial_call=False,
            optional=True,
        )
        def sync_threshold_input_styles(
            cmap_name: str | None,
        ) -> tuple[dict[str, str], ...]:
            """
            Colour threshold input borders to match the selected table colour scale.

            Parameters
            ----------
            cmap_name
                Current table colormap name from the shared colour-scheme store.

            Returns
            -------
            tuple[dict[str, str], ...]
                Alternating good/bad input styles for each metric.
            """
            colours = get_threshold_colours(cmap_name)
            styles: list[dict[str, str]] = []
            for _metric in metrics:
                styles.extend(
                    [
                        build_threshold_input_style(colours["good"]),
                        build_threshold_input_style(colours["bad"]),
                    ]
                )
            return tuple(styles)

    if register_toggle:
        # Toggle display between raw and normalized values without recomputing scores
        @callback(
            Output(f"{table_id}", "data", allow_duplicate=True),
            Output(f"{table_id}", "style_data_conditional", allow_duplicate=True),
            Output(f"{table_id}", "columns", allow_duplicate=True),
            Output(f"{table_id}", "tooltip_header", allow_duplicate=True),
            Input(f"{table_id}-normalized-toggle", "value"),
            State(f"{table_id}-raw-data-store", "data"),
            State(f"{table_id}-thresholds-store", "data"),
            State(f"{table_id}-raw-tooltip-store", "data"),
            State(f"{table_id}", "columns"),
            State("cmap-store", "data"),
            prevent_initial_call=True,
            optional=True,
            **COMPRESS_STORES,
        )
        def toggle_normalized_display(
            show_normalized: list[str] | None,
            raw_data: list[dict],
            thresholds: dict[str, Any] | None,
            raw_tooltips: dict[str, str] | None,
            current_columns: list[dict] | None,
            cmap_name: str | None,
        ) -> tuple[list[dict], list[dict], list[dict], dict[str, str] | None]:
            """Toggle between raw and normalised metric values for display only."""
            if not raw_data or current_columns is None:
                raise PreventUpdate

            cleaned_thresholds = clean_thresholds(thresholds)
            normalized_active = bool(show_normalized) and show_normalized[0] == "norm"

            # Get metric scores to display
            scored_rows = calc_metric_scores(raw_data, cleaned_thresholds)
            display_rows = get_scores(
                raw_data, scored_rows, cleaned_thresholds, show_normalized
            )
            style = get_table_style(
                display_rows,
                scored_data=scored_rows,
                cmap_name=cmap_name or DEFAULT_COLORMAP,
            )
            columns = apply_column_decimals(
                format_metric_columns(
                    current_columns, cleaned_thresholds, normalized_active
                ),
                display_rows,
                decimals=SCORE_TABLE_DECIMALS if normalized_active else None,
            )
            tooltips = format_tooltip_headers(
                raw_tooltips, cleaned_thresholds, normalized_active
            )
            return display_rows, style, columns, tooltips


def register_plot_download_callbacks() -> None:
    """Register one generic plot download callback once per Dash app."""
    app = dash.get_app()
    output = Output({"type": "plot-download", "index": MATCH}, "data")
    if str(output) in app.callback_map:
        return

    app.clientside_callback(
        ClientsideFunction(
            namespace="plot_download",
            function_name="downloadPlot",
        ),
        output,
        Input({"type": "plot-download-button", "index": MATCH}, "n_clicks"),
        State({"type": "plot-download-format", "index": MATCH}, "value"),
        State({"type": "plot-download-target", "index": MATCH}, "data"),
        prevent_initial_call=True,
    )


def register_download_callbacks(
    table_id: str, uncertainties: dict[str, Any] | None = None
) -> None:
    """
    Register minimal table download callbacks for CSV, PNG, and SVG.

    CSV exports are generated from the table's Dash data payload, with columns for
    any metric uncertainties shown in the cell tooltips. PNG/SVG exports
    are different: Python sends a small request to the browser, then the browser
    captures the table exactly as it has already been drawn on the page. That is
    what preserves conditional colours, warning styles, current column headers, and
    the table's CSS layout.

    Parameters
    ----------
    table_id
        ID of table to export.
    uncertainties
        Optional metric uncertainties, keyed by model name then metric name.
    """

    @callback(
        Output(f"{table_id}-download", "data", allow_duplicate=True),
        Output(f"{table_id}-download-request", "data"),
        Input(f"{table_id}-download-button", "n_clicks"),
        State(f"{table_id}-download-format", "value"),
        State(table_id, "data"),
        State(table_id, "columns"),
        # Summary tables have no toggle
        State(f"{table_id}-normalized-toggle", "value", allow_optional=True),
        prevent_initial_call=True,
        optional=True,
        **COMPRESS_STORES,
    )
    def download_table(
        n_clicks: int,
        download_format: str,
        table_data: list[dict] | None,
        columns: list[dict] | None,
        toggle_value: list[str] | None,
    ) -> tuple[dict | Any, dict | Any]:
        """
        Dispatch table download request.

        Parameters
        ----------
        n_clicks
            Number of clicks on the download button.
        download_format
            Requested format, one of ``csv``, ``png``, or ``svg``.
        table_data
            Currently visible table rows.
        columns
            Current table column metadata.
        toggle_value
            Value of the normalised toggle, if the table has one.

        Returns
        -------
        tuple[dict | Any, dict | Any]
            Pair of payloads for ``download`` and ``download-request`` stores.
            For CSV, the first item is a Dash download payload and the second is
            ``no_update``. For PNG/SVG, the first item is ``no_update`` and the
            second item is the client-side capture request.
        """
        if not n_clicks or not columns:
            raise PreventUpdate

        fmt = (download_format or "csv").lower()
        filename_base = table_id.replace("_", "-")
        column_ids = [col["id"] for col in columns if isinstance(col.get("id"), str)]
        # Drop the columns that carry no data: the row key, and the two control
        # columns ("hide" is empty, "link" holds a markdown anchor).
        export_cols = [
            col for col in column_ids if col not in {"id", "link", HIDE_COLUMN_ID}
        ]

        if fmt == "csv":
            frame = build_table_csv_frame(
                table_data,
                export_cols,
                uncertainties,
                show_normalized=bool(toggle_value) and toggle_value[0] == "norm",
            )
            return (
                dcc.send_data_frame(
                    frame.to_csv,
                    filename=f"{filename_base}.csv",
                    index=False,
                ),
                no_update,
            )

        if fmt in {"png", "svg"}:
            # Image exports need the already-rendered table, not a new table recreated
            # from raw values. Send the target table id to the browser-side asset.
            return (
                no_update,
                {
                    "element_id": table_id,
                    "format": fmt,
                    "filename": f"{filename_base}.{fmt}",
                },
            )

        raise PreventUpdate

    clientside_callback(
        ClientsideFunction(
            namespace="table_download",
            function_name="captureTable",
        ),
        Output(f"{table_id}-download", "data", allow_duplicate=True),
        Input(f"{table_id}-download-request", "data"),
        prevent_initial_call=True,
    )


def register_filter_tables_callback(apps: dict[str, Dash]) -> None:
    """
    Update all tables when filter dropdown value changes.

    Parameters
    ----------
    apps
        Dictionary of test apps to register callbacks for.
    """
    app_entries = []
    for app in apps.values():
        app_entries.append(
            {
                "app": app,
                "weight_state": State(f"{app.table_id}-weight-store", "data"),
                "threshold_state": State(f"{app.table_id}-thresholds-store", "data"),
                "computed_state": State(f"{app.table_id}-computed-store", "data"),
                "raw_state": State(f"{app.table_id}-raw-data-store", "data"),
            }
        )

    outputs = []
    for entry in app_entries:
        app = entry["app"]
        outputs.extend(
            [
                Output(f"{app.table_id}-computed-store", "data"),
                Output(f"{app.table_id}-raw-data-store", "data", allow_duplicate=True),
            ]
        )
    # Always-set "done" tick so the filter-loading overlay can hide once the
    # recompute has finished, regardless of which table stores actually changed.
    outputs.append(Output("filter-recompute-done", "data"))
    states = []
    for entry in app_entries:
        states.extend(
            [
                entry["weight_state"],
                entry["threshold_state"],
                entry["computed_state"],
                entry["raw_state"],
            ]
        )

    @callback(
        outputs,
        Input("element-filter", "data"),
        Input("reference-filter", "data"),
        states,
        prevent_initial_call=True,
        # Four stores per table across every app: the largest payload in the app.
        **COMPRESS_STORES,
    )
    def recompute_tables(elements, references, *args):
        """
        Recompute all benchmark tables when element or reference selections change.

        Parameters
        ----------
        elements
            List of selected elements to filter by.
        references
            Reference groups selected for scoring.
        *args
            Weight and threshold states for each app.

        Returns
        -------
        list
            Callback outputs ordered as two entries per benchmark app: the
            rescored table rows used for normalised display, followed by the
            filtered metric rows used as the raw table source. Unchanged outputs
            are returned as ``dash.no_update``. The final entry is the
            ``filter-recompute-done`` tick that tells the loading overlay to hide.
        """
        start = time.monotonic()

        # Rebuild inputs for each app
        per_app_state = {}
        iterator = iter(args)

        for entry in app_entries:
            app = entry["app"]
            per_app_state[app.table_id] = {
                "weights": next(iterator),
                "thresholds": next(iterator),
                "computed": next(iterator),
                "raw": next(iterator),
            }

        results = []

        for entry in app_entries:
            app = entry["app"]
            state = per_app_state[app.table_id]
            weights = reference_weights(
                state["weights"],
                app.metrics,
                app.table.metric_levels_of_theory,
                references,
            )
            thresholds = state["thresholds"]
            current_scored_rows = state["computed"]
            current_metrics_data = state["raw"]

            # Use both current selections even if a previous filter request is in
            # flight. Some benchmarks return shared rows, and scoring mutates Score.
            updated_data = [row.copy() for row in app.filter_table(elements)]

            # Update overall table score for new weights and thresholds
            metrics_data = calc_table_scores(updated_data, weights, thresholds)

            # Update stored scores per metric
            scored_rows = calc_metric_scores(updated_data, thresholds)

            # Only update stores whose filtered data changed. This prevents
            # downstream table callbacks from re-running after no-op filter events.
            if store_data_equal(scored_rows, current_scored_rows):
                results.append(no_update)
            else:
                results.append(scored_rows)

            if store_data_equal(metrics_data, current_metrics_data):
                results.append(no_update)
            else:
                results.append(metrics_data)

        # Hold the result until a minimum time has elapsed so the loading overlay
        # stays visible long enough to read instead of flashing on fast recomputes.
        min_loading_s = 0.15
        remaining = min_loading_s - (time.monotonic() - start)
        if remaining > 0:
            time.sleep(remaining)

        # Final output drives the filter-recompute-done store. It is a timestamp
        # so the value changes on every recompute: hide_filter_loading
        # fires only when filter-recompute-done changes, so a constant value would
        # stop hiding the overlay after the first apply.
        results.append(time.monotonic())
        return results


def register_filter_loading_callback() -> None:
    """
    Drive the filter-loading overlays and disable the "Apply" button during a recompute.

    Clicking the "Apply" button is the only action that commits ``element-filter``
    and kicks off the (slow) table recompute. Show and hide are split into two
    independent callbacks on purpose: ``show`` is triggered by ``element-filter``
    only, so Dash can run it immediately and in parallel with ``recompute_tables``
    rather than gating it behind the recompute's output. ``hide`` is triggered by
    the ``filter-recompute-done`` tick that ``recompute_tables`` sets when it
    finishes, reverting overlays to ``"auto"`` (so their ``target_components``
    cover the brief post-recompute render) and re-enabling the "Apply" button.

    Pattern-matching ``ALL`` only targets overlays present in the current layout,
    so the spinner is automatically scoped to the visible table. ``element-filter``
    only changes after "Apply", so the show callback does not run on initial load.
    """

    @callback(
        Output(
            {"type": "filter-overlay", "index": ALL}, "display", allow_duplicate=True
        ),
        Output("element-filter-apply", "disabled", allow_duplicate=True),
        Input("element-filter", "data"),
        State({"type": "filter-overlay", "index": ALL}, "id"),
        prevent_initial_call=True,
    )
    def show_filter_loading(_filter_data, overlay_ids):
        """
        Show overlays and disable the "Apply" button when a filter is committed.

        Parameters
        ----------
        _filter_data
            Committed element filter; its change triggers this callback.
        overlay_ids
            Ids of the filter overlays currently in the layout.

        Returns
        -------
        tuple
            ``"show"`` for every present overlay and ``True`` to disable the
            "Apply" button.
        """
        return ["show"] * len(overlay_ids), True

    @callback(
        Output(
            {"type": "filter-overlay", "index": ALL}, "display", allow_duplicate=True
        ),
        Output("element-filter-apply", "disabled", allow_duplicate=True),
        Input("filter-recompute-done", "data"),
        State({"type": "filter-overlay", "index": ALL}, "id"),
        prevent_initial_call=True,
    )
    def hide_filter_loading(_done, overlay_ids):
        """
        Hide overlays and re-enable the "Apply" button.

        Parameters
        ----------
        _done
            Recompute completion tick from ``recompute_tables``; its change
            triggers this callback.
        overlay_ids
            Ids of the filter overlays currently in the layout.

        Returns
        -------
        tuple
            ``"auto"`` for every present overlay and ``False`` to enable the
            "Apply" button.
        """
        return ["auto"] * len(overlay_ids), False
