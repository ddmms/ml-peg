"""Helpers to load components into Dash app."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from warnings import warn

from dash.dash_table import DataTable
from dash.dcc import Graph
import orjson
from yaml import safe_load

from ml_peg.analysis import ANALYSIS_ROOT
from ml_peg.analysis.utils.utils import calc_metric_scores, get_table_style
from ml_peg.app.utils.model_order import order_model_rows
from ml_peg.app.utils.plot_helpers import PARITY_LINE_NAME
from ml_peg.app.utils.speed import speed_for_table_path
from ml_peg.app.utils.utils import (
    HIDE_COLUMN_WIDTH,
    add_uncertainty_tooltips,
    apply_column_decimals,
    build_level_of_theory_warnings,
    build_run_state_warnings,
    calculate_column_widths,
    clean_table_data,
    clean_thresholds,
    clean_weights,
    drop_empty_model_rows,
    hide_cell_conditional,
    hide_column_spec,
    hide_disabled_style,
    hide_tooltips,
    is_numeric_column,
    merge_tooltip_rows,
    none_to_nan,
)
from ml_peg.models.get_models import load_model_configs


def read_json(path: str | Path) -> object:
    """
    Read a JSON file quickly via orjson, falling back to the stdlib parser.

    orjson is faster but rejects the bare ``NaN``/``Infinity`` tokens the analysis
    stage sometimes writes; the stdlib ``json`` parser accepts them, so retry with
    it when orjson raises.

    Parameters
    ----------
    path
        Path to the JSON file.

    Returns
    -------
    object
        Parsed JSON content.
    """
    with open(path, "rb") as file:
        data = file.read()
    try:
        return orjson.loads(data)
    except orjson.JSONDecodeError:
        return json.loads(data)


def rebuild_table(
    filename: str | Path, id: str, description: str | None = None
) -> DataTable:
    """
    Rebuild saved dash table.

    Parameters
    ----------
    filename
        Name of json file with saved table data.
    id
        ID for table.
    description
        Description of table. Default is None.

    Returns
    -------
    DataTable
        Loaded Dash DataTable.

    Raises
    ------
    ValueError
        If the table JSON omits required ``thresholds`` metadata.
    """
    # Load JSON file
    table_json = read_json(filename)

    data = table_json["data"]
    columns = table_json["columns"]
    weights = clean_weights(table_json.get("weights"))
    # Remove values greater than int64 limits, and NaN any score they invalidate.
    # Weights are needed to know which metrics contribute to the score.
    clean_table_data(data, weights)
    # Replace None scores with NaN
    none_to_nan(data)
    # Hide models with no result, but keep them for partial filtering to recover.
    # Models whose calculations failed are kept, as that is worth reporting
    # rather than hiding.
    run_states = table_json.get("model_run_states") or {}
    all_data = order_model_rows(data)
    data = drop_empty_model_rows(all_data, run_states=run_states)

    model_name_map = dict(table_json.get("model_name_map") or {})
    thresholds = clean_thresholds(table_json.get("thresholds"))
    if not thresholds:
        raise ValueError(f"No thresholds defined in table JSON: {filename}")

    # Model names come in two forms:
    # - Original model name: Base name from models.yml (e.g., "mace-mp-0a")
    # - Display name: UI name, may have suffix (e.g., "mace-mp-0a-D3")

    # model_name_map stores: display_name -> original model name
    # We need the inverse for lookups: original name -> display name
    original_to_display = {v: k for k, v in model_name_map.items()}

    width_labels: list[str] = []

    for column in columns:
        column_id = column.get("id")
        column_name = column.get("name", column_id)
        label_source = column_id if column_id is not None else column_name
        if not isinstance(label_source, str):
            raise TypeError(
                "Column identifiers must be strings. "
                f"Encountered {label_source!r} in {filename}."
            )
        width_labels.append(label_source)
        if column_id is None:
            continue
        if column.get("type") == "numeric" or is_numeric_column(data, column_id):
            column["type"] = "numeric"
        if column_name is not None and not isinstance(column_name, str):
            raise TypeError(
                "Column display names must be strings. "
                f"Encountered {column_name!r} in {filename}."
            )
        base_name = column_name

        # Append unit labels to display names when available
        if base_name and column_id in thresholds:
            unit_val = thresholds[column_id].get("unit")
            if unit_val and f"[{unit_val}]" not in base_name:
                column["name"] = f"{base_name} [{unit_val}]"

    tooltip_header = table_json["tooltip_header"]

    scored_data = calc_metric_scores(data, thresholds)
    style = get_table_style(data, scored_data=scored_data)
    column_widths = calculate_column_widths(width_labels, min_metric_width=170)
    model_levels = table_json.get("model_levels_of_theory") or {}
    saved_levels = table_json.get("metric_levels_of_theory") or {}
    metric_levels = {}
    metric_categories = {}
    # Recover declarations for tables published before categories were recorded.
    directory = Path(filename).parent
    config_path = ANALYSIS_ROOT / directory.parent.name / directory.name / "metrics.yml"
    configured = {}
    if (
        any(not entry.get("level_of_theory_category") for entry in thresholds.values())
        and config_path.is_file()
    ):
        configured = safe_load(config_path.read_text())["metrics"]
    for metric, threshold in table_json["thresholds"].items():
        level = saved_levels.get(
            metric, threshold.get("level_of_theory", threshold.get("level"))
        )
        # Older tables stored the functional and dispersion correction separately.
        if isinstance(level, dict):
            method = level.get("level_of_theory")
            dispersion = level.get("dispersion_method")
            level = f"{method}+{dispersion}" if method and dispersion else method
        category = threshold.get("level_of_theory_category")
        declaration = configured.get(metric, {})
        if not category and declaration:
            declared_level = declaration.get("level_of_theory")
            if not level or level == declared_level or level == "DFT":
                level = declared_level or level
                category = declaration.get("level_of_theory_category")
        metric_levels[metric] = level
        if category:
            metric_categories[metric] = category
    model_configs = table_json.get("model_configs") or {}

    # Add model configs and levels missing from older table metadata
    all_display_names = {row.get("MLIP") for row in data}
    missing_models = []
    for display_name in all_display_names:
        # Convert display name to the original model name for config lookup
        original_name = model_name_map.get(display_name, display_name)
        if display_name not in model_configs:
            missing_models.append(original_name)

    if missing_models:
        # Load configs using the original names (as they appear in models.yml)
        new_configs, new_levels = load_model_configs(missing_models)
        for original_name in missing_models:
            # Convert back to display name for storage in table metadata
            display_name = original_to_display.get(original_name, original_name)
            if original_name in new_configs:
                model_configs[display_name] = new_configs[original_name]
            if original_name in new_levels:
                model_levels[display_name] = new_levels[original_name]

    warning_styles, tooltip_rows = build_level_of_theory_warnings(
        data, model_levels, metric_levels, model_configs
    )
    run_state_styles, run_state_tooltips = build_run_state_warnings(data, run_states)
    tooltip_rows = merge_tooltip_rows(tooltip_rows, run_state_tooltips)
    uncertainties = table_json.get("uncertainties") or {}
    tooltip_rows = add_uncertainty_tooltips(
        data, tooltip_rows or [{} for _ in data], uncertainties, thresholds
    )
    style_with_warnings = style + warning_styles + run_state_styles

    # Proportional widths (percent of total) with a pixel minWidth floor, matching
    # the summary tables: the table fills its container up to the wrapper's cap and
    # scrolls below the floor. The weight/threshold grids use matching minmax(px,fr)
    # tracks so they stay aligned with the columns.
    # ``or 1`` guards the ``width / total_column_width`` division below against a
    # degenerate table whose column widths are all falsy (None/0).
    total_column_width = sum(w for w in column_widths.values() if w) or 1
    style_cell_conditional: list[dict[str, object]] = []
    for column_id, width in column_widths.items():
        if width is None:
            continue
        alignment = "left" if column_id == "MLIP" else "right"
        style_cell_conditional.append(
            {
                "if": {"column_id": column_id},
                "width": f"{width / total_column_width * 100:.4f}%",
                "minWidth": f"{width}px",
                "textAlign": alignment,
            }
        )

    # Per-row "hide model" control, leftmost. Inserted after the loops above so
    # it stays untyped and keeps a fixed width rather than a proportional share.
    columns.insert(0, hide_column_spec())
    style_cell_conditional.append(hide_cell_conditional())
    total_column_width += HIDE_COLUMN_WIDTH
    style_with_warnings = style_with_warnings + hide_disabled_style()
    tooltip_rows = hide_tooltips(data, tooltip_rows)

    table = DataTable(
        data=data,
        # One fixed decimal count per column (e.g. 11.000 next to 0.355).
        columns=apply_column_decimals(columns, data),
        tooltip_header=tooltip_header,
        tooltip_delay=100,
        tooltip_duration=None,
        editable=False,
        id=id,
        style_data_conditional=style_with_warnings,
        style_cell_conditional=style_cell_conditional,
        style_header={
            "whiteSpace": "normal",
            "height": "auto",
            "minHeight": "70px",
            "textAlign": "center",
            "verticalAlign": "bottom",
            "lineHeight": "1.4",
            "padding": "8px",
        },
        style_header_conditional=[
            {
                "if": {"column_id": "MLIP"},
                "textAlign": "left",
            }
        ],
        sort_action="native",
        sort_as_null=["NaN"],
        fill_width=True,
    )

    thresholds = clean_thresholds(table_json.get("thresholds"))
    if not thresholds or not weights:
        raise ValueError(f"No thresholds defined in table JSON: {filename}")

    table.thresholds = thresholds
    table.all_data = all_data
    table.weights = weights
    table.description = description
    table.model_levels_of_theory = model_levels
    table.metric_reference_categories = metric_categories
    table.metric_levels_of_theory = metric_levels
    table.model_configs = model_configs
    table.model_run_states = run_states
    table.uncertainties = uncertainties
    table.tooltip_data = tooltip_rows
    table.model_name_map = model_name_map
    table.column_widths = column_widths
    table.speed = speed_for_table_path(filename)
    table.total_column_width = total_column_width

    return table


# A responsive dcc.Graph sizes itself to height:100% of its container on re-render
# (e.g. adding the click-highlight ring). Our containers have no height, so
# without this the graph box collapses to 0 and the figure overflows onto
# whatever sits below it (the WEAS viewer). 450px is Plotly's default height,
# which these figures (no authored layout.height) render at anyway.
RESPONSIVE_GRAPH_STYLE = {"height": "450px"}


def read_plot(filename: str | Path, id: str = "figure-1") -> Graph:
    """
    Read preprepared plotly Figure.

    Parameters
    ----------
    filename
        Name of json file with saved plot data.
    id
        ID for plot.

    Returns
    -------
    Graph
        Loaded plotly Graph.
    """
    # Pass the saved figure through to dcc.Graph as a plain dict rather than
    # rebuilding a validated plotly ``Figure``. Plotly re-validates every property
    # when reconstructing a ``Figure``, which dominates app start-up; the browser's
    # plotly.js renders the dict identically, so the Figure round-trip is redundant.
    if Path(filename).exists():
        figure = read_json(filename)
    else:
        figure = None
    responsive = _responsive_mode(figure)
    return Graph(
        id=id,
        figure=figure,
        responsive=responsive,
        style=RESPONSIVE_GRAPH_STYLE if responsive is True else None,
        config={"displaylogo": False},
    )


def _responsive_mode(figure: dict | None) -> bool | str:
    """
    Choose the ``dcc.Graph`` responsive mode for a saved figure.

    ``responsive=True`` makes a figure fill its container, but Dash implements
    that by unsetting ``layout.height``/``layout.width`` -- which would discard
    the authored size of the few figures that set one (e.g. the 1500x1500
    graphene-wetting panels). Those keep Dash's default ``"auto"``.

    Parameters
    ----------
    figure
        Saved figure dict, or None when the file is missing.

    Returns
    -------
    bool or str
        ``True`` to stretch to the container, ``"auto"`` to respect the figure.
    """
    layout = (figure or {}).get("layout") or {}
    return "auto" if layout.get("height") or layout.get("width") else True


def _filter_density_figure_for_model(fig_dict: dict, model: str) -> dict:
    """
    Filter a density-plot figure dict to a single model trace.

    Keeps the y=x reference line and swaps to the annotation matching the model,
    using metadata stored by ``plot_density_scatter``.

    Parameters
    ----------
    fig_dict
        Figure dictionary loaded from saved density-plot JSON.
    model
        Model name to keep visible in the filtered figure.

    Returns
    -------
    dict
        Filtered figure dictionary with only the requested model trace and reference
        line.
    """
    data = fig_dict.get("data", [])
    layout = deepcopy(fig_dict.get("layout"))
    annotations_meta = layout.get("meta")

    fig_data = []
    for trace in data:
        name = trace.get("name")
        if name in {None, PARITY_LINE_NAME, model}:
            # Older figures left the y=x guide unnamed. Keep both forms plus the
            # requested model trace while hiding their legend entries.
            trace_copy = deepcopy(trace)
            trace_copy["visible"] = True
            trace_copy["showlegend"] = False
            fig_data.append(trace_copy)

    # Pick the matching annotation (Plotly layout annotation with MAE/exclusion text)
    stored_annotations = (
        annotations_meta.get("annotations") if annotations_meta else None
    )
    model_order = annotations_meta.get("models") if annotations_meta else None
    chosen_annotation = None
    if isinstance(stored_annotations, list) and isinstance(model_order, list):
        try:
            idx = model_order.index(model)
            if idx < len(stored_annotations):
                chosen_annotation = stored_annotations[idx]
        except ValueError:
            pass
    if chosen_annotation:
        layout["annotations"] = [chosen_annotation]

    # Hide legend entirely to prevent overlap with the density colorbar.
    layout["showlegend"] = False

    return {"data": fig_data, "layout": layout}


def read_density_plot_for_model(
    filename: str | Path, model: str, id: str = "figure-1"
) -> Graph | None:
    """
    Read a density-plot JSON and return a Graph filtered to a single model.

    Parameters
    ----------
    filename
        Path to saved density-plot JSON.
    model
        Model name to keep visible in the returned figure.
    id
        Dash component id for the Graph.

    Returns
    -------
    Graph | None
        Dash Graph displaying only the requested model (plus reference line).
        Returns None if the model has no data in the plot.
    """
    fig_dict = read_json(filename)

    filtered_fig = _filter_density_figure_for_model(fig_dict, model)

    # Check if model has actual data (not just the reference line)
    # If only 1 trace (the y=x line) or 0 traces, model has no data
    if len(filtered_fig.get("data", [])) <= 1:
        warn(f"No model data found for {model}", stacklevel=2)
        return None

    responsive = _responsive_mode(filtered_fig)
    return Graph(
        id=id,
        figure=filtered_fig,
        responsive=responsive,
        style=RESPONSIVE_GRAPH_STYLE if responsive is True else None,
        config={"displaylogo": False},
    )


def collect_traj_assets(
    *,
    data_path: Path,
    assets_prefix: str,
    models: list[str],
    traj_dirname: str = "density_traj",
    suffix: str = ".extxyz",
) -> dict[str, list[str]]:
    """
    Collect trajectory asset paths for each model.

    Parameters
    ----------
    data_path
        Base data directory containing per-model folders.
    assets_prefix
        Assets URL prefix (e.g., ``"/assets/molecular_reactions/RDB7"``).
    models
        Ordered list of model names to include.
    traj_dirname
        Subdirectory name containing trajectories (default: ``"density_traj"``).
    suffix
        File suffix to match (default: ``".extxyz"``).

    Returns
    -------
    dict[str, list[str]]
        Mapping of model name to list of asset paths.
    """
    assets_base = assets_prefix.rstrip("/")
    struct_trajs: dict[str, list[str]] = {}

    for model in models:
        traj_dir = data_path / model / traj_dirname
        traj_files = sorted(
            traj_dir.glob(f"*{suffix}"), key=lambda path: int(path.stem)
        )
        if traj_files:
            # Paths are indexed by plotted point, so a point without a
            # trajectory must leave a gap rather than shift those after it
            paths = [""] * (int(traj_files[-1].stem) + 1)
            for traj_file in traj_files:
                paths[int(traj_file.stem)] = (
                    f"{assets_base}/{model}/{traj_dirname}/{traj_file.name}"
                )
            struct_trajs[model] = paths

    return struct_trajs
