"""Reusable Plotly/Dash helpers for ML-PEG apps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

from dash import dcc, html
import numpy as np
import plotly.graph_objects as go

INSTRUCTION_STYLE = {
    "backgroundColor": "var(--mlpeg-accent-soft)",
    "border": "1px solid var(--mlpeg-accent-soft-border)",
    "borderLeft": "4px solid var(--mlpeg-accent)",
    "borderRadius": "6px",
    "boxSizing": "border-box",
    "color": "var(--mlpeg-accent-strong)",
    "display": "inline-block",
    "fontSize": "13px",
    "margin": "8px 0 12px 0",
    "maxWidth": "100%",
    "padding": "8px 10px",
}
TABLE_HINT = "Click a table cell to view its data."
POINT_HINT = "Click the points to see more information."
PARITY_LINE_NAME = "__parity_line__"
# Fraction of the data span left as whitespace on each side of a parity plot
PARITY_PAD_FRACTION = 0.05


def _is_finite_number(value: Any) -> bool:
    """
    Check whether a value is a finite real number.

    Parameters
    ----------
    value
        Value to check.

    Returns
    -------
    bool
        Whether ``value`` is a finite real number.
    """
    return isinstance(value, Real) and bool(np.isfinite(value))


def _trace_extent_values(trace: Any) -> list[float]:
    """
    Get the finite coordinates of a trace, and the ends of its error bars.

    Only symmetric error bars given as data arrays are included, which is what the
    plotting decorators write. Matches ``visibleExtent`` in
    ``parity_line_autorange.js``.

    Parameters
    ----------
    trace
        Plotly trace.

    Returns
    -------
    list[float]
        Finite x and y coordinates, and the ends of any error bars.
    """
    values = []
    for axis in ("x", "y"):
        coordinates = getattr(trace, axis, None)
        if coordinates is None:
            continue
        values.extend(float(value) for value in coordinates if _is_finite_number(value))

        error = getattr(trace, f"error_{axis}", None)
        if error is None or error.visible is False or error.type not in (None, "data"):
            continue
        half_widths = error.array
        # Arrays reloaded from binary-encoded JSON are dicts, so cannot be paired
        if half_widths is None or isinstance(half_widths, Mapping):
            continue
        for value, half_width in zip(coordinates, half_widths, strict=False):
            if _is_finite_number(value) and _is_finite_number(half_width):
                values.extend(
                    (float(value) - float(half_width), float(value) + float(half_width))
                )
    return values


def parity_limits(
    fig: go.Figure, *, log: bool = False, pad: float = PARITY_PAD_FRACTION
) -> list[float]:
    """
    Get shared axis limits enclosing every point plotted in ``fig``.

    Parameters
    ----------
    fig
        Figure whose traces set the limits, including the ends of any error bars.
        Any existing parity line is ignored, as are non-numeric and non-finite
        coordinates and error bar half-widths.
    log
        Whether the limits are for log axes, in which case only positive values
        are considered and padding is applied in decades. Default is False.
    pad
        Fraction of the data span added to each end. Default is 0.05.

    Returns
    -------
    list[float]
        Lower and upper limit, shared by both axes.
    """
    finite = [
        value
        for trace in fig.data
        if trace.name != PARITY_LINE_NAME
        for value in _trace_extent_values(trace)
    ]
    if log:
        finite = [value for value in finite if value > 0]

    if not finite:
        return [1e-3, 1.0] if log else [0.0, 1.0]

    low, high = min(finite), max(finite)
    if log:
        low, high = np.log10(low), np.log10(high)

    # A single distinct value has no span to scale the padding by
    span = (high - low) or max(abs(high), 1.0)
    low, high = low - pad * span, high + pad * span

    return [float(10**low), float(10**high)] if log else [float(low), float(high)]


def add_parity_line(
    fig: go.Figure,
    *,
    log: bool = False,
    lims: Sequence[float] | None = None,
    line: Mapping[str, Any] | None = None,
) -> list[float]:
    """
    Add a y=x guide to ``fig`` and pin both axes to the range it spans.

    Plotly sizes its own autorange padding in pixels, so the limits it would pick
    cannot be known without rendering the figure. Clipping the autorange to the
    guide's span instead keeps it reaching the corners of every plot.

    Parameters
    ----------
    fig
        Figure to add the guide to.
    log
        Whether the axes are logarithmic. Default is False.
    lims
        Limits the guide spans. Default is None, taking them from the plotted data.
    line
        Plotly line style for the guide. Default is None, using the Plotly default.

    Returns
    -------
    list[float]
        Limits the guide spans.
    """
    lims = list(parity_limits(fig, log=log) if lims is None else lims)
    fig.add_trace(
        go.Scatter(
            x=lims,
            y=lims,
            mode="lines",
            name=PARITY_LINE_NAME,
            showlegend=False,
            hoverinfo="skip",
            line=line,
        )
    )

    clip = {"clipmin": lims[0], "clipmax": lims[1]}
    fig.update_xaxes(autorangeoptions=clip)
    fig.update_yaxes(autorangeoptions=clip)

    return lims


def figure_from_dict(
    figure_dict: Mapping | None, fallback_title: str | None = None
) -> go.Figure:
    """
    Convert a serialized Plotly figure dictionary into a ``go.Figure``.

    Parameters
    ----------
    figure_dict
        JSON-serialisable figure dictionary, typically saved during analysis.
    fallback_title
        Title used when ``figure_dict`` is missing.

    Returns
    -------
    go.Figure
        Reconstructed figure with a placeholder title when necessary.
    """
    if not figure_dict:
        fig = go.Figure()
        if fallback_title:
            fig.update_layout(title=fallback_title)
        return fig
    return go.Figure(figure_dict)


def build_violin_distribution(
    values: Sequence[float],
    labels: Sequence[str],
    *,
    title: str,
    yaxis_title: str,
    hovertemplate: str,
    color: str = "#636EFA",
) -> go.Figure:
    """
    Build a violin plot showing a distribution of scalar errors.

    Parameters
    ----------
    values
        Numeric samples to plot.
    labels
        Labels associated with each sample, included in hover text.
    title
        Figure title.
    yaxis_title
        Axis label describing the plotted quantity.
    hovertemplate
        Template applied to violin samples.
    color
        Violin and line colour. Default corresponds to Plotly blue.

    Returns
    -------
    go.Figure
        Configured violin plot (or placeholder when ``values`` is empty).
    """
    fig = go.Figure()
    if not values:
        fig.update_layout(title=title or "No data available.")
        return fig
    customdata = [[label] for label in labels]
    fig.add_trace(
        go.Violin(
            y=values,
            text=labels,
            customdata=customdata,
            points="all",
            jitter=0.05,
            box_visible=True,
            meanline_visible=True,
            fillcolor=color,
            line_color=color,
            opacity=0.6,
            hovertemplate=hovertemplate,
        )
    )
    fig.update_layout(title=title, yaxis_title=yaxis_title, plot_bgcolor="#ffffff")
    return fig


def build_annotated_heatmap(
    matrix: Sequence[Sequence[float | None]],
    *,
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    hovertemplate: str,
    missing_hovertemplate: str,
    zmin: float | None = None,
    zmax: float | None = None,
    colorscale: str = "Viridis_r",
    colorbar: Mapping[str, Any] | None = None,
) -> go.Figure:
    """
    Build a labelled scalar heatmap with explicit unavailable cells.

    Parameters
    ----------
    matrix
        Row-by-column values. None and non-finite values become gaps; finite
        values remain unchanged even outside the colour limits.
    x_labels
        Column labels, in display order.
    y_labels
        Row labels, in display order.
    hovertemplate
        Plotly hover template for available values.
    missing_hovertemplate
        Plotly hover template for unavailable values.
    zmin
        Optional lower colour limit, without clipping the underlying values.
    zmax
        Optional upper colour limit, without clipping the underlying values.
    colorscale
        Plotly colourscale. Default is Viridis_r.
    colorbar
        Optional Plotly colourbar configuration.

    Returns
    -------
    go.Figure
        Heatmap with numeric labels and a text-only N/A overlay. The caller
        supplies titles, layout and explanatory annotations. No rows returns
        an empty figure.

    Raises
    ------
    ValueError
        If the matrix dimensions do not match the axis labels.
    """
    if len(matrix) != len(y_labels) or any(len(row) != len(x_labels) for row in matrix):
        raise ValueError("Heatmap matrix dimensions must match the axis labels.")

    fig = go.Figure()
    if len(y_labels) == 0:
        return fig

    values, labels = [], []
    missing_x, missing_y = [], []
    for name, row in zip(y_labels, matrix, strict=True):
        clean_row, text = [], []
        for column, value in zip(x_labels, row, strict=True):
            value = float(value) if value is not None else None
            if value is not None and not np.isfinite(value):
                value = None
            clean_row.append(value)
            text.append(f"{value:.4g}" if value is not None else "")
            if value is None:
                missing_x.append(column)
                missing_y.append(name)
        values.append(clean_row)
        labels.append(text)

    fig.add_trace(
        go.Heatmap(
            z=values,
            x=x_labels,
            y=y_labels,
            text=labels,
            texttemplate="%{text}",
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            connectgaps=False,
            hoverongaps=False,
            xgap=1,
            ygap=1,
            colorbar=colorbar,
            hovertemplate=hovertemplate,
        )
    )
    if missing_x:
        # Heatmap gaps cannot display text without a separate overlay.
        fig.add_trace(
            go.Scatter(
                x=missing_x,
                y=missing_y,
                mode="text",
                text=["N/A"] * len(missing_x),
                textfont={"color": "#666666", "size": 11},
                showlegend=False,
                hovertemplate=missing_hovertemplate,
            )
        )
    # Labels are names, not numbers: stop Plotly treating e.g. "1" and "01" as
    # the same numeric position, so heatmap cells and N/A overlay stay aligned.
    fig.update_xaxes(type="category")
    fig.update_yaxes(type="category")
    return fig


def build_confusion_heatmap(
    matrix: Sequence[Sequence[float]],
    *,
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    title: str,
    colorscale: str = "Blues",
    hovertemplate: str | None = None,
) -> go.Figure:
    """
    Build a confusion-matrix heatmap with annotated counts.

    Parameters
    ----------
    matrix
        2D array-like of counts.
    x_labels
        Labels shown along the x-axis.
    y_labels
        Labels shown along the y-axis.
    title
        Figure title.
    colorscale
        Plotly colourscale applied to the heatmap.
    hovertemplate
        Optional template overriding the default hover text.

    Returns
    -------
    go.Figure
        Heatmap with value annotations.
    """
    data = np.asarray(matrix, dtype=float)
    fig = go.Figure()
    if data.size == 0:
        fig.update_layout(title=title or "No data available.", plot_bgcolor="#ffffff")
        return fig
    template = (
        hovertemplate or "Pred %{y}<br>Ref %{x}<br>Count: %{z:.0f}<extra></extra>"
    )
    fig.add_trace(
        go.Heatmap(
            z=data,
            x=x_labels,
            y=y_labels,
            colorscale=colorscale,
            showscale=True,
            hovertemplate=template,
        )
    )
    max_val = data.max(initial=0.0)
    total = data.sum()
    for y_idx, y_label in enumerate(y_labels):
        for x_idx, x_label in enumerate(x_labels):
            cell_val = data[y_idx, x_idx]
            pct = (cell_val / total * 100) if total else 0.0
            color = "#ffffff" if max_val and cell_val >= 0.6 * max_val else "#111111"
            fig.add_annotation(
                x=x_label,
                y=y_label,
                text=f"{cell_val:.0f} ({pct:.1f}%)",
                showarrow=False,
                font={"color": color, "size": 14},
            )
    fig.update_layout(title=title, plot_bgcolor="#ffffff")
    return fig


def build_classified_parity_scatter(
    points: Sequence[Mapping[str, float]],
    *,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    class_key: str = "class",
    ref_key: str = "ref",
    pred_key: str = "pred",
    label_key: str = "label",
    hovertemplate: str,
    colours: Mapping[str, str] | None = None,
) -> go.Figure:
    """
    Build a scatter plot grouping points by classification labels.

    Parameters
    ----------
    points
        Sequence of dictionaries describing each scatter point (must include the
        reference/prediction values alongside metadata such as ``id``, ``label``,
        and classification label).
    title
        Figure title.
    xaxis_title
        Label for the x-axis.
    yaxis_title
        Label for the y-axis.
    class_key
        Key storing the class/group identifier. Default ``"class"``.
    ref_key
        Key storing reference values. Default ``"ref"``.
    pred_key
        Key storing predicted values. Default ``"pred"``.
    label_key
        Key used for hover labels. Default ``"label"``.
    hovertemplate
        Plotly hover template string.
    colours
        Optional mapping of class label -> marker colour.

    Returns
    -------
    go.Figure
        Scatter parity plot grouped by class.
    """
    fig = go.Figure()
    if not points:
        fig.update_layout(title=title or "No data available.")
        return fig
    default_colours = {
        "TP": "#2ca02c",
        "TN": "#1f77b4",
        "FP": "#ff7f0e",
        "FN": "#d62728",
    }
    colour_map = colours or default_colours
    for label, colour in colour_map.items():
        subset = [point for point in points if point.get(class_key) == label]
        if not subset:
            continue
        refs = [point[ref_key] for point in subset]
        preds = [point[pred_key] for point in subset]
        hover = [point.get(label_key) or point.get("id") for point in subset]
        custom = [[point.get("id") or idx] for idx, point in enumerate(subset)]
        fig.add_trace(
            go.Scatter(
                x=refs,
                y=preds,
                mode="markers",
                name=label,
                marker={"color": colour},
                text=hover,
                customdata=custom,
                hovertemplate=hovertemplate,
            )
        )
    add_parity_line(fig, line={"color": "#8c8c8c", "dash": "dash"})
    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        plot_bgcolor="#ffffff",
    )
    return fig


def build_serialized_scatter_content(
    model_display: str,
    column_id: str,
    *,
    models_data: Mapping[str, Any],
    label_map: Mapping[str, str],
    scatter_id: str,
    instructions: str,
):
    """
    Render a stored scatter figure referenced by a table column.

    Parameters
    ----------
    model_display
        Table entry label for the selected model.
    column_id
        Column identifier originating from the Dash DataTable.
    models_data
        Interactive dataset keyed by model name.
    label_map
        Mapping of column labels to metric keys.
    scatter_id
        Graph identifier used for the scatter component.
    instructions
        Instructional text displayed above the scatter plot.

    Returns
    -------
    tuple | None
        ``(content, meta)`` pair consumed by the shared callback helper.
    """
    metric_key = label_map.get(column_id)
    if metric_key is None:
        return None
    figure = figure_from_dict(
        models_data.get(model_display, {}).get("figures", {}).get(metric_key),
        fallback_title=f"No data for {model_display}",
    )
    graph = dcc.Graph(id=scatter_id, figure=figure)
    meta = {"model": model_display, "type": "metric", "metric": metric_key}
    content = html.Div([html.P(instructions, style=INSTRUCTION_STYLE), graph])
    return content, meta


def build_scalar_metric_bar_content(
    model_display: str,
    column_id: str,
    *,
    models_data: Mapping[str, Any],
    label_map: Mapping[str, str],
    model_order: Sequence[str],
    yaxis_titles: Mapping[str, str],
    scatter_id: str,
    instructions: str,
):
    """
    Compare a scalar benchmark metric across all models with available data.

    Parameters
    ----------
    model_display
        Model selected in the metrics table. Its bar is highlighted.
    column_id
        Column identifier originating from the Dash DataTable.
    models_data
        Interactive dataset keyed by model name. Each model may contain a
        ``scalar_metrics`` mapping with reference, prediction, and error values.
    label_map
        Mapping of table column labels to metric keys.
    model_order
        Model names in the order they should appear along the x-axis.
    yaxis_titles
        Mapping of metric keys to error-axis labels.
    scatter_id
        Graph identifier used by the shared plot callbacks.
    instructions
        Instructional text displayed above the bar chart.

    Returns
    -------
    tuple | None
        ``(content, meta)`` pair consumed by the shared callback helper, or
        ``None`` when the selected column is not a scalar metric.
    """
    metric_key = label_map.get(column_id)
    if metric_key is None:
        return None

    rows: list[tuple[str, float, float, float, float]] = []
    for model_name in model_order:
        comparison = (
            models_data.get(model_name, {}).get("scalar_metrics", {}).get(metric_key)
        )
        if not comparison:
            continue
        ref_value = float(comparison["ref"])
        pred_value = float(comparison["pred"])
        signed_error = pred_value - ref_value
        abs_error = float(comparison.get("error", abs(signed_error)))
        if not np.isfinite([ref_value, pred_value, abs_error]).all():
            continue
        rows.append((model_name, ref_value, pred_value, signed_error, abs_error))

    fig = go.Figure()
    if rows:
        model_names = [row[0] for row in rows]
        errors = [row[4] for row in rows]
        customdata = [list(row) for row in rows]
        colours = [
            "#e76f51" if model_name == model_display else "#4f7fb8"
            for model_name in model_names
        ]
        hovertemplate = (
            "<b>%{customdata[0]}</b><br>"
            "Reference: %{customdata[1]:.6g}<br>"
            "Prediction: %{customdata[2]:.6g}<br>"
            "Signed difference: %{customdata[3]:+.6g}<br>"
            "Absolute error: %{customdata[4]:.6g}<extra></extra>"
        )
        fig.add_trace(
            go.Bar(
                x=model_names,
                y=errors,
                customdata=customdata,
                marker={"color": colours},
                hovertemplate=hovertemplate,
                showlegend=False,
            )
        )
        # A fixed-size endpoint remains easy to click even when a bar is tiny.
        fig.add_trace(
            go.Scatter(
                x=model_names,
                y=errors,
                mode="markers",
                customdata=customdata,
                marker={
                    "color": colours,
                    "line": {"color": "#ffffff", "width": 1},
                    "size": 12,
                },
                hovertemplate=hovertemplate,
                showlegend=False,
                cliponaxis=False,
            )
        )

    fig.update_layout(
        title=f"{column_id} across MLIPs",
        xaxis_title="MLIP",
        yaxis_title=yaxis_titles.get(metric_key, column_id),
        plot_bgcolor="#ffffff",
    )
    fig.update_xaxes(tickangle=-35)

    graph = dcc.Graph(id=scatter_id, figure=fig)
    meta = {"model": model_display, "type": "scalar_metric", "metric": metric_key}
    content = html.Div([html.P(instructions, style=INSTRUCTION_STYLE), graph])
    return content, meta


def build_classification_panel(
    model_display: str,
    column_id: str,
    *,
    models_data: Mapping[str, Any],
    scatter_id: str,
    confusion_id: str,
    instructions: str,
    scatter_hovertemplate: str,
    xaxis_title: str,
    yaxis_title: str,
    confusion_axes: Sequence[Sequence[str]],
    classification_key: str = "stability",
):
    """
    Build parity scatter and confusion matrix content for classifications.

    Parameters
    ----------
    model_display
        Table entry label for the selected model.
    column_id
        Column identifier (unused but kept for signature parity).
    models_data
        Interactive dataset keyed by model name.
    scatter_id
        Graph identifier used for the classification scatter.
    confusion_id
        Graph identifier used for the confusion matrix.
    instructions
        Instructional text displayed above the plots.
    scatter_hovertemplate
        Plotly hover template string used for the parity scatter.
    xaxis_title
        Scatter x-axis label.
    yaxis_title
        Scatter y-axis label.
    confusion_axes
        Pair of ``(x_labels, y_labels)`` for the confusion matrix.
    classification_key
        Key in ``models_data`` storing the classification metadata.

    Returns
    -------
    tuple
        ``(content, meta)`` pair consumed by the shared callback helper.
    """
    points = (
        models_data.get(model_display, {}).get(classification_key, {}).get("points", [])
    )
    scatter = build_classified_parity_scatter(
        points,
        title=f"{model_display} – Classification scatter",
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        hovertemplate=scatter_hovertemplate,
    )
    confusion_data = (
        models_data.get(model_display, {}).get(classification_key, {}).get("confusion")
        or []
    )
    confusion = build_confusion_heatmap(
        confusion_data,
        x_labels=confusion_axes[0],
        y_labels=confusion_axes[1],
        title=f"{model_display} – Classification confusion matrix",
    )
    scatter_graph = dcc.Graph(id=scatter_id, figure=scatter)
    confusion_graph = dcc.Graph(id=confusion_id, figure=confusion)
    meta = {"model": model_display, "type": classification_key}
    content = html.Div(
        [html.P(instructions, style=INSTRUCTION_STYLE), scatter_graph, confusion_graph]
    )
    return content, meta


def resolve_scatter_selection(
    point_data: Mapping[str, Any],
    scatter_metadata: Mapping[str, Any],
    *,
    models_data: Mapping[str, Any],
    system_lookup,
):
    """
    Resolve the clicked scatter point into its backing metadata entry.

    Parameters
    ----------
    point_data
        Plotly point dictionary from ``clickData``.
    scatter_metadata
        Metadata describing the currently active scatter context.
    models_data
        Interactive dataset keyed by model name.
    system_lookup
        Callable ``(model_entry, point_id) -> dict | None`` used for custom lookups.

    Returns
    -------
    dict | None
        Selection context containing ``model`` and ``selection`` keys.
    """
    custom = point_data.get("customdata") or []
    point_id = (
        custom[0] if custom else point_data.get("text") or point_data.get("label")
    )
    if point_id is None:
        return None
    model_display = scatter_metadata.get("model")
    meta_type = scatter_metadata.get("type")
    if model_display is None or meta_type is None:
        return None
    model_entry = models_data.get(model_display, {})
    selected = None
    if meta_type == "metric":
        metric_key = scatter_metadata.get("metric")
        metric_points = (
            model_entry.get("metrics", {}).get(metric_key, {}).get("points", [])
        )
        selected = next(
            (entry for entry in metric_points if entry.get("id") == point_id),
            None,
        )
        if selected is None and isinstance(point_id, int):
            if 0 <= point_id < len(metric_points):
                selected = metric_points[point_id]
    elif meta_type == "stability":
        metric_points = model_entry.get("stability", {}).get("points", [])
        selected = next(
            (entry for entry in metric_points if entry.get("id") == point_id),
            None,
        )
    else:
        selected = system_lookup(model_entry, point_id)
    if not selected:
        return None
    return {"model": model_display, "selection": selected}
