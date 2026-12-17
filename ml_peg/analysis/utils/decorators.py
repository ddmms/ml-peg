"""Fixtures for MLIP results analysis."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
import functools
import json
from json import dump
from pathlib import Path
from typing import Any
import warnings

from dash import dash_table
from matplotlib.ticker import SymmetricalLogLocator
import numpy as np
import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go
import plotly.io as pio

from ml_peg import analysis, models
from ml_peg.analysis.utils.periodic_table import (
    PERIODIC_TABLE_COLS,
    PERIODIC_TABLE_POSITIONS,
    PERIODIC_TABLE_ROWS,
)
from ml_peg.analysis.utils.run_log import logged_configs, model_run_states
from ml_peg.analysis.utils.timeseries import MetricEstimate
from ml_peg.analysis.utils.utils import (
    DENSITY_GRID_SIZE,
    DENSITY_MAX_POINTS_PER_CELL,
    DENSITY_SAMPLE_SEED,
    calc_table_scores,
    dump_json,
    sample_density_grid,
    symlog_transform,
)
from ml_peg.app.utils.plot_helpers import add_parity_line
from ml_peg.app.utils.theory import validate_metric_reference
from ml_peg.app.utils.utils import Thresholds
from ml_peg.models.get_models import get_model_names, load_model_configs

# Figure metadata key recording what each subplot panel is plotted against
PANEL_KEYS_META = "panel_keys"


def plot_parity(
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    hoverdata: dict | Callable[[], dict] | None = None,
    filename: str = "parity.json",
    symbol_by: list | None = None,
    symbol_labels: dict[str, str] | None = None,
    log: bool = False,
    plot_combined: bool = True,
    group_colors: dict[str, str] | None = None,
) -> Callable:
    """
    Plot parity plot of MLIP results against reference data.

    Reference values are plotted on the x-axis, predictions on the y-axis.

    Parameters
    ----------
    title
        Graph title.
    x_label
        Label for the reference (x) axis. Default is `None`.
    y_label
        Label for the predicted (y) axis. Default is `None`.
    hoverdata
        Hover data dictionary, or a callable returning one, called when the plot is
        built. Pass a callable to defer reading calculation outputs until then, so
        the module can be imported without them. Default is `{}`.
    filename
        Filename to save plot as JSON. Default is "parity.json".
    symbol_by
        Per-point list of group values. When provided, each point receives a
        marker symbol based on its group. Colours represent models unless
        ``group_colors`` is supplied. Legend-only traces show each group.
    symbol_labels
        Optional mapping from ``symbol_by`` values to shorter display names
        used in the legend. Values absent from this dict are shown as-is.
    log
        Whether to use log-log axes. When True, the y=x line spans the positive
        data range. Default is False.
    plot_combined
        Whether to combine models in one plot or write a plot per model.
    group_colors
        Optional colour mapping for every group in ``symbol_by``, applied to both
        points and group legend markers. Default preserves model colours.

    Returns
    -------
    Callable
        Decorator to wrap function.

    Notes
    -----
    The wrapped function may also return the optional keys ``pred_err``, a mapping
    of model to error bar half-widths for each prediction, and ``ref_err``, a list of
    error bar half-widths for each reference value. These are plotted as error bars,
    and are not treated as models.
    """

    def plot_parity_decorator(func: Callable) -> Callable:
        """
        Decorate function to plot parity.

        Parameters
        ----------
        func
            Function being wrapped.

        Returns
        -------
        Callable
            Wrapped function.
        """

        @functools.wraps(func)
        def plot_parity_wrapper(*args, **kwargs) -> dict[str, Any]:
            """
            Wrap function to plot parity.

            Parameters
            ----------
            *args
                Arguments to pass to the function being wrapped.
            **kwargs
                Key word arguments to pass to the function being wrapped.

            Returns
            -------
            dict
                Results dictionary.
            """
            results = func(*args, **kwargs)
            ref = results["ref"]
            pred_err = results.get("pred_err", {})
            ref_err = results.get("ref_err")

            hovertemplate = "<b>Ref: </b>%{x}<br>" + "<b>Pred: </b>%{y}<br>"

            hover = hoverdata() if callable(hoverdata) else hoverdata

            customdata = []
            if hover:
                for i, key in enumerate(hover):
                    hovertemplate += f"<b>{key}: </b>%{{customdata[{i}]}}<br>"
                customdata = list(zip(*hover.values(), strict=True))

            fig = go.Figure()
            marker_kwargs = {}
            if symbol_by:
                symbols = ["circle", "square", "diamond", "cross", "x"]
                groups = list(dict.fromkeys(symbol_by))
                group_symbol = {
                    g: symbols[i % len(symbols)] for i, g in enumerate(groups)
                }
                marker_kwargs = {
                    "marker": {"symbol": [group_symbol[g] for g in symbol_by]}
                }
                if group_colors is not None:
                    missing = [group for group in groups if group not in group_colors]
                    if missing:
                        raise ValueError(f"Missing group colours for {missing}")
                    marker_kwargs["marker"]["color"] = [
                        group_colors[group] for group in symbol_by
                    ]

            for mlip, value in results.items():
                if mlip in ("ref", "pred_err", "ref_err"):
                    continue
                error_kwargs = {}
                if mlip in pred_err:
                    error_kwargs["error_y"] = {"type": "data", "array": pred_err[mlip]}
                if ref_err is not None:
                    error_kwargs["error_x"] = {"type": "data", "array": ref_err}
                fig.add_trace(
                    go.Scatter(
                        x=ref,
                        y=value,
                        name=mlip,
                        mode="markers",
                        customdata=customdata,
                        hovertemplate=hovertemplate,
                        **marker_kwargs,
                        **error_kwargs,
                    )
                )

            figures = [(Path(filename), fig)]
            if not plot_combined:
                figures = [
                    (
                        Path(filename).with_stem(f"{Path(filename).stem}_{trace.name}"),
                        go.Figure(data=[trace]),
                    )
                    for trace in fig.data
                ]

            for out, fig in figures:
                # Preserve traces for models not being analysed, before axis limits are
                # calculated from all traces
                fig = merge_saved_traces(fig, out)

                if symbol_by:
                    for group in groups:
                        label = (symbol_labels or {}).get(group, group)
                        fig.add_trace(
                            go.Scatter(
                                x=[None],
                                y=[None],
                                name=label,
                                mode="markers",
                                marker={
                                    "symbol": group_symbol[group],
                                    "color": (group_colors or {}).get(group, "black"),
                                },
                                hoverinfo="skip",
                                legend="legend2",
                                showlegend=True,
                            )
                        )

                # Limits span preserved models as well as those just analysed
                add_parity_line(fig, log=log)

                xaxis = {"title": {"text": x_label}}
                yaxis = {"title": {"text": y_label}}
                if log:
                    xaxis["type"] = "log"
                    yaxis["type"] = "log"

                fig.update_layout(
                    title={"text": title},
                    xaxis=xaxis,
                    yaxis=yaxis,
                )
                if symbol_by:
                    fig.update_layout(
                        legend2={
                            "orientation": "h",
                            "yanchor": "bottom",
                            "y": 1.02,
                            "xanchor": "left",
                            "x": 0,
                        }
                    )

                fig.update_traces()

                # Write to file
                out.parent.mkdir(parents=True, exist_ok=True)
                fig.write_json(out)

            return results

        return plot_parity_wrapper

    return plot_parity_decorator


def cell_to_scatter(
    *,
    filename: str | Path,
    x_label: str | None = None,
    y_label: str | None = None,
    metric_axis_labels: Mapping[str, tuple[str | None, str | None]] | None = None,
    title_template: str = "{model} - {metric}",
) -> Callable:
    """
    Pre-generate scatter plots for each table cell (model-metric pair).

    Use this for benchmarks where each table CELL generates its own scatter plot
    (e.g., clicking MACE's ω_max shows a scatter for that specific model-metric
    pair). For benchmarks where clicking a COLUMN shows all models on one scatter
    (like S24 or OC157), use @plot_parity instead.

    This decorator generates complete Plotly figures during analysis instead of
    saving raw points for the app to process on-the-fly.

    Parameters
    ----------
    filename
        Path where JSON data with pre-made figures will be saved.
    x_label
        Label for the reference (x) axis. Default is None.
    y_label
        Label for the predicted (y) axis. Default is None.
    metric_axis_labels
        Optional mapping from metric key to ``(x_label, y_label)``. This overrides
        the default labels for metrics with different quantities or units.
    title_template
        Template for plot titles with {model} and {metric} placeholders.
        Default is "{model} - {metric}".

    Returns
    -------
    Callable
        Decorator that wraps analysis functions to pre-generate scatter figures.
    """

    def decorator(func: Callable) -> Callable:
        """
        Wrap the decorated callable to pre-generate scatter figures.

        Parameters
        ----------
        func
            Analysis function returning the dataset consumed by the Dash app.

        Returns
        -------
        Callable
            Wrapped function that runs ``func`` and emits Plotly figures.
        """

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            """
            Execute func and generate scatter plots for each model-metric pair.

            Parameters
            ----------
            *args
                Positional arguments forwarded to ``func``.
            **kwargs
                Keyword arguments forwarded to ``func``.

            Returns
            -------
            dict
                The dataset produced by ``func`` (with ``figures`` entries).
            """
            data_bundle = func(*args, **kwargs)

            # Extract metadata
            metric_labels = data_bundle.get("metrics", {})
            models_data = data_bundle.get("models", {})

            # Create figures for each model-metric pair
            for model_name, model_data in models_data.items():
                model_data["figures"] = {}
                metrics_data = model_data.get("metrics", {})

                for metric_key, metric_info in metrics_data.items():
                    points = metric_info.get("points", [])
                    if not points:
                        continue

                    # Extract ref and pred values
                    refs = [p["ref"] for p in points]
                    preds = [p["pred"] for p in points]
                    ids = [p.get("id", "") for p in points]

                    # Build hovertemplate
                    hovertemplate = (
                        "<b>Ref: </b>%{x}<br><b>Pred: </b>%{y}<br>"
                        "<b>ID: </b>%{customdata[0]}<br>"
                    )
                    customdata = [[id_val] for id_val in ids]

                    # Create figure
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=refs,
                            y=preds,
                            mode="markers",
                            customdata=customdata,
                            hovertemplate=hovertemplate,
                            showlegend=False,
                        )
                    )

                    add_parity_line(fig)

                    # Update layout
                    metric_label = metric_labels.get(metric_key, metric_key)
                    title = title_template.format(model=model_name, metric=metric_label)
                    metric_x_label, metric_y_label = (
                        metric_axis_labels.get(metric_key, (x_label, y_label))
                        if metric_axis_labels
                        else (x_label, y_label)
                    )
                    fig.update_layout(
                        title={"text": title},
                        xaxis={"title": {"text": metric_x_label}},
                        yaxis={"title": {"text": metric_y_label}},
                    )

                    # Store figure as JSON-serializable dict
                    model_data["figures"][metric_key] = json.loads(fig.to_json())

            # Preserve figures for models not being analysed
            data_bundle["models"] = merge_saved_models(
                models_data, filename, key="models"
            )

            # Save to file
            Path(filename).parent.mkdir(parents=True, exist_ok=True)
            with open(filename, "w", encoding="utf8") as f:
                dump(data_bundle, f)

            return data_bundle

        return wrapper

    return decorator


def plot_hist(
    *,
    bins: int | dict[str, float] | None = None,
    good: float | None = None,
    bad: float | None = None,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    filename: str | Path,
) -> Callable:
    """
    Plot histogram of MLIP results.

    Parameters
    ----------
    bins
        Bins for histogram. Either int or dictionary
        with start, end, size. Default is None.
    good
        Minimum threshold for good values. Requires bins dict.
        Default is None.
    bad
        Maximum threshold for good values. Requires bins dict.
        Default is None.
    title
        Graph title.
    x_label
        Label for x-axis. Default is `None`.
    y_label
        Label for y axis. Default is `None`.
    filename
        Filename to save plot as JSON.

    Returns
    -------
    Callable
        Decorator to wrap function.
    """

    def plot_hist_decorator(func: Callable) -> Callable:
        """
        Decorate function to plot histogram.

        Parameters
        ----------
        func
            Function being wrapped.

        Returns
        -------
        Callable
            Wrapped function.
        """

        @functools.wraps(func)
        def plot_hist_wrapper(*args, **kwargs) -> dict[str, Any]:
            """
            Wrap function to plot histogram.

            Parameters
            ----------
            *args
                Arguments to pass to the function being wrapped.
            **kwargs
                Key word arguments to pass to the function being wrapped.

            Returns
            -------
            dict
                Results dictionary.
            """
            results = func(*args, **kwargs)

            fig = go.Figure()

            for model_name, hist_data in results.items():
                # Construct bin edges
                if isinstance(bins, dict):
                    edges = np.arange(
                        bins["start"],
                        bins["end"] + bins["size"],
                        bins["size"],
                    )
                else:
                    edges = np.histogram_bin_edges(hist_data, bins=bins)

                # Compute probability density histogram
                counts, edges = np.histogram(hist_data, bins=edges, density=True)

                centres = 0.5 * (edges[:-1] + edges[1:])
                widths = np.diff(edges)

                # Decide colour of each bar
                colours = []
                if good is None or bad is None:
                    colours = ["#276419"] * len(centres)
                else:
                    colours = [
                        "#276419" if good <= c <= bad else "#D73027" for c in centres
                    ]

                fig.add_trace(
                    go.Bar(
                        x=centres,
                        y=counts,
                        width=widths,
                        marker_color=colours,
                        name=model_name,
                    )
                )

            # Preserve traces for models not being analysed
            fig = merge_saved_traces(fig, filename)

            fig.update_layout(
                barmode="overlay",
                title=title,
                xaxis_title=x_label,
                yaxis_title=y_label,
            )

            if isinstance(bins, dict):
                fig.update_xaxes(range=[bins["start"], bins["end"]])

            Path(filename).parent.mkdir(parents=True, exist_ok=True)
            fig.write_json(filename)

            return results

        return plot_hist_wrapper

    return plot_hist_decorator


def plot_scatter(
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    show_line: bool = False,
    show_markers: bool = True,
    hoverdata: dict | None = None,
    horizontal_lines: list[float | dict[str, Any]] | None = None,
    hovertemplate: str | None = None,
    filename: str = "scatter.json",
    highlight_range: dict = None,
) -> Callable:
    """
    Plot scatter plot of MLIP results.

    Parameters
    ----------
    title
        Graph title.
    x_label
        Label for x-axis. Default is `None`.
    y_label
        Label for y-axis. Default is `None`.
    show_line
        Whether to show line between points. Default is False.
    show_markers
        Whether to show markers on the plot. Default is True.
    hoverdata
        Hover data dictionary. Default is `{}`.
    horizontal_lines
        Optional horizontal reference lines. Each entry can be either a float ``y``
        value or a dict with keys ``y`` (required), ``name``, ``color``, ``dash``,
        and ``width``. Default is ``None``.
    hovertemplate
        Base hovertemplate string. Overrides the default reference/prediction
        template. Any ``hoverdata`` keys are appended to it. Default is `None`.
    filename
        Filename to save plot as JSON. Default is "scatter.json".
    highlight_range
        Dictionary of rectangle title and x-axis endpoints.

    Returns
    -------
    Callable
        Decorator to wrap function.

    Notes
    -----
    The wrapped function may also return the optional keys ``x_err`` and ``y_err``,
    each a mapping of trace name (e.g. ``"ref"`` or a model) to error bar half-widths
    for each point. These are plotted as error bars, and are not treated as traces.
    """

    def plot_scatter_decorator(func: Callable) -> Callable:
        """
        Decorate function to plot scatter.

        Parameters
        ----------
        func
            Function being wrapped.

        Returns
        -------
        Callable
            Wrapped function.
        """

        @functools.wraps(func)
        def plot_scatter_wrapper(*args, **kwargs) -> dict[str, Any]:
            """
            Wrap function to plot scatter.

            Parameters
            ----------
            *args
                Arguments to pass to the function being wrapped.
            **kwargs
                Key word arguments to pass to the function being wrapped.

            Returns
            -------
            dict
                Results dictionary.
            """
            results = func(*args, **kwargs)
            dynamic_horizontal_lines: list[float | dict[str, Any]] = []
            if isinstance(results, dict) and "horizontal_lines" in results:
                dynamic = results.pop("horizontal_lines")
                if isinstance(dynamic, list):
                    dynamic_horizontal_lines = dynamic

            template = (
                hovertemplate
                if hovertemplate is not None
                else "<b>Pred: </b>%{x}<br>" + "<b>Ref: </b>%{y}<br>"
            )
            customdata = []
            if hoverdata:
                for i, key in enumerate(hoverdata):
                    template += f"<b>{key}: </b>%{{customdata[{i}]}}<br>"
                customdata = list(zip(*hoverdata.values(), strict=True))

            modes = []
            if show_line:
                modes.append("lines")
            if show_markers:
                modes.append("markers")

            mode = "+".join(modes)

            errors = {
                "error_x": results.get("x_err", {}),
                "error_y": results.get("y_err", {}),
            }

            fig = go.Figure()
            for mlip, value in results.items():
                if mlip in ("x_err", "y_err"):
                    continue
                name = "Reference" if mlip == "ref" else mlip
                error_kwargs = {
                    axis: {"type": "data", "array": err[mlip]}
                    for axis, err in errors.items()
                    if mlip in err
                }
                fig.add_trace(
                    go.Scatter(
                        x=value[0],
                        y=value[1],
                        name=name,
                        mode=mode,
                        customdata=customdata,
                        hovertemplate=template,
                        **error_kwargs,
                    )
                )

                colors = pc.qualitative.Plotly

                if highlight_range:
                    for i, (h_text, range) in enumerate(highlight_range.items()):
                        fig.add_vrect(
                            x0=range[0],
                            x1=range[1],
                            annotation_text=h_text,
                            annotation_position="top",
                            fillcolor=colors[i],
                            opacity=0.25,
                            line_width=0,
                        )

            # Preserve traces for models not being analysed
            fig = merge_saved_traces(fig, filename)

            fig.update_layout(
                title={"text": title},
                xaxis={"title": {"text": x_label}},
                yaxis={"title": {"text": y_label}},
            )

            all_horizontal_lines = (
                list(horizontal_lines or []) + dynamic_horizontal_lines
            )
            for i, line in enumerate(all_horizontal_lines):
                if isinstance(line, dict):
                    if "y" not in line:
                        continue
                    y_val = line["y"]
                    name = line.get("name", "Reference line")
                    color = line.get("color", "red")
                    dash = line.get("dash", "dash")
                    width = line.get("width", 1)
                else:
                    y_val = line
                    name = f"Reference line {i + 1}"
                    color = "red"
                    dash = "dash"
                    width = 1

                fig.add_shape(
                    type="line",
                    xref="paper",
                    yref="y",
                    x0=0,
                    x1=1,
                    y0=y_val,
                    y1=y_val,
                    line={"color": color, "width": width, "dash": dash},
                )
                # Dummy trace to expose the horizontal line in the legend.
                fig.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="lines",
                        name=name,
                        line={"color": color, "width": width, "dash": dash},
                        hoverinfo="skip",
                        showlegend=True,
                    )
                )

            # When horizontal reference lines are present, expand y-limits with
            # padding so an extreme reference line does not sit on the boundary.
            if all_horizontal_lines:

                def _as_finite_float(v: Any) -> float | None:
                    try:
                        out = float(v)
                    except (TypeError, ValueError):
                        return None
                    return out if np.isfinite(out) else None

                # Use plotted traces, rather than results, to include any traces
                # preserved for models not being analysed
                y_values = [
                    y_float
                    for trace in fig.data
                    for y in (trace.y if trace.y is not None else ())
                    for y_float in [_as_finite_float(y)]
                    if y_float is not None
                ]
                y_values.extend(
                    y_float
                    for line in all_horizontal_lines
                    for y_float in [
                        _as_finite_float(
                            line.get("y") if isinstance(line, dict) else line
                        )
                    ]
                    if y_float is not None
                )

                if y_values:
                    y_min, y_max = min(y_values), max(y_values)
                    span = y_max - y_min
                    pad = 0.05 * (span if span > 0 else max(abs(y_min), 1.0))
                    fig.update_yaxes(range=[y_min - pad, y_max + pad])

            fig.update_traces()

            # Write to file
            Path(filename).parent.mkdir(parents=True, exist_ok=True)
            fig.write_json(filename)

            return results

        return plot_scatter_wrapper

    return plot_scatter_decorator


def plot_density_scatter(
    *,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    filename: str = "density_scatter.json",
    colorbar_title: str = "Density",
    grid_size: int = DENSITY_GRID_SIZE,
    max_points_per_cell: int = DENSITY_MAX_POINTS_PER_CELL,
    seed: int = DENSITY_SAMPLE_SEED,
    hover_metadata: dict[str, str] | None = None,
    annotation_metadata: dict[str, str] | None = None,
    point_metadata: dict[str, str] | None = None,
) -> Callable:
    """
    Plot density-coloured parity scatter with legend-based model toggling.

    The decorated function must return a mapping of model name to a dictionary with
    ``ref`` and ``pred`` arrays (and optional ``mae``). Each model is rendered as a
    scatter trace with marker colours indicating local data density.
    Only one model is shown at a time; use the legend to toggle models.

    Parameters
    ----------
    title
        Graph title shown above dropdown. Default is None.
    x_label
        Label for x-axis. Default is None.
    y_label
        Label for y-axis. Default is None.
    filename
        Filename to save plot as JSON. Default is "density_scatter.json".
    colorbar_title
        Title shown next to the density colour bar. Default is "Density".
    grid_size
        Number of bins per axis used to estimate local density. Default is 80.
    max_points_per_cell
        Maximum number of examples plotted per cell to keep renders responsive.
    seed
        Seed for deterministic sub-sampling. Default is 0.
    hover_metadata
        Dictionary mapping metadata keys to display labels for hover tooltips.
        Keys are used to look up values in each point's metadata; labels are shown
        in the hover text. Pass ``None`` (default) to omit additional hover metadata.
    annotation_metadata
        Dictionary mapping metadata keys to display labels for model-level
        annotations (shown in the text box on the plot). Keys are used to look up
        values in the model's metadata dict; labels are shown in the annotation.
        Pass ``None`` (default) to omit additional annotation metadata.
    point_metadata
        Mapping of per-point metadata keys to hover labels. Each model supplies
        matching full-length arrays in ``point_meta``. Values follow sampling order.

    Returns
    -------
    Callable
        Decorator to wrap function.
    """

    def plot_density_decorator(func: Callable) -> Callable:
        """
        Decorate function to plot density scatter.

        Parameters
        ----------
        func
            Function being wrapped.

        Returns
        -------
        Callable
            Wrapped function.
        """

        @functools.wraps(func)
        def plot_density_wrapper(*args, **kwargs) -> dict[str, Any]:
            """
            Wrap function to plot density scatter.

            Parameters
            ----------
            *args
                Arguments to pass to the function being wrapped.
            **kwargs
                Key word arguments to pass to the function being wrapped.

            Returns
            -------
            dict
                Results dictionary.
            """
            results = func(*args, **kwargs)
            if not isinstance(results, dict):
                raise TypeError(
                    "Density plot decorator expects a mapping of model results."
                )

            if not results:
                # Every model failed, or has not been calculated
                warnings.warn("No results provided for density plot.", stacklevel=2)
                return results

            global_min = np.inf
            global_max = -np.inf
            processed = {}
            annotations = {}
            annotation_fields = annotation_metadata or {}
            hover_fields = hover_metadata or {}
            point_fields = point_metadata or {}

            for model in results:
                data = results[model]
                ref_vals = np.asarray(data.get("ref", []), dtype=float)
                pred_vals = np.asarray(data.get("pred", []), dtype=float)
                meta = data.get("meta") or {}

                # Extract annotation metadata values (for text box)
                annotation_values: list[str] = []
                for meta_key in annotation_fields:
                    meta_raw = meta.get(meta_key)
                    annotation_values.append(
                        "n/a" if meta_raw is None else str(meta_raw)
                    )

                # Extract hover metadata values (for tooltips)
                hover_values: list[str] = []
                for meta_key in hover_fields:
                    meta_raw = meta.get(meta_key)
                    hover_values.append("n/a" if meta_raw is None else str(meta_raw))

                sampled_indices = []
                point_meta = data.get("point_meta") or {}
                if pred_vals.size:
                    for key in point_fields:
                        if len(point_meta.get(key, [])) != ref_vals.size:
                            raise ValueError(f"Point metadata {key!r} must match data")

                if ref_vals.size == 0 or pred_vals.size == 0:
                    sampled = ([], [], [])
                else:
                    sampled_indices, sampled_density, _ = sample_density_grid(
                        ref_vals,
                        pred_vals,
                        grid_size=grid_size,
                        max_points_per_cell=max_points_per_cell,
                        seed=seed,
                    )
                    sampled_x = [float(ref_vals[idx]) for idx in sampled_indices]
                    sampled_y = [float(pred_vals[idx]) for idx in sampled_indices]
                    sampled = (sampled_x, sampled_y, sampled_density)
                    # Bound the sampled points, as NaNs are dropped when sampling
                    if sampled_x:
                        global_min = min(global_min, min(sampled_x), min(sampled_y))
                        global_max = max(global_max, max(sampled_x), max(sampled_y))

                # Build annotation text from annotation metadata
                summary_text = ""
                if annotation_fields:
                    summary_text = " | ".join(
                        f"{label}: {value}"
                        for value, label in zip(
                            annotation_values, annotation_fields.values(), strict=True
                        )
                    )
                annotations[model] = {
                    "text": f"{model}" + (f" | {summary_text}" if summary_text else ""),
                    "xref": "paper",
                    "yref": "paper",
                    "x": 0.02,
                    "y": 0.98,
                    "showarrow": False,
                    "bgcolor": "rgba(255,255,255,0.8)",
                    "bordercolor": "rgba(0,0,0,0.3)",
                    "borderpad": 4,
                }
                processed[model] = {
                    "samples": sampled,
                    "customdata": [
                        [density, *[point_meta[key][i] for key in point_fields]]
                        for i, density in zip(sampled_indices, sampled[2], strict=True)
                    ],
                    "counts": len(ref_vals),
                    "meta": hover_values if hover_fields else None,
                }

            fig = go.Figure()
            hover_lines = [
                "<b>Reference:</b> %{x:.3f}",
                "<b>Predicted:</b> %{y:.3f}",
                "<b>Density:</b> %{customdata[0]:.0f}",
            ]
            for idx, label in enumerate(point_fields.values(), start=1):
                hover_lines.append(f"<b>{label}:</b> %{{customdata[{idx}]}}")
            if hover_fields:
                for idx, label in enumerate(hover_fields.values()):
                    hover_lines.append(f"<b>{label}:</b> %{{meta[{idx}]}}")
            hovertemplate = "<br>".join(hover_lines) + "<extra></extra>"

            for model in results:
                sample_x, sample_y, density = processed[model]["samples"]
                fig.add_trace(
                    go.Scattergl(
                        x=sample_x,
                        y=sample_y,
                        mode="markers",
                        name=model,
                        marker={
                            "size": 6,
                            "color": density,
                            "colorscale": "Viridis",
                            "showscale": True,
                            "colorbar": {"title": colorbar_title},
                        },
                        customdata=processed[model]["customdata"] or None,
                        meta=processed[model]["meta"],
                        hovertemplate=hovertemplate,
                    )
                )

            # Preserve traces, and their annotations, for models not being analysed
            if analysis.update_results:
                saved_fig = load_saved_figure(filename)
                saved_traces = get_saved_traces(saved_fig, filename)
                if saved_traces:
                    # Saved annotations are stored in the same order as saved models
                    saved_meta = saved_fig.layout.meta or {}
                    saved_annotations = dict(
                        zip(
                            saved_meta.get("models", []),
                            saved_meta.get("annotations", []),
                            strict=False,
                        )
                    )
                    annotations = saved_annotations | annotations
                    fig = go.Figure(
                        data=order_traces(list(fig.data) + saved_traces),
                        layout=fig.layout,
                    )
                    for trace in saved_traces:
                        for values in (trace.x, trace.y):
                            if values is None:
                                continue
                            # Non-finite values are saved as null, and read back as None
                            coords = np.asarray(values, dtype=float)
                            coords = coords[np.isfinite(coords)]
                            if coords.size == 0:
                                continue
                            global_min = min(global_min, coords.min())
                            global_max = max(global_max, coords.max())

            # Only show the first model, with the remainder toggled via the legend
            for idx, trace in enumerate(fig.data):
                trace.visible = idx == 0

            if not np.isfinite(global_min) or not np.isfinite(global_max):
                global_min, global_max = 0.0, 1.0

            padding = 0.05 * (
                global_max - global_min if global_max != global_min else 1.0
            )
            line_start = global_min - padding
            line_end = global_max + padding

            add_parity_line(
                fig,
                lims=[line_start, line_end],
                line={"color": "black", "dash": "dash"},
            )

            # Store all annotations and model order in layout meta so consumers
            # can swap annotation text when filtering per-model on the frontend.
            # Models without an annotation are excluded, to keep both lists aligned.
            plotted_models = [
                trace.name for trace in fig.data if trace.name in annotations
            ]
            ordered_annotations = [annotations[model] for model in plotted_models]
            layout_meta = {
                "annotations": ordered_annotations,
                "models": plotted_models,
            }

            fig.update_layout(
                title={"text": title} if title else None,
                xaxis={"title": {"text": x_label}},
                yaxis={"title": {"text": y_label}},
                annotations=[ordered_annotations[0]] if ordered_annotations else [],
                meta=layout_meta,
                showlegend=True,
                legend_title_text="Model",
            )

            Path(filename).parent.mkdir(parents=True, exist_ok=True)
            fig.write_json(filename)
            return results

        return plot_density_wrapper

    return plot_density_decorator


def plot_violin(
    *,
    title: str | None = None,
    y_label: str | None = None,
    hoverdata: dict[str, list] | None = None,
    filename: str = "violin.json",
    threshold: float | None = None,
    threshold_label: str | None = None,
) -> Callable:
    """
    Plot overlapping violin distributions of per-model value lists.

    The decorated function must return a mapping of model name to a list of
    numeric values (NaNs are silently ignored).

    Parameters
    ----------
    title
        Graph title. Default is None.
    y_label
        Label for y-axis. Default is None.
    hoverdata
        Hover data dictionary mapping field names to lists of values, aligned
        with the per-structure value lists. NaN entries are filtered in sync
        with the value lists. Default is None.
    filename
        Filename to save plot as JSON. Default is "violin.json".
    threshold
        Value at which to draw a dashed line across the distributions, for metrics
        with a pass/fail criterion. Default is None, drawing no line.
    threshold_label
        Label annotating the threshold line. Default is None, labelling it with
        `threshold`.

    Returns
    -------
    Callable
        Decorator to wrap function.
    """

    def plot_violin_decorator(func: Callable) -> Callable:
        """
        Decorate function to plot violin.

        Parameters
        ----------
        func
            Function being wrapped.

        Returns
        -------
        Callable
            Wrapped function.
        """

        @functools.wraps(func)
        def plot_violin_wrapper(*args, **kwargs) -> dict[str, Any]:
            """
            Wrap function to plot violin.

            Parameters
            ----------
            *args
                Arguments to pass to the function being wrapped.
            **kwargs
                Key word arguments to pass to the function being wrapped.

            Returns
            -------
            dict
                Results dictionary.
            """
            results = func(*args, **kwargs)

            hovertemplate = None
            if hoverdata:
                hovertemplate = f"<b>{y_label or 'Value'}:</b> %{{y:.4f}}<br>"
                for i, key in enumerate(hoverdata):
                    hovertemplate += f"<b>{key}:</b> %{{customdata[{i}]}}<br>"
                hovertemplate += "<extra></extra>"

            fig = go.Figure()
            for model_name, values in results.items():
                mask = [v is not None and not np.isnan(v) for v in values]
                filtered = [v for v, m in zip(values, mask, strict=True) if m]

                customdata = None
                if hoverdata:
                    filtered_cols = [
                        [v for v, m in zip(col, mask, strict=True) if m]
                        for col in hoverdata.values()
                    ]
                    customdata = (
                        list(zip(*filtered_cols, strict=True))
                        if filtered_cols
                        else None
                    )

                fig.add_trace(
                    go.Violin(
                        y=filtered,
                        name=model_name,
                        points="all",
                        jitter=0.05,
                        box_visible=True,
                        meanline_visible=True,
                        opacity=0.6,
                        customdata=customdata,
                        hovertemplate=hovertemplate,
                    )
                )

            # Preserve traces for models not being analysed
            fig = merge_saved_traces(fig, filename)

            fig.update_layout(
                title={"text": title},
                yaxis={"title": {"text": y_label}},
            )

            if threshold is not None:
                fig.add_hline(
                    y=threshold,
                    line_dash="dash",
                    line_color="#d62728",
                    annotation_text=threshold_label or f"threshold = {threshold}",
                    annotation_position="top right",
                )

            Path(filename).parent.mkdir(parents=True, exist_ok=True)
            fig.write_json(filename)

            return results

        return plot_violin_wrapper

    return plot_violin_decorator


def label_colours(
    values: np.ndarray, colorscale: str, zmin: float, zmax: float
) -> list[str]:
    """
    Get a label colour that stays readable on each heatmap cell.

    Parameters
    ----------
    values
        Plotted values of the cells, ``nan`` for cells without a value.
    colorscale
        Plotly colourscale name of the heatmap.
    zmin, zmax
        Colour scale limits.

    Returns
    -------
    list[str]
        ``"white"`` on dark cells, ``"black"`` otherwise.
    """
    scale = pc.get_colorscale(colorscale)
    span = zmax - zmin if zmax > zmin else 1.0
    colours = []
    for value in values:
        if not np.isfinite(value):
            colours.append("black")
            continue
        fraction = float(np.clip((value - zmin) / span, 0, 1))
        red, green, blue = pc.unlabel_rgb(pc.sample_colorscale(scale, fraction)[0])
        # Relative luminance of the cell colour (ITU-R BT.709 weights)
        luminance = (0.2126 * red + 0.7152 * green + 0.0722 * blue) / 255
        colours.append("white" if luminance < 0.45 else "black")
    return colours


def plot_periodic_table(
    title: str | None = None,
    colorbar_title: str | None = None,
    hoverdata: dict[str, dict[str, Any]] | None = None,
    filename: str = "periodic_table.json",
    colorscale: str = "Viridis",
    zmin: float | None = None,
    zmax: float | None = None,
    symlog_scale: float | None = None,
    value_format: str | None = None,
) -> Callable:
    """
    Plot a periodic-table heatmap for element-wise metrics.

    Parameters
    ----------
    title
        Plot title.
    colorbar_title
        Label for the colour bar.
    hoverdata
        Optional mapping of hover labels to element-wise values.
    filename
        Output filename for the JSON figure.
    colorscale
        Plotly colourscale name. Default is ``"Viridis"``.
    zmin, zmax
        Optional colour scale limits. If not provided, they are inferred from the data.
    symlog_scale
        If set, colours are mapped symmetrically logarithmically, with this magnitude
        setting the width of the near-linear region about zero. Typically the "good"
        threshold for the metric, so values scoring as good stay near the midpoint,
        while outliers remain distinguishable instead of saturating the scale.
        The colour bar is labelled in the original units. Default is `None`,
        corresponding to a linear scale.
    value_format
        Optional format specification, such as ``".0f"``, to print each element's
        value below its symbol. Default is None, showing values only on hover.

    Returns
    -------
    Callable
        Decorator to wrap function returning element-value mappings.
    """

    def plot_periodic_table_decorator(func: Callable) -> Callable:
        """
        Decorate function to produce periodic-table heatmap.

        Parameters
        ----------
        func
            Function returning mapping of element symbols to numeric values.

        Returns
        -------
        Callable
            Wrapped function.
        """

        @functools.wraps(func)
        def plot_periodic_table_wrapper(*args, **kwargs) -> dict[str, float]:
            """
            Wrap function to render periodic-table figure.

            Parameters
            ----------
            *args
                Positional arguments forwarded to ``func``.
            **kwargs
                Keyword arguments forwarded to ``func``.

            Returns
            -------
            dict[str, float]
                Element-value mapping returned by ``func``.
            """
            values = func(*args, **kwargs)

            grid = np.full((PERIODIC_TABLE_ROWS, PERIODIC_TABLE_COLS), np.nan)
            hover_grid = np.full_like(grid, "", dtype=object)
            text_grid = np.full_like(grid, "", dtype=object)

            for element, value in values.items():
                position = PERIODIC_TABLE_POSITIONS.get(element)
                if position is None:
                    continue
                row, col = position
                grid[row, col] = value

                hover_parts = [f"{element}"]
                if value is not None and not np.isnan(value):
                    hover_parts.append(f"Value: {value:.4g}")

                if hoverdata:
                    for label, mapping in hoverdata.items():
                        extra = mapping.get(element)
                        if extra is None:
                            continue
                        hover_parts.append(f"{label}: {extra}")

                hover_grid[row, col] = "<br>".join(hover_parts)
                text_grid[row, col] = element
                if (
                    value_format is not None
                    and value is not None
                    and not np.isnan(value)
                ):
                    text_grid[row, col] += (
                        f"<br><span style='font-size:9px'>{value:{value_format}}</span>"
                    )

            colorbar = {"title": colorbar_title}
            plot_min, plot_max = zmin, zmax
            if symlog_scale is not None:
                if symlog_scale <= 0:
                    raise ValueError("`symlog_scale` must be positive")

                if plot_min is None or plot_max is None:
                    # Fall back to the linear threshold if every value is missing
                    finite = np.abs(grid[np.isfinite(grid)])
                    data_limit = finite.max() if finite.size else symlog_scale
                    plot_min = -data_limit if plot_min is None else plot_min
                    plot_max = data_limit if plot_max is None else plot_max

                # Label each decade of the colour bar, within the plotted range
                limit = max(abs(plot_min), abs(plot_max))
                locator = SymmetricalLogLocator(
                    linthresh=symlog_scale, base=10, subs=[1.0, 3.0]
                )
                ticks = sorted(
                    tick
                    for tick in locator.tick_values(-limit, limit)
                    if abs(tick) <= limit
                )
                colorbar["tickvals"] = symlog_transform(np.array(ticks), symlog_scale)
                colorbar["ticktext"] = [f"{tick:g}" for tick in ticks]

                grid = symlog_transform(grid, symlog_scale)
                plot_min, plot_max = symlog_transform(
                    np.array([plot_min, plot_max]), symlog_scale
                )

            fig = go.Figure(
                data=go.Heatmap(
                    z=grid,
                    x=np.arange(PERIODIC_TABLE_COLS),
                    y=np.arange(PERIODIC_TABLE_ROWS),
                    text=hover_grid,
                    hovertemplate="%{text}<extra></extra>",
                    colorscale=colorscale,
                    colorbar=colorbar,
                    showscale=True,
                    zmin=plot_min,
                    zmax=plot_max,
                )
            )

            # Overlay element symbols
            xs, ys, labels = [], [], []
            for element, (row, col) in PERIODIC_TABLE_POSITIONS.items():
                xs.append(col)
                ys.append(row)
                labels.append(text_grid[row, col] or element)

            # Without limits, Plotly spans the colour scale over the finite values
            finite = grid[np.isfinite(grid)]
            if plot_min is not None:
                colour_min = plot_min
            else:
                colour_min = finite.min() if finite.size else 0
            if plot_max is not None:
                colour_max = plot_max
            else:
                colour_max = finite.max() if finite.size else 1
            colours = label_colours(
                grid[ys, xs], colorscale, float(colour_min), float(colour_max)
            )

            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="text",
                    text=labels,
                    textfont={"size": 12, "color": colours},
                    hoverinfo="skip",
                )
            )

            fig.update_layout(
                title={"text": title},
                xaxis={
                    "visible": False,
                    "range": [-0.5, PERIODIC_TABLE_COLS - 0.5],
                    "fixedrange": True,
                },
                yaxis={
                    "visible": False,
                    "autorange": "reversed",
                    "range": [-0.5, PERIODIC_TABLE_ROWS - 0.5],
                    "fixedrange": True,
                },
                margin={"l": 10, "r": 10, "t": 40, "b": 10},
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )

            Path(filename).parent.mkdir(parents=True, exist_ok=True)
            fig.write_json(filename)
            return values

        return plot_periodic_table_wrapper

    return plot_periodic_table_decorator


def render_periodic_table_grid(
    title: str,
    filename_stem: str | Path,
    plot_cell: Callable[[Any, str], bool],
    *,
    figsize: tuple[float, float] | None = None,
    formats: tuple[str, ...] = ("svg", "pdf"),
    rows: int = PERIODIC_TABLE_ROWS,
    cols: int = PERIODIC_TABLE_COLS,
    suptitle_kwargs: dict[str, Any] | None = None,
) -> None:
    """
    Render a periodic-table grid where each element's subplot is custom drawn.

    Parameters
    ----------
    title
        Figure title displayed above the grid.
    filename_stem
        Base path for the output files (without extension).
    plot_cell
        Callable receiving ``(axis, element)``; should draw the subplot and
        return ``True`` when content was rendered.
    figsize
        Optional Matplotlib figure size. Defaults to a size proportional to the
        table geometry.
    formats
        Iterable of file extensions to emit (``"svg"``, ``"pdf"``, etc.).
    rows, cols
        Grid dimensions. Defaults to the standard periodic table layout.
    suptitle_kwargs
        Extra keyword arguments forwarded to ``fig.suptitle``.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=figsize or (cols * 1.5, rows * 1.2),
        constrained_layout=True,
    )
    axes = axes.reshape(rows, cols)

    for r in range(rows):
        for c in range(cols):
            axes[r, c].axis("off")

    for element, (row, col) in PERIODIC_TABLE_POSITIONS.items():
        ax = axes[row, col]
        rendered = False
        try:
            ax.axis("on")
            rendered = bool(plot_cell(ax, element))
        except Exception:
            rendered = False
        if not rendered:
            ax.axis("off")

    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c]
            if ax.get_visible() and not ax.has_data():
                ax.axis("off")

    fig.suptitle(title, **(suptitle_kwargs or {}))

    base_path = Path(filename_stem)
    base_path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(base_path.with_suffix(f".{fmt}"), format=fmt)
    plt.close(fig)


def periodic_curve_gallery(
    *,
    curve_dir: Path,
    periodic_dir: Path | None = None,
    overview_title: str | None = None,
    overview_formats: tuple[str, ...] = (),
    overview_figsize: tuple[float, float] | None = (36, 20),
    overview_suptitle: dict[str, Any] | None = None,
    focus_title_template: str | None = None,
    focus_formats: tuple[str, ...] = (),
    focus_figsize: tuple[float, float] = (30, 15),
    focus_dpi: int = 200,
    pair_column: str = "pair",
    element1_column: str = "element_1",
    element2_column: str = "element_2",
    distance_column: str = "distance",
    energy_column: str = "energy",
    pair_separator: str = "-",
    series_columns: dict[str, str] | None = None,
    scalar_columns: dict[str, str] | None = None,
    x_ticks: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0),
    y_ticks: tuple[float, ...] = (-20.0, -10.0, 0.0, 10.0, 20.0),
    x_range: tuple[float, float] = (0.0, 6.0),
    y_range: tuple[float, float] = (-20.0, 20.0),
) -> Callable:
    """
    Decorate a fixture that returns per-model curve data to persist gallery assets.

    Parameters
    ----------
    curve_dir
        Directory where per-pair JSON payloads will be written per model.
    periodic_dir
        Optional directory for periodic-table overviews and per-element figures. When
        omitted, only the curve payloads are written.
    overview_title
        Format string used for the overview title (receives ``model`` keyword). Ignored
        if ``overview_formats`` is empty.
    overview_formats
        File formats to emit for overview figure. Empty tuple disables overview output.
    overview_figsize
        Matplotlib figsize for the overview grid.
    overview_suptitle
        Additional kwargs passed to ``fig.suptitle`` for overview.
    focus_title_template
        Format string for per-element focus plots (receives ``element`` and ``model``).
        Set to ``None`` to disable focus figures.
    focus_formats
        File formats for per-element focus plots. Empty tuple disables focus output.
    focus_figsize
        Matplotlib figsize for focus plots.
    focus_dpi
        DPI for per-element focus images.
    pair_column, element1_column, element2_column, distance_column, energy_column
        Column names describing the curve data.
    pair_separator
        Separator used between elements within the ``pair`` column.
    series_columns
        Mapping of payload keys to column names whose values should be serialised
        as sequences.
    scalar_columns
        Mapping of payload keys to column names serialised as scalars.
    x_ticks, y_ticks
        Tick locations for the plots.
    x_range, y_range
        Axis limits for the plots.

    Returns
    -------
    Callable
        Decorator that wraps a callable returning model/dataframe mappings and
        emits the associated gallery assets.
    """
    curve_dir = Path(curve_dir)
    periodic_dir = Path(periodic_dir) if periodic_dir else None

    default_series = {"distance": distance_column, "energy": energy_column}
    if series_columns:
        default_series.update(series_columns)

    default_scalars = {"element_1": element1_column, "element_2": element2_column}
    if scalar_columns:
        default_scalars.update(scalar_columns)

    def _sorted_pair(frame: pd.DataFrame) -> pd.DataFrame:
        """
        Return distance-sorted samples with duplicate distances removed.

        Parameters
        ----------
        frame
            Dataframe containing at least the ``distance`` column.

        Returns
        -------
        pd.DataFrame
            Frame sorted by distance with only unique distance entries.
        """
        return frame.sort_values(distance_column).drop_duplicates(distance_column)

    def _plot_curve(ax, pair_frame: pd.DataFrame) -> bool:
        """
        Plot a distance-energy curve on the supplied axes.

        Parameters
        ----------
        ax
            Matplotlib axes the curve is plotted onto.
        pair_frame
            Dataframe containing the curve samples.

        Returns
        -------
        bool
            ``True`` when data was plotted, otherwise ``False``.
        """
        if pair_frame.empty or energy_column not in pair_frame:
            return False
        ordered = _sorted_pair(pair_frame)
        if ordered.empty:
            return False
        x = ordered[distance_column].to_numpy()
        y = ordered[energy_column].to_numpy()
        if x.size == 0:
            return False
        shift = y[-1]
        y_shifted = y - shift
        ax.plot(x, y_shifted, linewidth=1, color="tab:blue", zorder=1)
        ax.axhline(0, color="lightgray", linewidth=0.6, zorder=0)
        ax.set_facecolor("white")
        ax.set_xlim(*x_range)
        ax.set_ylim(*y_range)
        ax.set_xticks(x_ticks)
        ax.set_yticks(y_ticks)
        ax.tick_params(labelsize=7, length=2, pad=1)
        return True

    def _write_curve_payloads(model_name: str, frame: pd.DataFrame) -> None:
        """
        Serialise per-pair JSON payloads for the Dash callbacks.

        Parameters
        ----------
        model_name
            Name of the model associated with ``frame``.
        frame
            Dataframe containing all pair samples for the model.
        """
        model_curve_dir = curve_dir / model_name
        model_curve_dir.mkdir(parents=True, exist_ok=True)
        for pair, group in frame.groupby(pair_column):
            ordered = _sorted_pair(group)
            payload: dict[str, Any] = {"pair": str(pair)}
            for key, column in default_scalars.items():
                if column in ordered:
                    payload[key] = ordered[column].iloc[0]
            for key, column in default_series.items():
                if column in ordered:
                    payload[key] = ordered[column].tolist()
            dump_json(payload, model_curve_dir / f"{pair}.json")

    def _render_overview(model_name: str, frame: pd.DataFrame) -> bool:
        """
        Render the homonuclear overview grid for ``model_name``.

        Parameters
        ----------
        model_name
            Name of the model whose overview is drawn.
        frame
            Dataframe containing all pair data for the model.

        Returns
        -------
        bool
            ``True`` when at least one curve was plotted.
        """

        def plot_cell(ax, element: str) -> bool:
            """
            Plot a single homonuclear curve in the periodic-table grid.

            Parameters
            ----------
            ax
                Matplotlib axes for the subplot.
            element
                Chemical symbol identifying the homonuclear pair.

            Returns
            -------
            bool
                ``True`` if data existed for the element.
            """
            pair_label = f"{element}{pair_separator}{element}"
            pair_frame = frame[frame[pair_column] == pair_label]
            rendered = _plot_curve(ax, pair_frame)
            if rendered:
                depth = float(
                    pair_frame[energy_column].min()
                    if energy_column in pair_frame
                    else 0.0
                )
                ax.text(
                    0.02,
                    0.95,
                    f"{element}\n{depth:.2f} eV",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8,
                    fontweight="bold",
                )
            return rendered

        render_periodic_table_grid(
            title=overview_title.format(model=model_name),
            filename_stem=periodic_dir / model_name / "overview",
            plot_cell=plot_cell,
            figsize=overview_figsize,
            formats=overview_formats,
            suptitle_kwargs=overview_suptitle,
        )
        return True

    def _render_focus(
        model_name: str,
        frame: pd.DataFrame,
        element: str,
        output_path: Path,
    ) -> bool:
        """
        Render per-element heteronuclear plots for a selected ``element``.

        Parameters
        ----------
        model_name
            Model identifier used in titles.
        frame
            Dataframe containing all pairs for the model.
        element
            Element symbol to highlight.
        output_path
            Destination path for the rendered figure.

        Returns
        -------
        bool
            ``True`` if any curve was drawn.
        """
        import matplotlib.pyplot as plt

        pair_groups: dict[str, pd.DataFrame] = {}
        for pair, group in frame.groupby(pair_column):
            try:
                first, second = str(pair).split(pair_separator)
            except ValueError:
                continue
            if element not in {first, second}:
                continue
            other = second if first == element else first
            pair_groups[other] = _sorted_pair(group)

        if not pair_groups:
            return False

        fig, axes = plt.subplots(
            PERIODIC_TABLE_ROWS,
            PERIODIC_TABLE_COLS,
            figsize=focus_figsize,
            constrained_layout=True,
        )
        axes = axes.reshape(PERIODIC_TABLE_ROWS, PERIODIC_TABLE_COLS)
        for ax in axes.ravel():
            ax.axis("off")

        has_data = False
        for other, (row, col) in PERIODIC_TABLE_POSITIONS.items():
            pair_frame = pair_groups.get(other)
            if pair_frame is None or pair_frame.empty:
                continue
            ax = axes[row, col]
            ax.axis("on")
            rendered = _plot_curve(ax, pair_frame)
            if not rendered:
                ax.axis("off")
                continue
            shift = float(
                pair_frame[energy_column].to_numpy()[-1]
                if energy_column in pair_frame and not pair_frame.empty
                else 0.0
            )
            ax.set_title(
                f"{element}-{other}, shift: {shift:.4f}",
                fontsize=8,
            )
            if other == element:
                for spine in ax.spines.values():
                    spine.set_edgecolor("crimson")
                    spine.set_linewidth(2)
            has_data = True

        if not has_data:
            plt.close(fig)
            return False

        if focus_title_template:
            fig.suptitle(
                focus_title_template.format(element=element, model=model_name),
                fontsize=22,
                fontweight="bold",
            )
        fig.savefig(output_path, format=output_path.suffix.lstrip("."), dpi=focus_dpi)
        plt.close(fig)
        return True

    def periodic_curve_gallery_decorator(func: Callable) -> Callable:
        """
        Wrap the supplied callable to emit gallery assets on invocation.

        Parameters
        ----------
        func
            Callable returning a mapping of model names to dataframes.

        Returns
        -------
        Callable
            Wrapped callable that additionally persists gallery assets.
        """

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            """
            Execute the wrapped callable and persist curve/plot assets.

            Parameters
            ----------
            *args
                Positional arguments forwarded to ``func``.
            **kwargs
                Keyword arguments forwarded to ``func``.

            Returns
            -------
            dict[str, pd.DataFrame]
                Mapping produced by the original callable.
            """
            model_frames = func(*args, **kwargs) or {}
            if not isinstance(model_frames, dict):
                raise TypeError(
                    "periodic_curve_gallery expects the wrapped function to return "
                    "a mapping of model names to pandas.DataFrame instances."
                )

            curve_dir.mkdir(parents=True, exist_ok=True)
            if periodic_dir:
                periodic_dir.mkdir(parents=True, exist_ok=True)

            for model_name, frame in model_frames.items():
                if frame is None or frame.empty:
                    continue
                _write_curve_payloads(model_name, frame)

                # Skip image/manifest generation when no formats are requested or
                # when no periodic_dir is supplied.
                if not periodic_dir or (
                    not overview_formats
                    and not (focus_title_template and focus_formats)
                ):
                    continue

                model_periodic_dir = periodic_dir / model_name
                model_periodic_dir.mkdir(parents=True, exist_ok=True)
                elements_dir = model_periodic_dir / "elements"
                elements_dir.mkdir(parents=True, exist_ok=True)

                manifest: dict[str, Any] = {"elements": {}}
                if overview_formats:
                    overview_rendered = _render_overview(model_name, frame)
                    if overview_rendered:
                        manifest["overview"] = f"overview.{overview_formats[0]}"

                if focus_title_template and focus_formats:
                    available_elements: set[str] = set()
                    if element1_column in frame:
                        available_elements |= {
                            str(e)
                            for e in frame[element1_column].dropna().astype(str)
                            if e
                        }
                    if element2_column in frame:
                        available_elements |= {
                            str(e)
                            for e in frame[element2_column].dropna().astype(str)
                            if e
                        }
                    available_elements = sorted(available_elements)
                    extension = focus_formats[0]
                    for element in available_elements:
                        output_path = elements_dir / f"{element}.{extension}"
                        if _render_focus(model_name, frame, element, output_path):
                            manifest["elements"][element] = (
                                f"elements/{element}.{extension}"
                            )

                manifest_path = model_periodic_dir / "manifest.json"
                with manifest_path.open("w", encoding="utf8") as fh:
                    json.dump(manifest, fh, indent=2)

            return model_frames

        return wrapper

    return periodic_curve_gallery_decorator


def get_updated_models() -> set[str]:
    """
    Get models being analysed by the current run.

    Returns
    -------
    set[str]
        Names of models selected for the current run. Saved results for all other
        models are preserved when updating.
    """
    return set(get_model_names(models.current_models))


def get_preserved_models() -> set[str]:
    """
    Get models whose saved results are preserved by the current run.

    Returns
    -------
    set[str]
        Names of all models that are not being analysed. Models that are no longer
        defined in models.yml are excluded, as they cannot be displayed by the app.
    """
    return set(get_model_names()) - get_updated_models()


def warn_dropped_models(dropped_models: Iterable[str], filename: str | Path) -> None:
    """
    Warn that saved results will be removed when rewriting a file.

    Results can only be preserved for models defined in the models file used by the
    current run, so results saved for any other model are lost when the file is
    rewritten.

    Parameters
    ----------
    dropped_models
        Names of models with saved results that cannot be preserved.
    filename
        Filename of the file being rewritten.
    """
    dropped = sorted(set(dropped_models))
    if not dropped:
        return

    warnings.warn(
        f"Saved results for {', '.join(dropped)} will be removed from {filename}. "
        "Only models defined in the models file used by the current run can be "
        "preserved, so add these models to it to keep their results.",
        stacklevel=3,
    )


def _is_missing(value: Any) -> bool:
    """
    Check whether a table value is a placeholder for a missing result.

    Parameters
    ----------
    value
        Value to check.

    Returns
    -------
    bool
        Whether the value is `None` or NaN.
    """
    return value is None or (isinstance(value, float) and np.isnan(value))


def warn_unused_results(
    metrics_data: list[dict[str, Any]],
    run_states: dict[str, dict[str, str]],
    filename: str | Path,
) -> None:
    """
    Warn that a model's completed calculations produced nothing for a table.

    Analyses fill in a placeholder for every file they cannot read, so a model
    whose outputs are missing or unreadable is otherwise silently blank. Only
    models logged as having completed are reported, as a model that failed, or was
    never run, is expected to have no results.

    Parameters
    ----------
    metrics_data
        Table rows built for each model.
    run_states
        State of each model's calculations, keyed by model name.
    filename
        Filename of the table being written.
    """
    unused = sorted(
        str(row["id"])
        for row in metrics_data
        if run_states.get(str(row["id"]), {}).get("state") == "completed"
        and all(
            _is_missing(value)
            for key, value in row.items()
            if key not in ("MLIP", "id")
        )
    )
    if not unused:
        return

    warnings.warn(
        f"Calculations completed for {', '.join(unused)}, but produced no results "
        f"for {filename}. Their outputs may be missing, unreadable, or named "
        "differently than the analysis expects.",
        stacklevel=3,
    )


def order_models(model_data: dict[str, Any]) -> dict[str, Any]:
    """
    Order models to match the model registry, keeping unrecognised models last.

    Parameters
    ----------
    model_data
        Mapping of model name to its data.

    Returns
    -------
    dict[str, Any]
        `model_data`, in the order models are defined in models.yml, followed by any
        remaining models in their original order.
    """
    model_order = get_model_names()
    ordered = [model for model in model_order if model in model_data]
    ordered += [model for model in model_data if model not in set(model_order)]

    return {model: model_data[model] for model in ordered}


def get_model_colour(model: str, colours: Sequence[str]) -> str:
    """
    Get the colour of a model, based on its position in the model registry.

    Colours must not be assigned by the order models are plotted, as this depends on
    the models being analysed, so would be reused by preserved traces when updating.

    Parameters
    ----------
    model
        Model to get the colour of.
    colours
        Colours to choose from, in order.

    Returns
    -------
    str
        Colour of `model`. Models not defined in models.yml share the colour
        following those of all defined models.
    """
    model_order = get_model_names()
    index = model_order.index(model) if model in model_order else len(model_order)

    return colours[index % len(colours)]


def load_saved_models(filename: str | Path, key: str | None = None) -> dict[str, Any]:
    """
    Load per-model data of a previously saved data bundle.

    Parameters
    ----------
    filename
        Filename of the saved data bundle.
    key
        Key of the saved data bundle holding per-model data. Default is `None`,
        corresponding to the data bundle itself being keyed by model.

    Returns
    -------
    dict[str, Any]
        Mapping of model name to its saved data. Empty if the data bundle has not
        been saved previously.
    """
    bundle_path = Path(filename)
    if not bundle_path.exists():
        print(f"No existing data found at {bundle_path}. Building new data.")
        return {}

    with bundle_path.open() as fp:
        saved_bundle = json.load(fp)

    return saved_bundle if key is None else saved_bundle.get(key, {})


def merge_saved_models(
    model_data: dict[str, Any], filename: str | Path, key: str | None = None
) -> dict[str, Any]:
    """
    Add data for models that are not being analysed from a saved data bundle.

    Parameters
    ----------
    model_data
        Mapping of model name to data built from the current analysis run.
    filename
        Filename of the saved data bundle.
    key
        Key of the saved data bundle holding per-model data. Default is `None`,
        corresponding to the data bundle itself being keyed by model.

    Returns
    -------
    dict[str, Any]
        `model_data`, including data preserved from the saved data bundle.
        `model_data` is returned unchanged if tables and plots are not being updated.
    """
    if not analysis.update_results:
        return model_data

    saved_models = load_saved_models(filename, key)
    preserved_models = get_preserved_models()
    preserved = {
        model: data for model, data in saved_models.items() if model in preserved_models
    }

    # Saved data keyed by an analysed model is preserved by the current run, so only
    # warn if no saved data can be matched to any model at all
    model_names = set(get_model_names())
    unmatched = saved_models.keys().isdisjoint(model_names)

    warn_dropped_models(saved_models.keys() - model_names, filename)

    if saved_models and preserved_models and not preserved and unmatched:
        warnings.warn(
            f"No data to preserve found in {filename}. Data is matched to models by "
            "name, so results for models not being analysed will be lost if the data "
            "is keyed differently.",
            stacklevel=2,
        )

    return order_models(preserved | model_data)


def load_saved_figure(filename: str | Path) -> go.Figure | None:
    """
    Load a previously saved figure.

    Parameters
    ----------
    filename
        Filename of the saved figure.

    Returns
    -------
    go.Figure | None
        Saved figure, or `None` if the figure has not been saved previously.
    """
    plot_path = Path(filename)
    if not plot_path.exists():
        print(f"No existing plot found at {plot_path}. Building new plot.")
        return None

    return pio.read_json(plot_path)


def get_saved_traces(
    saved_fig: go.Figure | None, filename: str | Path
) -> list[go.Trace]:
    """
    Get traces of models that are not being analysed by the current run.

    Traces without a model name, such as parity lines, are excluded, as these are
    rebuilt for every run.

    Parameters
    ----------
    saved_fig
        Previously saved figure, or `None` if the figure has not been saved
        previously.
    filename
        Filename `saved_fig` was loaded from, used to report traces that cannot be
        preserved.

    Returns
    -------
    list[go.Trace]
        Traces to be preserved from `saved_fig`.
    """
    if saved_fig is None:
        return []

    preserved_models = get_preserved_models()
    saved_traces = [trace for trace in saved_fig.data if trace.name in preserved_models]

    # Traces named after an analysed model are rebuilt by the current run, so only
    # warn if no saved trace can be matched to any model at all
    model_names = set(get_model_names())
    unmatched = not any(trace.name in model_names for trace in saved_fig.data)

    if preserved_models and not saved_traces and unmatched:
        warnings.warn(
            f"No traces to preserve found in {filename}. Traces are matched to models "
            "by name, so results for models not being analysed will be lost if the "
            "plot names its traces differently.",
            stacklevel=2,
        )

    return saved_traces


def get_panel_keys(fig: go.Figure) -> list[str]:
    """
    Get the keys identifying each subplot panel of a figure.

    Parameters
    ----------
    fig
        Figure to get panel keys of.

    Returns
    -------
    list[str]
        Keys of each panel, in subplot order. Empty if `fig` has no panel keys,
        including all figures saved before panel keys were recorded.
    """
    meta = fig.layout.meta
    if not isinstance(meta, dict):
        return []

    return list(meta.get(PANEL_KEYS_META, []))


def set_panel_keys(fig: go.Figure, panel_keys: Sequence[str]) -> None:
    """
    Record the keys identifying each subplot panel of a figure.

    Panel keys allow preserved traces to be matched to the panel they belong to, even
    if the panels of the figure change between runs.

    Parameters
    ----------
    fig
        Figure to record panel keys for.
    panel_keys
        Keys of each panel, in the order the panels were added to `fig`.
    """
    meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
    fig.layout.meta = meta | {PANEL_KEYS_META: list(panel_keys)}


def get_axis_index(axis: str | None) -> int:
    """
    Get the subplot index an axis name refers to.

    Parameters
    ----------
    axis
        Axis name, such as "x" or "y3". `None` corresponds to the first axis.

    Returns
    -------
    int
        One-based index of the axis.
    """
    if not axis:
        return 1

    return int(axis[1:]) if axis[1:] else 1


def remap_saved_panels(
    saved_traces: list[go.Trace],
    saved_fig: go.Figure,
    fig: go.Figure,
    filename: str | Path,
) -> list[go.Trace]:
    """
    Move preserved traces to the subplot panel matching their panel key.

    Axes are assigned by panel position, so preserved traces would otherwise be drawn
    in the wrong panel if the panels of the figure change between runs.

    Parameters
    ----------
    saved_traces
        Traces to be preserved from `saved_fig`.
    saved_fig
        Previously saved figure.
    fig
        Figure built from the current analysis run.
    filename
        Filename `saved_fig` was loaded from.

    Returns
    -------
    list[go.Trace]
        `saved_traces`, reassigned to the panels of `fig`. Traces are dropped if their
        panel is no longer plotted. `saved_traces` is returned unchanged if `fig` is
        not a figure with panel keys.
    """
    current_keys = get_panel_keys(fig)
    if not current_keys:
        return saved_traces

    saved_keys = get_panel_keys(saved_fig)
    if not saved_keys:
        # Saved before panel keys were recorded, so panels can only be matched by
        # position, and traces in panels beyond the current grid cannot be drawn
        saved_keys = current_keys

    positions = {key: index for index, key in enumerate(current_keys, start=1)}

    remapped = []
    dropped = set()
    for trace in saved_traces:
        index = get_axis_index(trace.xaxis)
        key = saved_keys[index - 1] if index <= len(saved_keys) else None
        if key not in positions:
            dropped.add(trace.name)
            continue
        position = positions[key]
        suffix = "" if position == 1 else position
        trace.update(xaxis=f"x{suffix}", yaxis=f"y{suffix}")
        remapped.append(trace)

    if dropped:
        warnings.warn(
            f"Saved traces for {', '.join(sorted(dropped))} will be removed from "
            f"{filename}, as the panels they were plotted in are no longer plotted.",
            stacklevel=3,
        )

    return remapped


def order_traces(traces: list[go.Trace]) -> list[go.Trace]:
    """
    Order model traces to match the model registry, leaving other traces in place.

    Parameters
    ----------
    traces
        Traces to be ordered.

    Returns
    -------
    list[go.Trace]
        Model traces, in the order models are defined in models.yml. Traces without a
        model name, such as reference curves, keep their original position.
    """
    model_order = get_model_names()
    model_names = set(model_order)

    # Sorting is stable, so models with multiple traces keep their relative order
    model_traces = iter(
        sorted(
            (trace for trace in traces if trace.name in model_names),
            key=lambda trace: model_order.index(trace.name),
        )
    )

    return [
        next(model_traces) if trace.name in model_names else trace for trace in traces
    ]


def merge_saved_traces(
    fig: go.Figure, filename: str | Path, panel_keys: Sequence[str] | None = None
) -> go.Figure:
    """
    Add traces for models that are not being analysed from a saved figure.

    Parameters
    ----------
    fig
        Figure built from the current analysis run.
    filename
        Filename of the saved figure.
    panel_keys
        Keys identifying what each subplot panel of `fig` is plotted against, in the
        order the panels were added. Default is `None`, corresponding to a figure
        whose panels, if any, are the same for every run. Preserved traces are
        matched to panels by key, so this must be set if the panels depend on the
        models being analysed.

    Returns
    -------
    go.Figure
        Figure including traces preserved from the saved figure. `fig` is returned
        unchanged if tables and plots are not being updated, or if there are no
        traces to preserve.
    """
    if panel_keys is not None:
        set_panel_keys(fig, panel_keys)

    if not analysis.update_results:
        return fig

    saved_fig = load_saved_figure(filename)
    saved_traces = get_saved_traces(saved_fig, filename)
    if not saved_traces:
        return fig

    saved_traces = remap_saved_panels(saved_traces, saved_fig, fig, filename)
    if not saved_traces:
        return fig

    return go.Figure(
        data=order_traces(list(fig.data) + saved_traces), layout=fig.layout
    )


def load_saved_table(
    filename: str | Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Load rows and metric uncertainties of a previously saved table.

    Parameters
    ----------
    filename
        Filename of the saved table.

    Returns
    -------
    tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]
        Mapping of model identifier to its saved row, and mapping of model identifier
        to its saved uncertainties for each metric. Both are empty if the table has
        not been saved previously.
    """
    table_path = Path(filename)
    if not table_path.exists():
        print(f"No existing table found at {table_path}. Building new table.")
        return {}, {}

    with table_path.open() as fp:
        saved_table = json.load(fp)

    rows = {row["id"]: row for row in saved_table.get("data", []) if "id" in row}
    uncertainties = saved_table.get("uncertainties", {})

    return rows, uncertainties


def split_metric_estimates(
    results: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
    """
    Separate metric values from their uncertainties.

    Parameters
    ----------
    results
        Metric names and values for each model. Values may be ``MetricEstimate``
        instances, which carry confidence intervals.

    Returns
    -------
    tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]
        Metric values for each model, with any ``MetricEstimate`` replaced by its
        value, and uncertainties keyed by model then metric. Uncertainty fields that
        are `None` are omitted.
    """
    values = {}
    uncertainties: dict[str, dict[str, dict[str, Any]]] = {}
    for metric, model_values in results.items():
        values[metric] = {}
        for model, value in model_values.items():
            if not isinstance(value, MetricEstimate):
                values[metric][model] = value
                continue
            values[metric][model] = value.value
            uncertainties.setdefault(model, {})[metric] = {
                key: val
                for key, val in asdict(value).items()
                if key != "value" and val is not None
            }
    return values, uncertainties


def build_table(
    *,
    thresholds: Thresholds,
    filename: str = "table.json",
    metric_tooltips: dict[str, str] | None = None,
    normalizer: Callable[[float, float, float], float] | None = None,
    weights: dict[str, float] | None = None,
    mlip_name_map: dict[str, str] | None = None,
    calc_path: Path | str | None = None,
) -> Callable:
    """
    Build DataTable, including optional metric normalisation.

    By default each metric is normalised to 0-1 scale where:
    - Values <= Y get score 0
    - Values >= X get score 1
    - Values between Y and X scale linearly, by default.

    Parameters
    ----------
    thresholds
        Mapping of metric names to dictionaries containing ``good``, ``bad``, and a
        ``unit`` entry (the unit value may explicitly be ``None``). All metrics must be
        covered so downstream rendering is consistent.
    filename
        Filename to save table. Default is "table.json".
    metric_tooltips
        Tooltips for table metric headers. Defaults are set for "MLIP" and "Score".
    normalizer
        Optional function to map (value, X, Y) -> normalised score. Default is
        ml_peg.analysis.utils.utils.normalize_metric.
        Tooltips for table metric headers.
    weights
        Default weights for metrics. Default is 1 for all metrics.
    mlip_name_map
        Optional mapping of model identifier -> display name. Use this to annotate
        table rows (e.g. append a suffix) without changing the underlying model
        configuration metadata.
    calc_path
        Output directory of the benchmark's calculations, to read run states from.
        Default is `None`, reading ``CALC_PATH`` from the decorated function's module.

    Returns
    -------
    Callable
        Decorator to wrap function.
    """

    def build_table_decorator(func: Callable) -> Callable:
        """
        Decorate function to build table.

        Parameters
        ----------
        func
            Function being wrapped.

        Returns
        -------
        Callable
            Wrapped function.
        """

        @functools.wraps(func)
        def build_table_wrapper(*args, **kwargs) -> dict[str, Any]:
            """
            Wrap function to build table.

            Parameters
            ----------
            *args
                Arguments to pass to the function being wrapped.
            **kwargs
                Key word arguments to pass to the function being wrapped.

            Returns
            -------
            dict
                Results dictionary.
            """
            results = func(*args, **kwargs)

            missing_metrics = results.keys() - thresholds.keys()
            if missing_metrics:
                raise KeyError(
                    "Missing threshold entries for metrics: "
                    f"{', '.join(sorted(missing_metrics))}"
                )
            for metric_name, threshold_info in thresholds.items():
                if metric_name not in results:
                    continue
                if not isinstance(threshold_info, dict):
                    raise TypeError(
                        "Thresholds for metric "
                        f"'{metric_name}' must be provided as a mapping containing "
                        "'good', 'bad', and 'unit' entries."
                    )
                validate_metric_reference(threshold_info, f"{filename} [{metric_name}]")
                for required_key in ("good", "bad", "unit"):
                    if required_key not in threshold_info:
                        raise KeyError(
                            f"Threshold definition for '{metric_name}' is missing "
                            f"the '{required_key}' entry. Include the key even when "
                            "its value should be None."
                        )
            # Form of results is
            # results = {
            #     metric_1: {mlip_1: value_1, mlip_2: value_2},
            #     metric_2: {mlip_1: value_3, mlip_2: value_4},
            # }

            metrics_columns = ("MLIP", "Score") + tuple(results)

            # Get all models (including those without results for this benchmark)
            mlips = tuple(get_model_names())

            states_path = (
                func.__globals__.get("CALC_PATH") if calc_path is None else calc_path
            )
            run_states = (
                model_run_states(states_path, mlips) if states_path is not None else {}
            )

            name_map = mlip_name_map if mlip_name_map else {}
            display_names = {mlip: name_map.get(mlip, mlip) for mlip in mlips}
            display_values = list(display_names.values())
            if len(display_values) != len(set(display_values)):
                raise ValueError(
                    "Non-unique MLIP display names detected. Provide unique names via "
                    "'mlip_name_map'."
                )

            # Separate any confidence intervals from the metric values
            values, uncertainties = split_metric_estimates(results)

            # When updating, preserve saved values for models outside this analysis run
            saved_rows = {}
            saved_uncertainties = {}
            updated_mlips = set(mlips)
            if analysis.update_results:
                saved_rows, saved_uncertainties = load_saved_table(filename)
                updated_mlips = get_updated_models()
                warn_dropped_models(saved_rows.keys() - set(mlips), filename)

            metrics_data = []
            for mlip in mlips:
                display_name = display_names[mlip]
                # For models without results, set metric values to None
                row_data = {"MLIP": display_name}
                saved_row = (
                    saved_rows.get(mlip, {}) if mlip not in updated_mlips else {}
                )
                for key, value in values.items():
                    if saved_row:
                        row_data[key] = saved_row.get(key, None)
                    else:
                        row_data[key] = value.get(mlip, None)
                if saved_row:
                    uncertainties.pop(mlip, None)
                    if mlip in saved_uncertainties:
                        uncertainties[mlip] = saved_uncertainties[mlip]
                # Store the original model name in the row ID for callbacks, instead of
                # the display name (e.g. store mace-mp-0a instead of mace-mp-0a-D3)
                row_data["id"] = mlip
                metrics_data.append(row_data)

            warn_unused_results(metrics_data, run_states, filename)

            summary_tooltips = {
                "MLIP": "Model identifier, hover for configuration details.",
            }
            summary_tooltips["Score"] = (
                "Weighted score across metrics, Higher is better (normalised 0 to 1)."
            )

            if metric_tooltips:
                tooltip_header = metric_tooltips | summary_tooltips
            else:
                tooltip_header = summary_tooltips

            metric_weights = weights if weights else {}
            for column in results:
                metric_weights.setdefault(column, 1.0)

            # Calculate scores, including any normalisation
            metrics_data = calc_table_scores(
                metrics_data=metrics_data,
                thresholds=thresholds,
                normalizer=normalizer,
                weights=metric_weights,
            )

            table = dash_table.DataTable(
                metrics_data,
                [{"name": i, "id": i} for i in metrics_columns if i != "id"],
                id="metrics",
                tooltip_header=tooltip_header,
            )

            model_configs, model_levels = load_model_configs(mlips)

            # What a model was run with, rather than what it is defined as now, so
            # that the settings reported beside a result are the ones that produced
            # it. Models with no logged configuration keep the current definition
            recorded = (
                logged_configs(states_path, mlips) if states_path is not None else {}
            )
            model_configs = {
                display_names[name]: recorded.get(name) or config
                for name, config in model_configs.items()
            }
            model_levels = {
                display_names[name]: level for name, level in model_levels.items()
            }

            # Extract metric level of theory from thresholds
            metric_levels = {}
            for metric_name in results:
                metric_levels[metric_name] = thresholds.get(metric_name, {}).get(
                    "level_of_theory"
                )

            # Save dict of table to be loaded
            model_name_map = {
                display_name: original_name
                for original_name, display_name in display_names.items()
            }

            dump_json(
                {
                    "data": table.data,
                    "columns": table.columns,
                    "tooltip_header": tooltip_header,
                    "thresholds": thresholds,
                    "weights": metric_weights,
                    "model_levels_of_theory": model_levels,
                    "metric_levels_of_theory": metric_levels,
                    "model_configs": model_configs,
                    "model_name_map": model_name_map,
                    "model_run_states": run_states,
                    "uncertainties": uncertainties,
                },
                filename,
            )

            return results

        return build_table_wrapper

    return build_table_decorator


def cell_to_bar(
    *,
    filename: str | Path,
    x_label: str | None = None,
    y_label: str | None = None,
    title_template: str = "{model} - {metric}",
) -> Callable:
    """
    Pre-generate bar plots for each table cell (model-metric pair).

    Use this for benchmarks where each table CELL generates its own bar plot
    (e.g., clicking MACE's ω_max shows a bar for that specific model-metric
    pair). For benchmarks where clicking a COLUMN shows all models on one bar
    (like S24 or OC157), use @plot_parity instead.

    This decorator generates complete Plotly figures during analysis instead of
    saving raw points for the app to process on-the-fly.

    Parameters
    ----------
    filename
        Path where JSON data with pre-made figures will be saved.
    x_label
        Label for x-axis (typically species or pair names). Default is None.
    y_label
        Label for y-axis (typically "Score"). Default is None.
    title_template
        Template for plot titles with {model} and {metric} placeholders.
        Default is "{model} - {metric}".

    Returns
    -------
    Callable
        Decorator that wraps analysis functions to pre-generate bar figures.
    """

    def decorator(func: Callable) -> Callable:
        """
        Wrap the decorated callable to pre-generate bar figures.

        Parameters
        ----------
        func
            Analysis function returning the dataset consumed by the Dash app.

        Returns
        -------
        Callable
            Wrapped function that runs ``func`` and emits Plotly figures.
        """

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            """
            Execute func and generate bar plots for each model-metric pair.

            Parameters
            ----------
            *args
                Positional arguments forwarded to ``func``.
            **kwargs
                Keyword arguments forwarded to ``func``.

            Returns
            -------
            dict
                The dataset produced by ``func`` (with ``figures`` entries).
            """
            data_bundle = func(*args, **kwargs)

            # Extract metadata
            metric_labels = data_bundle.get("metrics", {})
            models_data = data_bundle.get("models", {})

            # Create figures for each model-metric pair
            for model_name, model_data in models_data.items():
                model_data["figures"] = {}
                metrics_data = model_data.get("metrics", {})

                for metric_key, metric_info in metrics_data.items():
                    # Extract ref and pred values

                    labels = [minfo["label"] for minfo in metric_info]
                    values = [minfo["value"] for minfo in metric_info]

                    # Build hovertemplate
                    hovertemplate = "<b>Label: </b>%{x}<br><b>Score: </b>%{y}<br>"
                    # Create figure
                    fig = go.Figure()
                    fig.add_trace(
                        go.Bar(
                            x=labels,
                            y=values,
                            customdata=[
                                [lab, minfo["data"]]
                                for lab, minfo in zip(labels, metric_info, strict=False)
                            ],
                            hovertemplate=hovertemplate,
                            showlegend=False,
                        )
                    )
                    # Set ylimits as 0 to 105
                    fig.update_yaxes(range=[0, 105])

                    # Update layout
                    metric_label = metric_labels.get(metric_key, metric_key)
                    title = title_template.format(model=model_name, metric=metric_label)
                    fig.update_layout(
                        title={"text": title},
                        xaxis={"title": {"text": x_label}},
                        yaxis={"title": {"text": y_label}},
                    )

                    # Store figure as JSON-serializable dict
                    models_data[model_name]["figures"][metric_key] = json.loads(
                        fig.to_json()
                    )

            data_bundle["models"] = merge_saved_models(
                models_data, filename, key="models"
            )

            # Save to file
            Path(filename).parent.mkdir(parents=True, exist_ok=True)
            with open(filename, "w", encoding="utf8") as f:
                dump(data_bundle, f)

            return data_bundle

        return wrapper

    return decorator
