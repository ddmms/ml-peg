"""
Shared helpers for partial element filtering of benchmark tables.

Partial filtering drops only the systems containing a deselected element, then
recomputes the metrics over what is left. The calculation outputs are not shipped
with the app, so the per-system values are recovered from app data instead:

- `values_from_parity` for benchmarks with a parity plot, whose traces already store
  one full-precision point per system per model. Preferred, as nothing extra is
  written out.
- `values_from_json` for benchmarks whose plots transform (e.g. symmetric log
  colour scales) or aggregate their values, written by `write_values`.

Both return the `(labels, values)` the analysis metric functions take, so the app
and the analysis cannot diverge.
"""

from __future__ import annotations

from base64 import b64decode
from collections.abc import Iterable, Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np
from plotly.graph_objects import Figure

from ml_peg import analysis
from ml_peg.app.utils.load import read_json
from ml_peg.app.utils.plot_helpers import PARITY_LINE_NAME

# Key holding the per-system labels in a values file written by `write_values`
LABELS_KEY = "labels"


def write_values(
    path: str | Path, labels: Sequence[str], values: dict[str, Sequence[float]]
) -> None:
    """
    Write per-system values for the app to recompute metrics from.

    Only needed for benchmarks without a parity plot to read the values back from.
    As for saved tables and figures, models outside the current analysis run are
    preserved when updating in place.

    Parameters
    ----------
    path
        Path to write the values to.
    labels
        Label for each system, in the same order as the values.
    values
        Values for each system, keyed by model name, plus a "ref" entry holding the
        reference values.
    """
    path = Path(path)
    payload = {LABELS_KEY: list(labels)} | {
        key: list(value) for key, value in values.items()
    }

    if analysis.update_results and path.exists():
        saved_labels, saved_values = values_from_json(path)
        # Values for a different set of systems cannot share a mask
        if saved_labels == list(labels):
            payload = {key: saved_values[key] for key in saved_values} | payload

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as file:
        json.dump(payload, file, indent=1)


def values_from_json(path: str | Path) -> tuple[list[str], dict[str, list[float]]]:
    """
    Read per-system values written by `write_values`.

    Parameters
    ----------
    path
        Path to the values file.

    Returns
    -------
    tuple[list[str], dict[str, list[float]]]
        Label for each system, and values for each system keyed by model name.
    """
    payload = read_json(path)
    labels = list(payload[LABELS_KEY])
    values = {key: list(value) for key, value in payload.items() if key != LABELS_KEY}
    return labels, values


def _trace_values(values: Any) -> list[float]:
    """
    Read one axis of a trace, however plotly serialised it.

    Parameters
    ----------
    values
        Axis values, either as a list or as the base64 form plotly writes for
        numpy arrays.

    Returns
    -------
    list[float]
        Values plotted on that axis.
    """
    if isinstance(values, Mapping):
        return np.frombuffer(
            b64decode(values["bdata"]), dtype=np.dtype(values["dtype"])
        ).tolist()
    return list(values or [])


def values_from_parity(
    figure: Figure | Mapping, label_index: int = 0
) -> tuple[list[str], dict[str, list[float]]]:
    """
    Read per-system values back out of a parity plot.

    `plot_parity` stores one full-precision trace per model, labelling each point
    through its `customdata`, so this is lossless. Points a model failed are returned
    as NaN, as the metric functions expect, rather than the null the figure holds.

    Which axis holds the reference is taken from the data rather than assumed: every
    trace shares the reference values, so the reference is the axis they agree on.
    Figures predating the axis swap are therefore still read correctly, rather than
    silently returning predictions as references. A single-model figure is
    ambiguous, and falls back to the current convention of references on x.

    Parameters
    ----------
    figure
        Parity figure written by `plot_parity`, or the dictionary form of one as
        loaded by `read_plot`.
    label_index
        Index of the per-system label within each point's `customdata`, i.e. the
        position of the labelling key in the `hoverdata` passed to `plot_parity`.
        Default is 0.

    Returns
    -------
    tuple[list[str], dict[str, list[float]]]
        Label for each system, and values for each system keyed by model name, plus
        a "ref" entry holding the reference values.

    Raises
    ------
    ValueError
        If the figure holds no model traces, if traces disagree on their systems, or
        if neither axis is shared by every trace.
    """
    # Rebuilding a `go.Figure` costs ~100x reading the values out of the dict
    if isinstance(figure, Figure):
        figure = figure.to_plotly_json()

    labels: list[str] | None = None
    traces: dict[str, tuple[list[float], list[float]]] = {}

    for trace in figure.get("data", []):
        name = trace.get("name")
        # Skip the y=x guide and the legend-only traces `symbol_by` adds
        if not name or name == PARITY_LINE_NAME:
            continue
        customdata = trace.get("customdata")
        if customdata is None or len(customdata) == 0:
            continue

        # Models without results get an empty trace, so report them as missing
        x_values = _trace_values(trace.get("x"))
        y_values = _trace_values(trace.get("y"))
        if not x_values or not y_values:
            continue

        trace_labels = [str(point[label_index]) for point in customdata]
        if len(x_values) != len(trace_labels) or len(y_values) != len(trace_labels):
            raise ValueError(
                f"Trace '{name}' holds {len(x_values)} x and {len(y_values)} y "
                f"values for {len(trace_labels)} systems."
            )

        if labels is None:
            labels = trace_labels
        elif trace_labels != labels:
            raise ValueError(
                f"Trace '{name}' covers different systems to the preceding traces, "
                "so its values cannot be filtered against a shared mask."
            )

        traces[name] = (x_values, y_values)

    if labels is None:
        raise ValueError("Figure contains no model traces to read values from.")

    shared_x = len({tuple(x) for x, _ in traces.values()}) == 1
    shared_y = len({tuple(y) for _, y in traces.values()}) == 1

    # A single model, or models sharing both axes, is ambiguous: take the convention
    if shared_x or len(traces) == 1:
        ref_index, pred_index = 0, 1
    elif shared_y:
        ref_index, pred_index = 1, 0
    else:
        raise ValueError(
            "No parity axis is shared by every trace, so the reference values "
            "cannot be identified. The figure may combine incompatible runs."
        )

    values = {"ref": next(iter(traces.values()))[ref_index]}
    values |= {name: trace[pred_index] for name, trace in traces.items()}

    # Failed points are plotted as NaN, which the figure JSON stores as null
    values = {
        name: [float("nan") if value is None else value for value in value_list]
        for name, value_list in values.items()
    }

    return labels, values


def keep_mask(
    system_elements: Iterable[Iterable[str]], filter_elements: Iterable[str]
) -> list[bool]:
    """
    Get which systems survive a filter.

    Parameters
    ----------
    system_elements
        Elements present in each system, as written to ``info.json``.
    filter_elements
        Elements deselected in the filter.

    Returns
    -------
    list[bool]
        Whether each system contains none of the deselected elements.
    """
    filter_elements = set(filter_elements)
    return [not (set(elements) & filter_elements) for elements in system_elements]


def subset_values(
    values: dict[str, Sequence[Any]], keep: Sequence[bool]
) -> dict[str, list[Any]]:
    """
    Restrict per-system values to the systems a mask keeps.

    Parameters
    ----------
    values
        Values for each system, keyed by model name.
    keep
        Whether to keep each system, as returned by `keep_mask`.

    Returns
    -------
    dict[str, list[Any]]
        Values for the kept systems only, keyed by model name.
    """
    return {
        key: [value for value, keeping in zip(value_list, keep, strict=True) if keeping]
        for key, value_list in values.items()
    }


def drop_unavailable_models(
    metrics: dict[str, dict[str, Any]], values: dict[str, Sequence[Any]]
) -> dict[str, dict[str, Any]]:
    """
    Drop models the per-system values do not cover.

    A table lists every model, but the values read back may cover fewer: a figure
    written before a model was added holds no trace for it. Metric functions report
    those as NaN, scoring them as failed; dropping them blanks them as filtered.

    Parameters
    ----------
    metrics
        Metric values keyed by metric name then model name.
    values
        Values for each system, keyed by model name, as passed to the metric
        function.

    Returns
    -------
    dict[str, dict[str, Any]]
        Metric values, keyed as given, covering only models present in `values`.
    """
    available = set(values) - {"ref"}
    return {
        metric: {model: value for model, value in models.items() if model in available}
        for metric, models in metrics.items()
    }


def subset_list(values: Sequence[Any], keep: Sequence[bool]) -> list[Any]:
    """
    Restrict a per-system list to the systems a mask keeps.

    Parameters
    ----------
    values
        One value per system.
    keep
        Whether to keep each system, as returned by `keep_mask`.

    Returns
    -------
    list[Any]
        Values for the kept systems only.
    """
    return [value for value, keeping in zip(values, keep, strict=True) if keeping]
