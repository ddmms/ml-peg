"""Select the reference methods whose metrics contribute to benchmark scores."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from dash import Input, Output, State, callback, clientside_callback
from dash.dcc import Dropdown
from dash.html import Button, Details, Div, Label, Summary

if TYPE_CHECKING:
    from ml_peg.app.base_app import BaseApp


# Match whole labels so PBE+U, RPBE, PBEsol and mixed references stay distinct.
_REFERENCE_GROUPS = {
    "PBE": (
        "PBE",
        "PBE+D3",
        "PBE-D3",
        "PBE-D3(0)",
        "PBE-D3(BJ)",
        "PBE+D3(BJ)",
        "PBE+D3(0)",
        "PBE-D4",
        "PBE+D4",
    ),
    "r²SCAN": ("r2SCAN", "r²SCAN", "r2SCAN-3c", "r²SCAN-3c"),
}
_ALIASES = {
    label.casefold(): group
    for group, labels in _REFERENCE_GROUPS.items()
    for label in labels
}


def reference_group(level: str | None) -> str:
    """
    Return the selectable group for a metric's reference label.

    Parameters
    ----------
    level
        Reference label from the metric metadata.

    Returns
    -------
    str
        Selectable reference group.
    """
    label = level.strip() if isinstance(level, str) else ""
    return _ALIASES.get(label.casefold(), label or "Unspecified")


def reference_weights(
    weights: dict[str, float] | None,
    metrics: Iterable[str],
    levels: Mapping[str, str | None] | None,
    selected: list[str] | None,
) -> dict[str, float] | None:
    """
    Mask excluded metrics while preserving user weights and implicit defaults.

    Parameters
    ----------
    weights
        User-defined metric weights.
    metrics
        Table column identifiers.
    levels
        Reference label for each metric.
    selected
        Reference groups included in scoring.

    Returns
    -------
    dict or None
        Effective weights for the selected references.
    """
    if not selected:
        return weights
    levels = levels or {}
    return {
        metric: (weights or {}).get(metric, 1)
        if reference_group(levels.get(metric)) in selected
        else 0
        for metric in metrics
        if metric not in {"MLIP", "Score", "id", "link"}
    }


def build_reference_selector(apps: Mapping[str, BaseApp], label_style: dict) -> Details:
    """
    Build the reference picker and preview coverage in the loaded benchmarks.

    Parameters
    ----------
    apps
        Loaded benchmark apps.
    label_style
        Style shared by the toolbar section labels.

    Returns
    -------
    Details
        Reference picker and coverage preview.
    """
    groups: list[list[str]] = []
    labels: dict[str, set[str]] = {}
    for app in apps.values():
        benchmark = []
        levels = app.table.metric_levels_of_theory
        for metric in app.metrics:
            level = levels.get(metric)
            group = reference_group(level)
            benchmark.append(group)
            labels.setdefault(group, set()).add(level or "Unspecified")
        groups.append(benchmark)

    options = [
        {"label": group, "value": group, "title": ", ".join(sorted(labels[group]))}
        for group in sorted(
            labels, key=lambda group: (group not in _REFERENCE_GROUPS, group)
        )
    ]

    @callback(
        Output("reference-preview", "children"),
        Input("reference-picker", "value"),
    )
    def preview(selected: list[str] | None) -> str:
        """
        Count matching metric columns, counting each benchmark once.

        Parameters
        ----------
        selected
            Reference groups in the pending selection.

        Returns
        -------
        str
            Matching metric and benchmark counts.
        """
        counts = [
            sum(not selected or group in selected for group in benchmark)
            for benchmark in groups
        ]
        metrics = sum(counts)
        benchmarks = sum(count > 0 for count in counts)
        return (
            f"{metrics} metric{'s' if metrics != 1 else ''} across "
            f"{benchmarks} benchmark{'s' if benchmarks != 1 else ''}"
        )

    clientside_callback(
        """function(clicks, selected) { return selected || []; }""",
        Output("reference-filter", "data"),
        Input("reference-apply", "n_clicks"),
        State("reference-picker", "value"),
        prevent_initial_call=True,
    )
    clientside_callback(
        """function(selected) {
            return selected?.length ? 'Reference level · ' + selected.join(', ')
                : 'Reference level';
        }""",
        Output("reference-summary", "children"),
        Input("reference-filter", "data"),
    )
    return Details(
        [
            Summary("Reference level", id="reference-summary", style=label_style),
            Div(
                [
                    Label(
                        "Include metrics with these references",
                        htmlFor="reference-picker",
                    ),
                    Dropdown(
                        options=options,
                        value=[],
                        multi=True,
                        maxHeight=600,
                        id="reference-picker",
                        placeholder="All reference levels",
                        persistence=True,
                        persistence_type="session",
                    ),
                    Div(id="reference-preview", **{"aria-live": "polite"}),
                    Button("Apply", id="reference-apply"),
                ],
                style={"padding": "8px 12px"},
            ),
        ]
    )
