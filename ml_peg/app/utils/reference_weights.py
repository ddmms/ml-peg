"""Select the reference methods whose metrics contribute to benchmark scores."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from dash import Input, Output, State, callback, clientside_callback, ctx, no_update
from dash.dcc import Dropdown
from dash.html import Button, Details, Div, Label, Span, Summary

from ml_peg.app.utils.theory import (
    REFERENCE_CATEGORIES,
    reference_category,
    reference_group,
)

if TYPE_CHECKING:
    from ml_peg.app.base_app import BaseApp


_REFERENCE_DESCRIPTIONS = {
    "Unspecified": "No reference level is recorded for this metric.",
    "Reference-free": "This metric uses no external reference data.",
}


ReferenceSelection = dict[str, list[str]] | list[str] | None


def reference_weights(
    weights: dict[str, float] | None,
    metrics: Iterable[str],
    levels: Mapping[str, str | None] | None,
    selected: ReferenceSelection,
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
    # Earlier sessions used an empty list for all references. An explicit
    # selection can now contain zero groups.
    if isinstance(selected, dict):
        selected = selected["included"]
    elif not selected:
        return weights
    included = {reference_group(group) for group in selected}
    levels = levels or {}
    return {
        metric: (weights or {}).get(metric, 1)
        if reference_group(levels.get(metric)) in included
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
    groups: list[dict[str, str]] = []
    labels: dict[str, set[str]] = {}
    for app in apps.values():
        benchmark = {}
        levels = app.table.metric_levels_of_theory
        for metric in app.metrics:
            level = levels.get(metric)
            group = reference_group(level)
            benchmark[metric] = group
            labels.setdefault(group, set()).add(
                _REFERENCE_DESCRIPTIONS.get(group, level)
            )
        groups.append(benchmark)

    by_family = {family: [] for family in (*REFERENCE_CATEGORIES, "Unspecified")}
    for group in sorted(labels, key=str.casefold):
        family = (
            "Unspecified"
            if group == "Unspecified"
            else reference_category(group) or "Other references"
        )
        by_family[family].append(group)

    totals = Counter(group for benchmark in groups for group in benchmark.values())

    def method_options(active: Counter[str]) -> list[dict]:
        """
        Show the nonzero and total metric counts before applying the filter.

        Parameters
        ----------
        active
            Number of nonzero metric weights per reference method.

        Returns
        -------
        list[dict]
            Dropdown options grouped by family.
        """
        return [
            {
                "label": Span(
                    [
                        group,
                        Span(
                            f" ({active[group]}/{totals[group]})",
                            className="mlpeg-reference-count",
                        ),
                    ],
                    **{"data-reference-family": family},
                ),
                "value": group,
                "search": f"{group} {family}",
                "title": ", ".join(sorted(labels[group])),
            }
            for family, methods in by_family.items()
            for group in methods
        ]

    def active_groups(weights):
        """
        Keep default and custom weights independent of the pending selection.

        Parameters
        ----------
        weights
            Metric weights for each benchmark in app order.

        Returns
        -------
        list[list[str]]
            Reference groups for nonzero metrics, one list per benchmark.
        """
        return [
            [
                group
                for metric, group in benchmark.items()
                if (stored or {}).get(metric, 1) != 0
            ]
            for benchmark, stored in zip(groups, weights, strict=True)
        ]

    defaults = active_groups(app.table.weights for app in apps.values())
    options = method_options(Counter(group for row in defaults for group in row))

    @callback(
        Output("reference-preview", "children"),
        Output("reference-picker", "options"),
        inputs=[
            Input("reference-picker", "value"),
            [Input(f"{app.table_id}-weight-store", "data") for app in apps.values()],
        ],
    )
    def preview(selected, weights):
        """
        Count matching and nonzero metrics, counting each benchmark once.

        Parameters
        ----------
        selected
            Methods currently ticked in the picker.
        weights
            Current metric weight stores in app order.

        Returns
        -------
        tuple
            Coverage summary and updated options when the weights change.
        """
        included = set(selected or [])
        active = active_groups(weights)

        def coverage(rows):
            """
            Format the number of metrics and distinct benchmarks selected.

            Parameters
            ----------
            rows
                Reference groups per benchmark, with one entry per metric.

            Returns
            -------
            str
                Counts for the pending selection.
            """
            counts = [sum(group in included for group in row) for row in rows]
            metrics = sum(counts)
            benchmarks = sum(count > 0 for count in counts)
            return (
                f"{metrics} metric{'s' if metrics != 1 else ''} across "
                f"{benchmarks} benchmark{'s' if benchmarks != 1 else ''}"
            )

        summary = [
            Div(f"Matching: {coverage(row.values() for row in groups)}"),
            Div(f"Nonzero weight: {coverage(active)}"),
        ]
        # Keep the open dropdown and its search text intact while ticking methods.
        if ctx.triggered_id == "reference-picker":
            return summary, no_update
        return summary, method_options(
            Counter(group for row in active for group in row)
        )

    clientside_callback(
        """function(clicks, selected, options) {
            if (selected?.length === options.length) return [];
            return {included: selected || []};
        }""",
        Output("reference-filter", "data"),
        Input("reference-apply", "n_clicks"),
        State("reference-picker", "value"),
        State("reference-picker", "options"),
        prevent_initial_call=True,
    )
    clientside_callback(
        """function(stored, options) {
            const groups = options.map(option => option.value);
            const included = Array.isArray(stored)
                ? (stored.length ? stored : groups) : (stored?.included ?? groups);
            const saved = included.map(value =>
                value === 'Reference free' ? 'Reference-free' : value
            );
            const selected = groups.filter(group => saved.includes(group));
            const title = 'Reference level weights';
            const summary = selected.length === groups.length ? title
                : title + ' · ' + (selected.join(', ') || 'None');
            return [summary, selected];
        }""",
        Output("reference-summary", "children"),
        Output("reference-picker", "value"),
        Input("reference-filter", "data"),
        State("reference-picker", "options"),
    )
    return Details(
        [
            Summary(
                "Reference level weights", id="reference-summary", style=label_style
            ),
            Div(
                [
                    Label(
                        "Counts show metrics with nonzero weight / total metrics. "
                        "Untick a method to exclude its metrics. Tick it to restore "
                        "their existing weights, then click Apply.",
                        htmlFor="reference-picker",
                    ),
                    Dropdown(
                        options=options,
                        value=[option["value"] for option in options],
                        multi=True,
                        maxHeight=600,
                        search_order="original",
                        id="reference-picker",
                        placeholder="No reference levels selected",
                    ),
                    Div(id="reference-preview", **{"aria-live": "polite"}),
                    Button("Apply", id="reference-apply"),
                ],
                style={"padding": "8px 12px"},
            ),
        ]
    )
