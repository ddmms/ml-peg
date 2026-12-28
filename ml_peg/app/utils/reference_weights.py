"""Select the reference methods whose metrics contribute to benchmark scores."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from dash import Input, Output, State, clientside_callback
from dash.dcc import Dropdown, Store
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
    Build the reference picker with metric counts for each method.

    Parameters
    ----------
    apps
        Loaded benchmark apps.
    label_style
        Style shared by the toolbar section labels.

    Returns
    -------
    Details
        Reference picker and apply button.
    """
    totals: Counter[str] = Counter()
    labels: dict[str, set[str]] = {}
    for app in apps.values():
        levels = app.table.metric_levels_of_theory
        for metric in app.metrics:
            level = levels.get(metric)
            group = reference_group(level)
            totals[group] += 1
            labels.setdefault(group, set()).add(
                _REFERENCE_DESCRIPTIONS.get(group, level)
            )

    by_family = {family: [] for family in (*REFERENCE_CATEGORIES, "Unspecified")}
    for group in sorted(labels, key=str.casefold):
        family = (
            "Unspecified"
            if group == "Unspecified"
            else reference_category(group) or "Other references"
        )
        by_family[family].append(group)

    options = [
        {
            "label": Span(
                [
                    group,
                    Span(
                        f" ({totals[group]})",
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
            const title = 'Filter metrics by reference method';
            const summary = selected.length === groups.length ? title
                : title + ' · ' + (selected.join(', ') || 'None');
            return [summary, selected, selected];
        }""",
        Output("reference-summary", "children"),
        Output("reference-picker", "value"),
        Output("reference-applied-methods", "data"),
        Input("reference-filter", "data"),
        State("reference-picker", "options"),
    )
    # Compare against the restored selection, including legacy session values.
    clientside_callback(
        """function(selected, applied) {
            const pending = new Set(selected || []);
            const changed = applied && (pending.size !== applied.length ||
                applied.some(method => !pending.has(method)));
            return changed
                ? ["Apply •", "mlpeg-filter-apply is-pending"]
                : ["Apply", "mlpeg-filter-apply"];
        }""",
        Output("reference-apply", "children"),
        Output("reference-apply", "className"),
        Input("reference-picker", "value"),
        Input("reference-applied-methods", "data"),
    )
    return Details(
        [
            Summary(
                "Filter metrics by reference method",
                id="reference-summary",
                style=label_style,
            ),
            Div(
                [
                    Store(id="reference-applied-methods"),
                    Div(
                        [
                            Button(
                                "Apply",
                                id="reference-apply",
                                className="mlpeg-filter-apply",
                            ),
                            Label(
                                "Choose which reference methods count towards "
                                "benchmark scores. Your saved weights stay the same.",
                                htmlFor="reference-picker",
                            ),
                        ],
                        className="mlpeg-reference-instructions",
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
                    Div(
                        "Numbers in brackets show the metric count per method.",
                        className="mlpeg-reference-footer",
                    ),
                ],
                style={"padding": "8px 12px"},
            ),
        ]
    )
