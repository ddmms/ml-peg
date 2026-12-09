"""Select the reference methods whose metrics contribute to benchmark scores."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from dash import Input, Output, State, callback, clientside_callback
from dash.dcc import Dropdown
from dash.html import Button, Details, Div, Label, Span, Summary

from ml_peg.app.utils.theory import REFERENCE_CATEGORIES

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


# Fallback for older result tables without an available benchmark definition.
_METHOD_FAMILIES = {
    "LDA": {"lda"},
    "GGA": {"pbe", "pbesol", "rpbe", "revpbe", "revpbe-d3", "gga-pw91", "pw91"},
    "GGA + U": {"pbe+u"},
    "Meta-GGA": {"rscan", "scan", "r²scan", "tpss"},
    "Hybrid DFT": {"b3lyp-d3(bj)", "wb97x-d3", "ωb97m-v"},
    "Nonlocal vdW functionals": {"optb86b+vdw", "optb88-vdw"},
    "Other DFT": {"dft", "perdew-wang"},
    "Perturbation theory": {"mp2"},
    "Coupled cluster": {
        "ccsd(t)",
        "ccsd(t)-f12",
        "ccsdt(q)",
        "dlpno-ccsd(t)",
        "pno-lccsd(t)-f12",
    },
    "Quantum Monte Carlo": {"dmc", "ph-afqmc", "fciqmc"},
    "Mixed references": {"wb97md3 + 1b ccsd(t)", "ωb97m + 1b ccsd(t)+d3"},
    "Other references": set(),
    "Experiment": {"experimental"},
    "Reference free": {"reference free"},
    "Unspecified": {"unspecified"},
}


_REFERENCE_DESCRIPTIONS = {
    "Unspecified": "No reference level is recorded for this metric.",
    "Reference free": "This metric uses no external reference data.",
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
    declared_categories = {}
    for app in apps.values():
        benchmark = []
        levels = app.table.metric_levels_of_theory
        for metric in app.metrics:
            level = levels.get(metric)
            group = reference_group(level)
            if category := app.table.metric_reference_categories.get(metric):
                declared_categories[group] = category
            benchmark.append(group)
            labels.setdefault(group, set()).add(
                _REFERENCE_DESCRIPTIONS.get(group, level)
            )
        groups.append(benchmark)

    # Basis sets follow a slash. Preserve the full label in the option and only
    # use the method part to look up its family.
    family_lookup = {
        method: family
        for family, methods in _METHOD_FAMILIES.items()
        for method in methods
    }
    by_family = {family: [] for family in (*REFERENCE_CATEGORIES, "Unspecified")}
    for group in sorted(labels, key=str.casefold):
        method = group.partition("/")[0].strip().casefold()
        family = declared_categories.get(group) or family_lookup.get(
            method, "Other references"
        )
        by_family[family].append(group)

    options = []
    for family, methods in by_family.items():
        for group in methods:
            options.append(
                {
                    "label": Span(group, **{"data-reference-family": family}),
                    "value": group,
                    "search": f"{group} {family}",
                    "title": ", ".join(sorted(labels[group])),
                }
            )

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
        included = set(selected or [])
        counts = [sum(group in included for group in benchmark) for benchmark in groups]
        metrics = sum(counts)
        benchmarks = sum(count > 0 for count in counts)
        return (
            f"{metrics} metric{'s' if metrics != 1 else ''} across "
            f"{benchmarks} benchmark{'s' if benchmarks != 1 else ''}"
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
            const selected = groups.filter(group => included.includes(group));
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
                        "Untick a reference method to exclude its metrics from the "
                        "score (zero weight). Tick it to restore their default or "
                        "custom weights, then click Apply.",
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
