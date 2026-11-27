"""Sidebar search box for jumping to a category, test suite or benchmark."""

from __future__ import annotations

from urllib.parse import quote

from dash import ALL, Input, Output, callback, clientside_callback, ctx, no_update
from dash.dcc import Input as SearchInput
from dash.dcc import Link, Store
from dash.html import Div, Label, Span

from ml_peg.app.utils.theory import summarise_theory

MAX_RESULTS = 8

# Start of the line `load_metrics_config` appends to each metric's tooltip.
_THEORY_LINE_PREFIX = "level of theory:"

# Columns every benchmark table carries, with boilerplate tooltips to match.
# Indexing them would make `metric:score` (or a search for "model identifier")
# match every benchmark, so they are not treated as metrics. "Model" is the
# name one older table gives its model column.
_RESERVED_COLUMNS = frozenset({"MLIP", "Model", "Score", "id", "link"})


def build_search_box() -> Div:
    """
    Build the sidebar search input and its results list.

    Returns
    -------
    Div
        Search input with an empty results container below it.
    """
    return Div(
        [
            Label("Search", htmlFor="sidebar-search"),
            SearchInput(
                id="sidebar-search",
                type="search",
                placeholder="Search benchmarks…",
                debounce=False,
                autoComplete="off",
                className="mlpeg-search-input",
            ),
            Div(id="sidebar-search-results", className="mlpeg-search-results"),
            Store(id="sidebar-search-jump", storage_type="memory"),
            Store(id="bench-open-request", storage_type="memory"),
        ],
        className="mlpeg-search",
        **{"role": "search"},
    )


def _tooltip_text(tooltip: object) -> str:
    """
    Recover the authored ``tooltip`` of a metric from its table header tooltip.

    Metric tooltips are usually Dash markdown dictionaries, as written by the
    ``build_table`` decorator, but tables saved before that are plain strings.
    Either way the text is what ``load_metrics_config`` composed from the
    benchmark's ``metrics.yml``: the authored ``tooltip`` and its unit, then a
    "Level of theory" line. That line is dropped here, so a level of theory is
    searchable through the ``theory`` field alone rather than through
    ``metric`` as well.

    Parameters
    ----------
    tooltip
        Tooltip as stored on a table, either a string or a Dash markdown
        tooltip dictionary.

    Returns
    -------
    str
        Tooltip text, empty when the tooltip has no usable content.
    """
    if isinstance(tooltip, dict):
        tooltip = tooltip.get("value", "")

    if not isinstance(tooltip, str):
        return ""

    return " ".join(
        stripped
        for line in tooltip.splitlines()
        if (stripped := line.strip())
        and not stripped.casefold().startswith(_THEORY_LINE_PREFIX)
    )


def metric_metadata(table: object) -> dict[str, list[str]]:
    """
    Collect the searchable metric metadata of a benchmark table.

    Parameters
    ----------
    table
        Benchmark table, carrying the metric metadata attached when it was
        loaded. Attributes are read defensively, so a table built without
        metric metadata simply contributes nothing.

    Returns
    -------
    dict[str, list[str]]
        Metric names, metric tooltips, level-of-theory labels, and the families
        those labels belong to.
    """
    metric_levels = getattr(table, "metric_levels_of_theory", None) or {}
    tooltips = getattr(table, "tooltip_header", None) or {}
    theory_labels, theory_families = summarise_theory(metric_levels.values())
    metrics = sorted((set(metric_levels) | set(tooltips)) - _RESERVED_COLUMNS)

    return {
        "metrics": metrics,
        "metric_docs": [
            text
            for text in (_tooltip_text(tooltips.get(metric)) for metric in metrics)
            if text
        ],
        "theory_labels": theory_labels,
        "theory_families": theory_families,
    }


def build_search_entries(
    category_paths: dict[str, str],
    test_suite_paths: dict[str, str],
    test_suite_labels: dict[str, str],
    category_views: dict[str, dict[str, object]],
) -> list[dict[str, str]]:
    """
    Build the list of searchable pages and benchmarks.

    Parameters
    ----------
    category_paths
        Mapping of category title to its URL path.
    test_suite_paths
        Mapping of test suite ID to its URL path.
    test_suite_labels
        Mapping of test suite ID to display label.
    category_views
        Category metadata, used for the benchmarks within each category.

    Returns
    -------
    list[dict[str, str]]
        Entries with a display label, a kind shown next to it, and a target href.
    """
    entries = [
        {"label": category_title, "kind": "Category", "href": category_path}
        for category_title, category_path in category_paths.items()
    ]

    entries.extend(
        {
            "label": test_suite_labels[test_suite_id],
            "kind": "Test suite",
            "href": test_suite_path,
        }
        for test_suite_id, test_suite_path in test_suite_paths.items()
    )

    # benchmarks link to their category page with the card name in the hash
    for category_title, category_view in category_views.items():
        category_path = category_paths[category_title]
        entries.extend(
            {
                "label": test["name"],
                "kind": category_title,
                "href": f"{category_path}#{quote(test['name'])}",
                "search_text": (
                    f"{test['name']} {test.get('description', '')} {category_title}"
                ),
            }
            for test in category_view["tests"]
        )

    return entries


def register_search_callbacks(entries: list[dict[str, str]]) -> None:
    """
    Register the search callbacks.

    Parameters
    ----------
    entries
        Searchable entries, as built by ``build_search_entries``.
    """

    @callback(
        Output("sidebar-search", "value"),
        Output("sidebar-search-results", "children"),
        Input("sidebar-search", "value"),
        Input("app-location", "href"),
        Input("sidebar-search-jump", "data"),
        prevent_initial_call=True,
    )
    def show_matches(
        query: str | None, href: str | None, selection: dict | None
    ) -> tuple[str | object, list[Div] | Div]:
        """
        List the entries matching the query, or clear the box after navigation.

        Parameters
        ----------
        query
            Current text in the search input.
        href
            Current URL, used only to detect navigation.
        selection
            Selection event, including clicks on the current URL.

        Returns
        -------
        tuple[str | object, list[Div] | Div]
            New input value and the results to show below it.
        """
        if ctx.triggered_id in ("app-location", "sidebar-search-jump"):
            return "", []

        query = (query or "").strip().lower()
        if not query:
            return no_update, []

        matches = [
            entry
            for entry in entries
            if query in entry.get("search_text", entry["label"]).lower()
        ]
        matches.sort(
            key=lambda entry: (
                not entry["label"].lower().startswith(query),
                entry["label"].lower(),
            )
        )

        if not matches:
            return no_update, Div("No matches", className="mlpeg-search-empty")

        return no_update, [
            Div(
                Link(
                    [
                        Span(entry["label"], className="mlpeg-search-label"),
                        Span(entry["kind"], className="mlpeg-search-kind"),
                    ],
                    href=entry["href"],
                    className="mlpeg-search-result",
                ),
                id={"type": "search-result", "href": entry["href"]},
                n_clicks=0,
            )
            for entry in matches[:MAX_RESULTS]
        ]

    # the card named in the URL hash is mounted by the page callback a moment
    # after navigation, so poll for its toggle, expand it and scroll to it
    clientside_callback(
        """
        function(href, clicks) {
            var nu = window.dash_clientside.no_update;
            var ctx = window.dash_clientside.callback_context;
            var trigger = (ctx.triggered || [])[0];
            var selected = trigger && trigger.prop_id.startsWith('{');
            var target = href;
            if (selected) {
                // Ignore result-list mounting/removal, which also changes ALL.
                if (!clicks || !clicks.some(n => n > 0)) return nu;
                var id = JSON.parse(trigger.prop_id.slice(0, -9));
                target = id.href;
                document.body.classList.remove('sidebar-open');
            }

            var token = (window.mlpegSearchJumpToken || 0) + 1;
            window.mlpegSearchJumpToken = token;
            var url = new URL(target, window.location.href);
            var selection = selected ? {token: token} : nu;
            if (!url.hash || url.hash.length < 2) return selection;
            var name;
            try {
                name = decodeURIComponent(url.hash.slice(1));
            } catch (e) {
                return selection;
            }
            var toggleId = JSON.stringify({index: name, type: "bench-toggle"});
            var tries = 0;
            function current() {
                return window.mlpegSearchJumpToken === token;
            }
            function openCard() {
                if (!current()) return;
                var arrived = window.location.pathname === url.pathname
                    && window.location.hash === url.hash;
                var toggle = arrived && document.getElementById(toggleId);
                if (!toggle) {
                    if (tries++ < 100) setTimeout(openCard, 100);
                    return;
                }
                // Ask for the card to be open, rather than clicking its
                // toggle: a jump can be triggered more than once for a single
                // selection (the result click and the href change it causes),
                // and a toggle would then close what the first one opened.
                if (toggle.getAttribute("aria-expanded") !== "true") {
                    window.dash_clientside.set_props(
                        "bench-open-request", {data: {name: name, token: token}}
                    );
                }
                var card = toggle.closest(".mlpeg-bench-card") || toggle;
                card.scrollIntoView({behavior: "smooth", block: "start"});
                setTimeout(function() {
                    if (current() && card.isConnected) {
                        card.scrollIntoView({behavior: "smooth", block: "start"});
                    }
                }, 800);
            }
            openCard();
            return selection;
        }
        """,
        Output("sidebar-search-jump", "data"),
        Input("app-location", "href"),
        Input({"type": "search-result", "href": ALL}, "n_clicks"),
    )
