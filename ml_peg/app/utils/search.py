"""Sidebar search box for jumping to a category, test suite or benchmark."""

from __future__ import annotations

import re
from urllib.parse import quote

from dash import ALL, Input, Output, callback, clientside_callback, ctx, no_update
from dash.dcc import Input as SearchInput
from dash.dcc import Link, Store
from dash.html import Div, Label, Span

from ml_peg.app.utils.speed import SPEED_LEVELS
from ml_peg.app.utils.theory import (
    REFERENCE_CATEGORIES,
    reference_category,
    summarise_theory,
    theory_families,
)

MAX_RESULTS = 8
_CATEGORY_NAMES = {name.casefold() for name in REFERENCE_CATEGORIES}

#: Levels of theory shown as badges on one result, before the speed badge.
MAX_THEORY_BADGES = 2

#: Every searchable field, and the extra names a query may call it by. A term
#: written ``<field>:<value>``, or ``<alias>:<value>``, matches only that field;
#: a bare term matches any of them.
SEARCH_FIELDS: dict[str, tuple[str, ...]] = {
    "name": ("benchmark",),
    "kind": (),
    "category": ("cat",),
    "description": ("desc",),
    "metric": (),
    "theory": ("level",),
    "speed": ("cost",),
}

#: Every name a query can restrict a term with, mapped to its field.
_FIELD_BY_ALIAS: dict[str, str] = {
    alias: field
    for field, aliases in SEARCH_FIELDS.items()
    for alias in (field, *aliases)
}

# Fields an unrestricted term searches. `kind` is excluded: it holds the words
# "benchmark", "category" and "test suite", so a bare "cat" typed on the way to
# "catalysis" would match every category page.
_BARE_FIELDS: tuple[str, ...] = tuple(
    field for field in SEARCH_FIELDS if field != "kind"
)

# Start of the line `load_metrics_config` appends to each metric's tooltip.
_THEORY_LINE_PREFIX = "level of theory:"

# Columns every benchmark table carries, with boilerplate tooltips to match.
# Indexing them would make `metric:score` (or a search for "model identifier")
# match every benchmark, so they are not treated as metrics. "Model" is the
# name one older table gives its model column.
_RESERVED_COLUMNS = frozenset({"MLIP", "Model", "Score", "id", "link"})

# A term is an optional `field:` prefix followed by either a quoted phrase or a
# run of non-space characters, so `theory:"CCSD(T)/CBS"` stays one term.
_TERM_PATTERN = re.compile(r'(?:([A-Za-z]+):)?(?:"([^"]*)"|(\S+))')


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
            Div(
                "Filter with theory: metric: speed: category:",
                className="mlpeg-search-hint",
                title=(
                    "Searching matches names, descriptions, metrics and levels "
                    "of theory. Try theory:GGA or theory:Meta-GGA. "
                    "Quote names with spaces, for example "
                    'theory:"coupled cluster" metric:MAE speed:fast'
                ),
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


def _speed_terms(speed: str | None) -> list[str]:
    """
    Describe a speed level in the words a search for it might use.

    The level's runtime ("Under 10 min") is left out: it is UI copy rather than
    a term anyone searches for, and indexing it makes a bare "min" match every
    fast benchmark. The level name and its label are both indexed, along with a
    spaced form of them, since nobody types the punctuation in "multi_day" or
    "Multi-day".

    Parameters
    ----------
    speed
        Speed level name, or None when the benchmark carries no speed marker.

    Returns
    -------
    list[str]
        Searchable speed terms, empty when the benchmark has no speed level.
    """
    level = SPEED_LEVELS.get(speed) if speed else None
    if level is None:
        return []

    terms = [speed, level["label"]]

    return [*terms, re.sub(r"[-_]", " ", " ".join(terms))]


def _badges(metadata: dict[str, list[str]], speed: str | None) -> list[dict[str, str]]:
    """
    Build the badges summarising a benchmark under its search result.

    Theory badges name the family rather than the raw level: a benchmark can
    measure against several, and "DFT" fits the sidebar where
    "wB97X-D3/def2-TZVP" does not. The levels behind each family are kept as
    hover text, so summarising them loses nothing.

    Parameters
    ----------
    metadata
        Metric metadata of the benchmark, as collected by ``metric_metadata``.
    speed
        Speed level name, or None when the benchmark carries no speed marker.

    Returns
    -------
    list[dict[str, str]]
        Badges, each with the text shown and the hover text explaining it.
    """
    levels = metadata.get("theory_labels", [])
    badges = [
        {
            "text": family,
            "title": ", ".join(
                level for level in levels if family in theory_families(level)
            ),
        }
        for family in metadata.get("theory_families", [])[:MAX_THEORY_BADGES]
    ]

    level = SPEED_LEVELS.get(speed) if speed else None
    if level is not None:
        badges.append({"text": level["label"], "title": level["tooltip"]})

    return badges


def _entry(
    label: str,
    kind: str,
    href: str,
    *,
    fields: dict[str, list[str]] | None = None,
    badges: list[dict[str, str]] | None = None,
) -> dict[str, object]:
    """
    Build one searchable entry.

    Parameters
    ----------
    label
        Text shown as the result's title.
    kind
        Text shown beside the label: the category of a benchmark, or
        "Category"/"Test suite" for a page.
    href
        Target of the result.
    fields
        Searchable text of each field, as a list of fragments. Anything given
        for ``name`` is searchable alongside the label rather than instead of
        it, and ``kind`` defaults to the argument above. Default is None.
    badges
        Short metadata labels shown under the result, as built by ``_badges``.
        Default is None.

    Returns
    -------
    dict[str, object]
        Entry with its per-field search text folded to lowercase.
    """
    fragments = dict(fields or {})
    fragments["name"] = [label, *fragments.get("name", ())]
    fragments.setdefault("kind", [kind])

    return {
        "label": label,
        "kind": kind,
        "href": href,
        "badges": badges or [],
        "theory_terms": [term.casefold() for term in fragments.get("theory", [])],
        "fields": {
            field: " ".join(fragments.get(field, [])).casefold()
            for field in SEARCH_FIELDS
        },
    }


def build_search_entries(
    category_paths: dict[str, str],
    test_suite_paths: dict[str, str],
    test_suite_labels: dict[str, str],
    category_views: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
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
    list[dict[str, object]]
        Entries with a display label, a kind shown next to it, a target href,
        the badges shown under the result, and the text of each searchable
        field.
    """
    entries = [
        _entry(
            category_title,
            "Category",
            category_path,
            fields={"kind": ["category"], "category": [category_title]},
        )
        for category_title, category_path in category_paths.items()
    ]

    entries.extend(
        _entry(
            test_suite_labels[test_suite_id],
            "Test suite",
            test_suite_path,
            # The id names the page in its URL, and differs from the label
            # ("mlip_arena" against "MLIP Arena"), so it is a name to search by
            fields={"kind": ["test suite"], "name": [test_suite_id]},
        )
        for test_suite_id, test_suite_path in test_suite_paths.items()
    )

    # benchmarks link to their category page with the card name in the hash
    for category_title, category_view in category_views.items():
        category_path = category_paths[category_title]
        for test in category_view["tests"]:
            metadata = test.get("metric_metadata") or {}
            speed = test.get("speed")
            levels = metadata.get("theory_labels", [])
            categories = sorted(
                {
                    category
                    for level in levels
                    if (category := reference_category(level))
                }
            )
            entries.append(
                _entry(
                    test["name"],
                    category_title,
                    f"{category_path}#{quote(test['name'])}",
                    fields={
                        "kind": ["benchmark"],
                        "category": [category_title],
                        "description": [test.get("description", "")],
                        "metric": (
                            metadata.get("metrics", [])
                            + metadata.get("metric_docs", [])
                        ),
                        "theory": (
                            levels + metadata.get("theory_families", []) + categories
                        ),
                        "speed": _speed_terms(speed),
                    },
                    badges=_badges(metadata, speed),
                )
            )

    return entries


def parse_query(query: str) -> list[tuple[str | None, str]]:
    """
    Split a query into its terms, resolving any ``field:`` prefixes.

    An unrecognised prefix is not treated as a field, so a term such as
    ``http://example.com`` is still searched for literally. A field with
    nothing after it yet, as while ``theory:PBE`` is being typed, is dropped
    rather than searched for, so the results do not blink away mid-word.

    Parameters
    ----------
    query
        Raw text typed into the search box.

    Returns
    -------
    list[tuple[str | None, str]]
        One ``(field, value)`` pair per term, with None for an unrestricted
        term. Values are folded to lowercase.
    """
    terms: list[tuple[str | None, str]] = []

    for prefix, quoted, bare in _TERM_PATTERN.findall(query):
        field = _FIELD_BY_ALIAS.get(prefix.casefold()) if prefix else None
        value = quoted if bare == "" else bare
        if field is None and prefix:
            # Not a field after all: search for the term as it was written.
            value = f"{prefix}:{value}"
        value = value.strip().casefold()
        if not value:
            continue

        # A field still being typed arrives as one bare term, `theory:`, since
        # the pattern needs a value to read the prefix as one.
        if value.endswith(":") and value[:-1] in _FIELD_BY_ALIAS:
            continue

        terms.append((field, value))

    return terms


def match_entries(
    entries: list[dict[str, object]], query: str
) -> list[dict[str, object]]:
    """
    Find the entries matching every term of a query.

    Parameters
    ----------
    entries
        Searchable entries, as built by ``build_search_entries``.
    query
        Raw text typed into the search box.

    Returns
    -------
    list[dict[str, object]]
        Matching entries, with those whose label starts with the query first
        and alphabetical within each group.
    """
    terms = parse_query(query)
    if not terms:
        return []

    def matches(entry: dict[str, object]) -> bool:
        """
        Check an entry against every term of the query.

        Parameters
        ----------
        entry
            Entry to test.

        Returns
        -------
        bool
            Whether the entry matches all terms.
        """
        fields = entry["fields"]
        for field, value in terms:
            # Match whole category names so GGA excludes Meta-GGA and GGA + U.
            if field == "theory" and value in _CATEGORY_NAMES:
                if value not in entry["theory_terms"]:
                    return False
            elif field:
                if value not in fields.get(field, ""):
                    return False
            elif not any(value in fields[bare] for bare in _BARE_FIELDS):
                return False
        return True

    # Only unrestricted terms are typed to reach a known name, so the
    # starts-with boost ignores field-restricted ones.
    leading = next((value for field, value in terms if field is None), "")

    return sorted(
        filter(matches, entries),
        key=lambda entry: (
            not entry["label"].casefold().startswith(leading),
            entry["label"].casefold(),
        ),
    )


def build_result_content(
    entry: dict[str, object], status: Span | None = None
) -> list[Div]:
    """
    Build the body of a search result: name, kind and badges.

    Parameters
    ----------
    entry
        Search entry, as built by ``build_search_entries``.
    status
        Optional marker shown after the kind, e.g. whether it is collected.

    Returns
    -------
    list[Div]
        Name line and badge row.
    """
    return [
        Div(
            [
                Span(entry["label"], className="mlpeg-search-label"),
                Span(entry["kind"], className="mlpeg-search-kind"),
                *([status] if status is not None else []),
            ],
            className="mlpeg-search-line",
        ),
        Div(
            [
                Span(
                    badge["text"],
                    className="mlpeg-search-badge",
                    # Native tooltip rather than the CSS one the card badges
                    # draw: it needs no room made for it in a crowded sidebar.
                    title=badge["title"] or None,
                )
                for badge in entry["badges"]
            ],
            className="mlpeg-search-badges",
        ),
    ]


def register_search_callbacks(entries: list[dict[str, object]]) -> None:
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

        if not (query or "").strip():
            return no_update, []

        matches = match_entries(entries, query)

        if not matches:
            return no_update, Div("No matches", className="mlpeg-search-empty")

        results = [
            Div(
                Link(
                    build_result_content(entry),
                    href=entry["href"],
                    className="mlpeg-search-result",
                ),
                id={"type": "search-result", "href": entry["href"]},
                n_clicks=0,
            )
            for entry in matches[:MAX_RESULTS]
        ]

        if len(matches) > MAX_RESULTS:
            results.append(
                Div(
                    f"+{len(matches) - MAX_RESULTS} more",
                    className="mlpeg-search-more",
                )
            )

        return no_update, results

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
                // The card grows as it expands and its plots mount, so where
                // it sits moves under the first scroll; a second one lands it
                // properly. But by then the reader may have scrolled on
                // themselves, and yanking the page back reads as the app
                // jumping on its own, so their own scrolling cancels it.
                var moved = false;
                var scrollKeys = [
                    "ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End",
                    " "
                ];
                var events = ["wheel", "touchmove", "keydown"];
                function markMoved(event) {
                    // Typing a new query is not scrolling, so only the keys
                    // that move the page count.
                    if (event.type === "keydown"
                        && scrollKeys.indexOf(event.key) === -1) return;
                    moved = true;
                }
                events.forEach(function(name) {
                    window.addEventListener(name, markMoved, {passive: true});
                });
                setTimeout(function() {
                    events.forEach(function(name) {
                        window.removeEventListener(name, markMoved);
                    });
                    if (!moved && current() && card.isConnected) {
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
