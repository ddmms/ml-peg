"""
User-defined benchmark collections: a test suite you assemble in the browser.

A collection is nothing more than a list of benchmark names held in a store.
The page it renders mirrors a test suite page — summary table, weight controls
and lazy-mounted benchmark cards — but its membership is chosen at runtime, so
the parts Dash needs at build time are registered once over *every* benchmark
and narrowed to the current members afterwards:

- the summary table is built with a column for every benchmark, and shows
  only the members';
- membership is mirrored into the table's own weight store, since the score is
  a weighted mean and a zero-weighted column contributes nothing. That store is
  the collection's own, so weights set here do not touch the categories.

Only one collection exists at a time. Definitions are small (a list of names),
so the active one is kept in session storage and rebuilt on demand rather than
being given a page of its own.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from dash import (
    ALL,
    ClientsideFunction,
    Input,
    Output,
    Patch,
    State,
    callback,
    clientside_callback,
    ctx,
    get_asset_url,
    no_update,
)
from dash.dash_table import DataTable
from dash.dcc import Input as TextInput
from dash.dcc import Store
from dash.html import H1, H3, Br, Button, Div, Label, Span

from ml_peg.analysis.utils.utils import update_score_style
from ml_peg.app.utils.build_components import (
    build_benchmark_card,
    build_collapse_controls,
    build_download_controls,
    build_loading_summary_table,
    build_suite_heading,
    build_summary_table,
    build_weight_components,
    table_wrapper_style,
    weight_grid_template,
)
from ml_peg.app.utils.register_callbacks import register_benchmark_to_group_callback
from ml_peg.app.utils.search import build_result_content, match_entries
from ml_peg.app.utils.utils import (
    HIDE_COLUMN_WIDTH,
    RESERVED_TABLE_COLUMNS,
    default_weight_store_data,
)

#: Route the collection page is served on.
COLLECTION_PATH = "/custom-suite"

#: Name the page goes by in the sidebar and its heading.
COLLECTION_TITLE = "Custom suite"

#: Id of the collection summary table. Deliberately not ending in
#: "-summary-table": that suffix is what makes a group table write its score
#: into the overall summary, and a collection must not add itself to the total.
COLLECTION_TABLE_ID = "collection-table"

#: Group key used when registering the benchmark-to-collection score callback.
COLLECTION_GROUP = "collection"

#: Never-clicked button the shared weight editor resets on, so the visible reset
#: button is handled by the collection's own callback alone. The editor can
#: only reset to fixed defaults, which cannot follow membership.
WEIGHT_RESET_SINK_ID = "collection-weight-reset-sink"

#: Store holding the names of the benchmarks in the active collection.
COLLECTION_STORE_ID = "collection-store"

#: Store remembering the weight given to each member, by score column. Kept
#: apart from the table's weight store, where a non-member's zero and a
#: deliberate zero look the same.
REMEMBERED_WEIGHTS_ID = "collection-remembered-weights"

#: Most query matches listed at once; "Add all" still takes every match.
MAX_QUERY_RESULTS = 12

#: How the summary card is hidden while the collection is empty. Not
#: ``display: none``: a DataTable with no computed width sends dash_table's
#: resize handler into unbounded recursion, which takes the page down with it.
HIDDEN_SUMMARY_STYLE = {"visibility": "hidden", "height": 0, "overflow": "hidden"}


class BenchmarkEntry(TypedDict):
    """Everything the collection page needs about one benchmark."""

    name: str
    category: str
    category_key: str
    layout: Div
    table: DataTable


def build_benchmark_index(
    category_views: dict[str, dict[str, object]],
    all_tables: dict[str, dict[str, DataTable]],
) -> dict[str, BenchmarkEntry]:
    """
    Flatten the per-category views into one benchmark lookup.

    Parameters
    ----------
    category_views
        Category metadata, including each benchmark's layout.
    all_tables
        Benchmark tables, grouped by category directory name.

    Returns
    -------
    dict[str, BenchmarkEntry]
        Every benchmark, keyed by name, in category then benchmark order.

    Raises
    ------
    ValueError
        If two categories contain a benchmark of the same name, which would
        make a collection's membership ambiguous.
    """
    tables_by_name: dict[str, DataTable] = {}
    category_keys = {}
    for key, tables in all_tables.items():
        category_keys.update(dict.fromkeys(tables, key))
        tables_by_name.update(tables)

    index: dict[str, BenchmarkEntry] = {}
    for category_title, category_view in sorted(category_views.items()):
        for test in category_view["tests"]:
            name = test["name"]
            if name in index:
                raise ValueError(
                    f"Benchmark '{name}' appears in both "
                    f"'{index[name]['category']}' and '{category_title}'; "
                    "collection membership is keyed by name, so names must be "
                    "unique."
                )
            index[name] = {
                "name": name,
                "category": category_title,
                "category_key": category_keys[name],
                "layout": test["layout"],
                "table": tables_by_name[name],
            }

    return index


def build_collection_table(index: dict[str, BenchmarkEntry]) -> DataTable:
    """
    Build the collection summary table, covering every benchmark.

    Every benchmark gets a column so the table can be built before any
    collection exists. It is built fully weighted, which is what bakes each
    benchmark's score into the table's rows; membership zeroes the weights of
    everything outside the collection at runtime.

    Parameters
    ----------
    index
        Every benchmark, as built by ``build_benchmark_index``.

    Returns
    -------
    DataTable
        Summary table with one column per benchmark.
    """
    return build_summary_table(
        {name: entry["table"] for name, entry in index.items()},
        table_id=COLLECTION_TABLE_ID,
        description="Benchmarks you have picked",
    )


def benchmark_columns(table: DataTable) -> list[str]:
    """
    List the benchmark score columns of a summary table.

    Parameters
    ----------
    table
        Summary table to read the columns from.

    Returns
    -------
    list[str]
        Column ids, excluding the reserved ones (MLIP, Score and friends).
    """
    return [
        column["id"]
        for column in table.columns
        if column.get("id") not in RESERVED_TABLE_COLUMNS
    ]


def collection_weights(
    members: list[str],
    columns: list[str],
    current: dict[str, float] | None,
    remembered: dict[str, float] | None,
) -> dict[str, float]:
    """
    Express membership as weights over the collection table's columns.

    A member gets the weight remembered for it, even a deliberate zero, or full
    weight if it has none yet; everything else is zeroed, which is what keeps
    it out of the score.

    Parameters
    ----------
    members
        Names of the benchmarks in the collection.
    columns
        All benchmark score columns of the collection table.
    current
        Weights currently in the store, or None before anything is stored.
    remembered
        Weights remembered for members, by score column.

    Returns
    -------
    dict[str, float]
        Weight for every column of the table, plus a zero for any stored
        column the table no longer has, which would otherwise count fully.
    """
    remembered = remembered or {}
    wanted = {f"{name} Score" for name in members}

    weights = dict.fromkeys(current or {}, 0.0)
    for column in columns:
        weights[column] = (
            float(remembered.get(column, 1.0)) if column in wanted else 0.0
        )

    return weights


def changed_keys(current: dict | None, new: dict) -> Patch | object:
    """
    Patch a stored dict to new values, touching only the keys that differ.

    Writing only what changed leaves any key edited in the meantime (e.g. a
    weight typed while a membership change was in flight) as the user set it.

    Parameters
    ----------
    current
        Stored dict.
    new
        Values to store.

    Returns
    -------
    Patch | object
        Patch assigning the changed keys, or ``no_update`` if none changed.
    """
    current = current or {}
    patch = Patch()
    changed = False
    for key, value in new.items():
        if current.get(key) != value:
            patch[key] = value
            changed = True

    return patch if changed else no_update


def resolve_query(entries: list[dict[str, object]], query: str) -> list[str]:
    """
    Find the benchmarks matching a sidebar-search query.

    Parameters
    ----------
    entries
        Search entries, as built by ``build_search_entries``.
    query
        Query in sidebar-search syntax, e.g. ``theory:PBE speed:fast``.

    Returns
    -------
    list[str]
        Names of the matching benchmarks, excluding category and test suite
        pages, which are not things a collection can contain.
    """
    return [
        str(entry["label"])
        for entry in match_entries(entries, query)
        if entry["fields"]["kind"] == "benchmark"
    ]


def build_collection_controls(index: dict[str, BenchmarkEntry]) -> Div:
    """
    Build the search, category browser and selected benchmark controls.

    Parameters
    ----------
    index
        Every benchmark, as built by ``build_benchmark_index``.

    Returns
    -------
    Div
        Collection builder controls.
    """
    groups: dict[str, list[str]] = {}
    for name, entry in index.items():
        groups.setdefault(entry["category"], []).append(name)

    catalog = []
    for title, names in groups.items():
        icon = f"ui/categories/{index[names[0]]['category_key']}.webp"
        available = (Path(__file__).parents[1] / "data" / icon).is_file()
        catalog.append(
            {
                "title": title,
                "names": names,
                "icon": get_asset_url(icon) if available else None,
            }
        )

    return Div(
        [
            Div(
                [
                    Label("Find benchmarks", htmlFor="collection-query"),
                    Div(
                        [
                            TextInput(
                                id="collection-query",
                                type="search",
                                debounce=False,
                                autoComplete="off",
                                placeholder=(
                                    "Search names, metrics, theory… "
                                    "e.g. theory:GGA speed:fast"
                                ),
                                className="mlpeg-search-input",
                            ),
                            Button(
                                "Add all",
                                id="collection-add",
                                n_clicks=0,
                                disabled=True,
                                className=(
                                    "mlpeg-collection-btn mlpeg-collection-btn--primary"
                                ),
                            ),
                        ],
                        className="mlpeg-collection-row",
                    ),
                    Div(
                        id="collection-query-results",
                        className="mlpeg-search-results mlpeg-collection-results",
                    ),
                ],
                className="mlpeg-collection-field",
            ),
            Store(id="collection-catalog", data=catalog),
            Store(id="collection-selection"),
            Div(
                [
                    Button(
                        "Browse by category",
                        id="collection-browse",
                        n_clicks=0,
                        className="mlpeg-collection-btn",
                        **{"aria-haspopup": "dialog"},
                    ),
                    Div(
                        id="collection-picker", **{"aria-label": "Selected benchmarks"}
                    ),
                    Button(
                        "Clear",
                        id="collection-clear",
                        n_clicks=0,
                        className="mlpeg-collection-btn",
                    ),
                ],
                className="mlpeg-collection-row mlpeg-suite-members",
            ),
        ],
        className="mlpeg-collection-controls",
    )


def build_query_results(
    matches: list[dict[str, object]], members: set[str]
) -> list[Button | Div] | Div:
    """
    Render matching benchmarks as toggles, styled like sidebar results.

    Parameters
    ----------
    matches
        Matching benchmark search entries.
    members
        Names already in the collection.

    Returns
    -------
    list[Button | Div] | Div
        One toggle per shown match, or a note when nothing matches.
    """
    if not matches:
        return Div("No benchmarks match", className="mlpeg-search-empty")

    results = []
    for entry in matches[:MAX_QUERY_RESULTS]:
        name = str(entry["label"])
        added = name in members
        results.append(
            Button(
                build_result_content(
                    entry,
                    Span(
                        "Added" if added else "Add",
                        className="mlpeg-collection-status"
                        + (" mlpeg-collection-status--added" if added else ""),
                    ),
                ),
                id={"type": "collection-result", "index": name},
                n_clicks=0,
                title=f"Remove {name}" if added else f"Add {name}",
                className="mlpeg-search-result mlpeg-collection-result",
                **{"aria-pressed": "true" if added else "false"},
            )
        )

    if len(matches) > MAX_QUERY_RESULTS:
        results.append(
            Div(
                f"+{len(matches) - MAX_QUERY_RESULTS} more",
                className="mlpeg-search-more",
            )
        )

    return results


def _empty_state() -> list[Div | H3 | Span]:
    """
    Build the note shown in place of a score when nothing is collected.

    Returns
    -------
    list[Div | H3 | Span]
        Heading and prompt for an empty collection.
    """
    return [
        H3("No benchmarks picked yet", className="mlpeg-collection-empty-title"),
        Span(
            "Browse by category or search above to add benchmarks.",
            className="mlpeg-collection-hint",
        ),
    ]


def build_collection_page_layout(
    index: dict[str, BenchmarkEntry],
    table: DataTable,
    weight_components: Div,
) -> Div:
    """
    Build the collection page.

    The membership-dependent parts (summary table columns and the benchmark
    cards) are filled in by ``register_collection_callbacks``, so this layout is
    built once and reused on every visit.

    Parameters
    ----------
    index
        Every benchmark, as built by ``build_benchmark_index``.
    table
        Collection summary table.
    weight_components
        Weight controls for the collection summary table.

    Returns
    -------
    Div
        Collection page layout.
    """
    # Keep all scores in the computed store, but never mount the entire
    # benchmark matrix while waiting for the session selection to arrive.
    initial = copy(table)
    initial.columns = [c for c in table.columns if c["id"] in RESERVED_TABLE_COLUMNS]
    initial.data = []
    initial.tooltip_data = []
    initial.style_data_conditional = []

    return Div(
        [
            H1(COLLECTION_TITLE),
            Div(
                (
                    "Build your own test suite from benchmarks in any category. "
                    "The score is weighted across the benchmarks you pick and "
                    "is kept out of the overall summary. Weights set here are "
                    "the suite's own. Thresholds and model filters are shared "
                    "with every other page. A model missing any picked "
                    "benchmark has no suite score, as on category pages."
                ),
                className="mlpeg-chip",
            ),
            build_collection_controls(index),
            Div(_empty_state(), id="collection-empty"),
            # Names of the benchmark cards on the page, so membership changes
            # add and remove cards instead of rebuilding (and collapsing) them.
            Store(id="collection-rendered", storage_type="memory", data=[]),
            Button(id=WEIGHT_RESET_SINK_ID, n_clicks=0, hidden=True),
            Div(
                Div(
                    Div(
                        [
                            build_download_controls(table.id, row=True),
                            build_loading_summary_table(initial),
                            Br(),
                            Div(weight_components, className="mlpeg-controls-panel"),
                        ],
                        id="collection-table-wrapper",
                        style=table_wrapper_style(table),
                    ),
                    className="mlpeg-table-scroll",
                ),
                className="mlpeg-summary-card",
                id="collection-summary",
                style=HIDDEN_SUMMARY_STYLE,
            ),
            build_collapse_controls(),
            Div([], id="collection-benchmarks", className="mlpeg-benchmark-grid"),
        ]
    )


def update_members(
    selected: list[str] | None,
    trigger: str | dict | None,
    query_matches: list[str],
) -> list[str]:
    """
    Apply one membership action to the current selection.

    Parameters
    ----------
    selected
        Benchmarks currently picked.
    trigger
        Id of the control that fired: the add-all or clear button, or a
        pattern id for a result toggle or a card's remove button.
    query_matches
        Benchmarks matching the current query, for add-all.

    Returns
    -------
    list[str]
        New selection.
    """
    selected = list(selected or [])

    if trigger == "collection-clear":
        return []
    if trigger == "collection-add":
        return selected + [name for name in query_matches if name not in selected]
    if not isinstance(trigger, dict):
        return selected

    name = trigger["index"]
    if trigger["type"] == "collection-remove" or name in selected:
        return [member for member in selected if member != name]

    return [*selected, name]


def rescore_rows(
    rows: list[dict] | None, weights: dict[str, float], columns: list[str]
) -> list[dict] | object:
    """
    Recompute saved collection scores against the given weights.

    The shared group callback rescores only when it sees a weight or benchmark
    score change, which on arrival depends on callback timing, so scores saved
    under other weights (an earlier session, or an older build) could otherwise
    be shown until the next edit.

    Columns the table no longer has, left in rows saved by an older build, are
    dropped: scoring counts a column with no weight fully, so otherwise any
    weight write that omits it would bring a removed benchmark back.

    Parameters
    ----------
    rows
        Saved collection rows.
    weights
        Membership weights to score with.
    columns
        Benchmark score columns the table has.

    Returns
    -------
    list[dict] | object
        Rescored rows, or ``no_update`` when they are already current.
    """
    if not rows:
        return no_update

    known = {*columns, *RESERVED_TABLE_COLUMNS}
    current = [{key: row[key] for key in row if key in known} for row in rows]
    stale = any(len(row) != len(old) for row, old in zip(current, rows, strict=True))

    rescored, _ = update_score_style(current, weights)
    if not stale and all(
        old.get("Score") == new.get("Score")
        for old, new in zip(rows, rescored, strict=True)
    ):
        return no_update

    return rescored


def build_narrower(table: DataTable, weight_components: Div):  # noqa: ANN201
    """
    Make a function fitting the table and its weight inputs to the members.

    Hiding table columns leaves its wrapper, and the weight grid lined up under
    it, sized for every benchmark; this resizes both to the columns shown and
    hides the weight inputs of the rest.

    Parameters
    ----------
    table
        Collection summary table.
    weight_components
        Weight controls built for the table.

    Returns
    -------
    Callable[[list[str]], tuple[dict, ...]]
        Maps member names to the wrapper style, the weight grid style, then a
        style for each benchmark's weight input.
    """
    columns = benchmark_columns(table)
    widths = table.column_widths
    grid_style = weight_components[f"{table.id}-weight-grid"].style
    cell_styles = {
        column: weight_components[f"{table.id}-{column}-input-cell"].style
        for column in columns
    }

    def narrow(members: list[str]) -> tuple[dict, ...]:
        """
        Fit the layout to the members.

        Parameters
        ----------
        members
            Names of the benchmarks in the collection.

        Returns
        -------
        tuple[dict, ...]
            Wrapper style, weight grid style, then each weight input cell's
            style, flat as Dash expects its outputs.
        """
        wanted = {f"{name} Score" for name in members}
        shown = [column for column in columns if column in wanted]
        total = HIDE_COLUMN_WIDTH + sum(
            widths[column] for column in ("MLIP", "Score", *shown)
        )

        return (
            table_wrapper_style(table, total=total),
            {
                **grid_style,
                "gridTemplateColumns": weight_grid_template(table, shown, widths),
            },
            *(
                cell_styles[column]
                if column in wanted
                else {**cell_styles[column], "display": "none"}
                for column in columns
            ),
        )

    return narrow


def register_collection_callbacks(
    index: dict[str, BenchmarkEntry],
    table: DataTable,
    weight_components: Div,
    search_entries: list[dict[str, object]],
) -> None:
    """
    Register the callbacks driving the collection page.

    Parameters
    ----------
    index
        Every benchmark, as built by ``build_benchmark_index``.
    table
        Collection summary table.
    weight_components
        Weight controls for the table, narrowed alongside its columns.
    search_entries
        Search entries, used to turn a query into benchmark names.
    """
    columns = benchmark_columns(table)
    narrow = build_narrower(table, weight_components)
    benchmark_entries = [
        entry for entry in search_entries if entry["fields"]["kind"] == "benchmark"
    ]

    # The native dialog lives outside the page that the router replaces.
    clientside_callback(
        ClientsideFunction(namespace="suite", function_name="closePicker"),
        Input("app-location", "pathname"),
        prevent_initial_call=True,
    )

    clientside_callback(
        ClientsideFunction(namespace="suite", function_name="browse"),
        Output("collection-selection", "data", allow_duplicate=True),
        Input("collection-browse", "n_clicks"),
        State("collection-catalog", "data"),
        State("collection-selection", "data"),
        prevent_initial_call=True,
    )

    @callback(
        Output("collection-query-results", "children"),
        Output("collection-add", "children"),
        Output("collection-add", "disabled"),
        Input("collection-query", "value"),
        Input("collection-selection", "data"),
    )
    def show_matches(
        query: str | None, selected: list[str] | None
    ) -> tuple[list | Div, str, bool]:
        """
        Preview the benchmarks matching the query as it is typed.

        Parameters
        ----------
        query
            Query in sidebar-search syntax.
        selected
            Benchmarks already picked, marked as added in the results.

        Returns
        -------
        tuple[list | Div, str, bool]
            Results, the add-all button's label, and whether it is disabled.
        """
        if not (query or "").strip():
            return [], "Add all", True

        matches = match_entries(benchmark_entries, query)
        members = set(selected or [])
        missing = sum(entry["label"] not in members for entry in matches)

        return (
            build_query_results(matches, members),
            f"Add all {missing}" if missing else "Add all",
            not missing,
        )

    @callback(
        Output("collection-selection", "data"),
        Input("collection-add", "n_clicks"),
        Input("collection-clear", "n_clicks"),
        Input({"type": "collection-result", "index": ALL}, "n_clicks"),
        Input({"type": "collection-chip", "index": ALL}, "n_clicks"),
        Input({"type": "collection-remove", "index": ALL}, "n_clicks"),
        State("collection-query", "value"),
        State("collection-selection", "data"),
        prevent_initial_call=True,
    )
    def change_members(
        _add: int,
        _clear: int,
        _results: list[int],
        _chips: list[int],
        _removes: list[int],
        query: str | None,
        selected: list[str] | None,
    ) -> list[str]:
        """
        Add or remove benchmarks from the result toggles and buttons.

        Parameters
        ----------
        _add
            Clicks on the add-all button, used only as a trigger.
        _clear
            Clicks on the clear button, used only as a trigger.
        _results
            Clicks on the result toggles, used only as a trigger.
        _chips
            Clicks on the selected benchmark chips.
        _removes
            Clicks on the cards' remove buttons, used only as a trigger.
        query
            Query in sidebar-search syntax.
        selected
            Benchmarks already picked.

        Returns
        -------
        list[str]
            New selection.
        """
        # Results and cards remount with zero clicks whenever they re-render,
        # which fires this too; only a real click counts, wherever it falls
        # among the triggers batched into this call.
        clicked = next(
            (
                ctx.triggered_prop_ids[trigger["prop_id"]]
                for trigger in ctx.triggered
                if trigger["value"] and trigger["prop_id"] in ctx.triggered_prop_ids
            ),
            None,
        )
        if clicked is None:
            return no_update

        matched = resolve_query(benchmark_entries, query) if query else []

        return update_members(selected, clicked, matched)

    @callback(
        Output(COLLECTION_STORE_ID, "data"),
        Input("collection-selection", "data"),
        prevent_initial_call=True,
    )
    def store_members(selected: list[str] | None) -> list[str]:
        """
        Persist the picked benchmarks.

        Parameters
        ----------
        selected
            Benchmarks currently picked.

        Returns
        -------
        list[str]
            Names of the benchmarks in the collection, in index order.
        """
        picked = set(selected or [])

        return [name for name in index if name in picked]

    @callback(
        Output("collection-selection", "data", allow_duplicate=True),
        Input("collection-catalog", "data"),
        State(COLLECTION_STORE_ID, "data"),
        prevent_initial_call="initial_duplicate",
    )
    def restore_members(_options: list[dict], members: list[str] | None) -> list[str]:
        """
        Put the stored collection back into the picker on a fresh page visit.

        Parameters
        ----------
        _options
            Category catalog, used only as a mount trigger.
        members
            Benchmarks stored from an earlier visit.

        Returns
        -------
        list[str]
            Stored benchmarks, filtered to those the app still has.
        """
        return [name for name in (members or []) if name in index]

    def suite_items(names: list[str]) -> list[tuple[str, str | None]]:
        """
        Interleave category headings with the ordered cards.

        Parameters
        ----------
        names
            Benchmark names in category order.

        Returns
        -------
        list[tuple[str, str | None]]
            Category and benchmark pairs, with a missing name for headings.
        """
        items = []
        for name in names:
            category = index[name]["category"]
            if not items or items[-1][0] != category:
                items.append((category, None))
            items.append((category, name))
        return items

    def card(name: str, open_default: bool) -> Div:
        """
        Build a member's benchmark card, with its remove button.

        Parameters
        ----------
        name
            Benchmark name.
        open_default
            Whether the card starts expanded.

        Returns
        -------
        Div
            Benchmark card.
        """
        return build_benchmark_card(
            name,
            index[name]["layout"],
            open_default=open_default,
            action=Button(
                "×",
                id={"type": "collection-remove", "index": name},
                n_clicks=0,
                title=f"Remove {name} from the suite",
                className="mlpeg-bench-remove",
                **{"aria-label": f"Remove {name}"},
            ),
        )

    @callback(
        Output(table.id, "columns"),
        Output(f"{table.id}-weight-store", "data", allow_duplicate=True),
        Output(REMEMBERED_WEIGHTS_ID, "data", allow_duplicate=True),
        Output(f"{table.id}-computed-store", "data", allow_duplicate=True),
        Output("collection-benchmarks", "children"),
        Output("collection-rendered", "data"),
        Output("collection-picker", "children"),
        Output("collection-empty", "children"),
        Output("collection-summary", "style"),
        Output("collection-table-wrapper", "style"),
        Output(f"{table.id}-weight-grid", "style"),
        *(Output(f"{table.id}-{column}-input-cell", "style") for column in columns),
        # Driven by the picker rather than the store: the store is mounted for
        # the whole app and so does not change when this page is opened, while
        # the picker remounts on every visit and always reports its value.
        Input("collection-selection", "data"),
        State(REMEMBERED_WEIGHTS_ID, "data"),
        State(f"{table.id}-weight-store", "data"),
        State(f"{table.id}-computed-store", "data"),
        State("collection-rendered", "data"),
        State("bench-expand-store", "data"),
        prevent_initial_call="initial_duplicate",
        compress_payload=True,
    )
    def show_collection(
        members: list[str] | None,
        remembered: dict[str, float] | None,
        weights: dict[str, float] | None,
        rows: list[dict] | None,
        rendered: list[str] | None,
        expand_pref: str | None,
    ) -> tuple:
        """
        Narrow the page to the collection's members.

        Parameters
        ----------
        members
            Names of the benchmarks in the collection.
        remembered
            Weights remembered for members, by score column.
        weights
            Weights currently stored for the collection table.
        rows
            Saved collection rows, rescored against the membership weights.
        rendered
            Names of the benchmark cards currently on the page.
        expand_pref
            Persisted benchmark expansion preference.

        Returns
        -------
        tuple
            Table columns, membership weights, remembered weights with
            removed members forgotten, rescored rows, a patch to the benchmark
            cards and their names, selection chips, the empty-state note,
            the summary style and widths of the table and its weight inputs.
        """
        if not members and not rendered:
            return no_update
        # Index order, not the order they happened to be picked in
        picked = set(members or [])
        members = [name for name in index if name in picked]
        wanted = {f"{name} Score" for name in members}
        rendered = [name for name in rendered or [] if name in index]
        new_weights = collection_weights(members, columns, weights, remembered)

        # A benchmark taken off the page starts afresh if added back. Only
        # cards actually on the page count: the picker reports no members for
        # a moment while it mounts, which must not wipe what is remembered.
        forget = Patch()
        removed = [
            f"{name} Score"
            for name in rendered
            if name not in picked and f"{name} Score" in (remembered or {})
        ]
        for key in removed:
            del forget[key]

        # Patch headings alongside cards so changing categories never rebuilds
        # a surviving card or resets its expansion state.
        previous = suite_items(rendered)
        current = suite_items(members)
        cards = Patch()
        retained = set(previous) & set(current)
        for position in reversed(range(len(previous))):
            if previous[position] not in retained:
                del cards[position]
        start_open = expand_pref is None and picked.isdisjoint(rendered)
        for position, item in enumerate(current):
            if item in retained:
                continue
            category, name = item
            if name is None:
                cards.insert(position, build_suite_heading(category))
            else:
                open_card = expand_pref == "expanded" or (
                    start_open and name == members[0]
                )
                cards.insert(position, card(name, open_card))

        return (
            [
                column
                for column in table.columns
                if column["id"] not in columns or column["id"] in wanted
            ],
            changed_keys(weights, new_weights),
            forget if removed else no_update,
            rescore_rows(rows, new_weights, columns),
            cards if members != rendered else no_update,
            members,
            [
                Button(
                    [name, Span(" ×", **{"aria-hidden": "true"})],
                    id={"type": "collection-chip", "index": name},
                    className="mlpeg-suite-chip",
                    n_clicks=0,
                    **{"aria-label": f"Deselect {name}"},
                )
                for name in members
            ],
            [] if members else _empty_state(),
            {} if members else HIDDEN_SUMMARY_STYLE,
            *narrow(members),
        )

    @callback(
        Output(f"{table.id}-weight-store", "data", allow_duplicate=True),
        Input(f"{table.id}-reset-button", "n_clicks"),
        State("collection-selection", "data"),
        State(f"{table.id}-weight-store", "data"),
        prevent_initial_call=True,
    )
    def reset_weights(
        clicks: int, members: list[str] | None, weights: dict[str, float] | None
    ) -> Patch | object:
        """
        Reset members to full weight, keeping everything else out.

        The only writer on reset: the shared weight editor resets on a hidden
        button instead, as its fixed defaults cannot follow membership.

        Parameters
        ----------
        clicks
            Clicks on the weights reset button.
        members
            Benchmarks in the collection.
        weights
            Weights in the store, whose zeros for columns the table no longer
            has are kept.

        Returns
        -------
        Patch | object
            Default weights for the current membership, as a patch.
        """
        if not clicks:
            return no_update

        return changed_keys(
            weights, collection_weights(members or [], columns, weights, None)
        )

    @callback(
        Output(REMEMBERED_WEIGHTS_ID, "data", allow_duplicate=True),
        Input(f"{table.id}-weight-store", "data"),
        State("collection-rendered", "data"),
        State(REMEMBERED_WEIGHTS_ID, "data"),
        prevent_initial_call=True,
    )
    def remember_weights(
        weights: dict[str, float] | None,
        rendered: list[str] | None,
        remembered: dict[str, float] | None,
    ) -> Patch | object:
        """
        Remember the weights of the members on the page.

        Only cards on the page count, and they are set in the same response as
        their weights, so a weight store zeroed while the page mounts is never
        mistaken for the user's choice.

        Parameters
        ----------
        weights
            Weights in the collection table's store.
        rendered
            Names of the benchmark cards on the page.
        remembered
            Weights remembered so far.

        Returns
        -------
        Patch | object
            Patch with the members' current weights, or ``no_update``.
        """
        weights = weights or {}
        on_page = {
            f"{name} Score": weights[f"{name} Score"]
            for name in rendered or []
            if f"{name} Score" in weights
        }

        return changed_keys(remembered, on_page)


@dataclass
class Collection:
    """Everything the app needs to serve the collection page."""

    index: dict[str, BenchmarkEntry]
    table: DataTable
    weight_components: Div

    @property
    def stores(self) -> list[Store]:
        """
        Store the page needs mounted app-wide.

        Session rather than local storage: a collection is cheap to rebuild
        and is meant to be a scratch view, not a saved preference.

        Returns
        -------
        list[Store]
            Membership store, plus the summary table's computed and weight
            stores.
        """
        return [
            Store(id=COLLECTION_STORE_ID, storage_type="session", data=[]),
            Store(id=REMEMBERED_WEIGHTS_ID, storage_type="session", data={}),
            Store(
                id=f"{self.table.id}-computed-store",
                storage_type="session",
                data=self.table.data,
            ),
            # Zeroed, not the table's build-time weights: an empty collection
            # scores nothing, and membership raises the weights it needs.
            Store(
                id=f"{self.table.id}-weight-store",
                storage_type="session",
                data=dict.fromkeys(default_weight_store_data(self.table), 0.0),
            ),
        ]

    def build_page(self, search_entries: list[dict[str, object]]) -> Div:
        """
        Build the page and register its callbacks.

        Built once: the membership-dependent parts are filled in by the
        callbacks, so there is nothing per-visit to rebuild.

        Parameters
        ----------
        search_entries
            Search entries, used to turn a query into benchmark names.

        Returns
        -------
        Div
            Collection page layout.
        """
        register_collection_callbacks(
            self.index, self.table, self.weight_components, search_entries
        )

        return build_collection_page_layout(
            self.index, self.table, self.weight_components
        )


def build_collection(
    category_views: dict[str, dict[str, object]],
    all_tables: dict[str, dict[str, DataTable]],
) -> Collection:
    """
    Assemble the collection page's table and score callback.

    The table covers every benchmark and is narrowed to the chosen ones at
    runtime. It is registered like any other group, but under a table id that
    does not end in "-summary-table", so its score stays out of the overall
    summary.

    Parameters
    ----------
    category_views
        Category metadata, including each benchmark's layout.
    all_tables
        Benchmark tables, grouped by category directory name.

    Returns
    -------
    Collection
        Page parts, ready to be mounted by ``build_nav``.
    """
    index = build_benchmark_index(category_views, all_tables)
    table = build_collection_table(index)
    # Scored fully weighted above, so its rows carry every benchmark's score;
    # the controls default to zero, as membership decides what counts.
    table.weights = dict.fromkeys(benchmark_columns(table), 0.0)

    register_benchmark_to_group_callback(
        {COLLECTION_GROUP: {name: entry["table"] for name, entry in index.items()}},
        {COLLECTION_GROUP: COLLECTION_GROUP},
        table_id_suffix=COLLECTION_TABLE_ID.removeprefix(COLLECTION_GROUP),
    )

    return Collection(
        index=index,
        table=table,
        weight_components=build_weight_components(
            header="Weights",
            table=table,
            include_download_controls=False,
            column_widths=table.column_widths,
            reset_id=WEIGHT_RESET_SINK_ID,
        ),
    )
