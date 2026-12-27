"""Build main Dash application."""

from __future__ import annotations

from importlib import import_module
import warnings

from dash import (
    ALL,
    MATCH,
    Dash,
    Input,
    Output,
    State,
    callback,
    ctx,
    no_update,
)
from dash.dash_table import DataTable
from dash.dcc import Interval, Link, Loading, Location, Store
from dash.exceptions import PreventUpdate
from dash.html import H1, H3, A, Br, Button, Details, Div, Img, Span, Summary
from yaml import safe_load

from ml_peg.app import APP_ROOT
from ml_peg.app.filters import (
    get_element_filter,
    get_model_filter,
    register_element_filter_callbacks,
)
from ml_peg.app.utils.bug_report import register_bug_report_callbacks
from ml_peg.app.utils.build_bibtex import build_bibtex_controls
from ml_peg.app.utils.build_collections import (
    COLLECTION_PATH,
    COLLECTION_TITLE,
    Collection,
    build_collection,
)
from ml_peg.app.utils.build_components import (
    build_benchmark_card,
    build_collapse_controls,
    build_download_controls,
    build_faqs,
    build_footer,
    build_loading_summary_table,
    build_page_loading_spinner,
    build_speed_panel,
    build_summary_table,
    build_weight_components,
    table_wrapper_style,
)
from ml_peg.app.utils.build_test_suites import (
    build_test_suite_page_layout,
    build_test_suite_summary_tables,
    build_test_suite_views,
)
from ml_peg.app.utils.global_weights import build_global_weights
from ml_peg.app.utils.model_order import (
    build_model_order_controls,
    register_model_order_callbacks,
)
from ml_peg.app.utils.onboarding import (
    build_onboarding_modal,
    register_onboarding_callbacks,
)
from ml_peg.app.utils.reference_weights import build_reference_selector
from ml_peg.app.utils.register_callbacks import (
    register_benchmark_to_group_callback,
    register_filter_loading_callback,
    register_filter_tables_callback,
)
from ml_peg.app.utils.search import (
    build_search_box,
    build_search_entries,
    metric_metadata,
    register_search_callbacks,
)
from ml_peg.app.utils.settings import register_settings_callbacks
from ml_peg.app.utils.shell import STARTUP_MASK_POLL_MS, register_shell_callbacks
from ml_peg.app.utils.storage import (
    build_header_controls,
    register_storage_callbacks,
)
from ml_peg.app.utils.utils import (
    DEFAULT_COLORMAP,
    HIDE_COLUMN_WIDTH,
    default_weight_store_data,
    get_mlip_column_width,
    get_test_suite_config,
    test_suite_sort_key,
)
from ml_peg.app.utils.weight_presets import (
    build_weight_preset_selector,
    register_weight_preset_callbacks,
)
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names
from ml_peg.utils.bibtex import BibTeXExport, collect_bibtex, combine_bibtex

# Get all models
MODELS = get_model_names(current_models)


def _nav_link_style(is_active: bool) -> dict[str, str]:
    """
    Return sidebar link style.

    Parameters
    ----------
    is_active
        Whether the link is active.

    Returns
    -------
    dict[str, str]
        Style dictionary for the link.
    """
    # Airbnb-style pill: the active item is a fully-rounded soft-blue pill;
    # inactive items are transparent and round on hover (see theme.css
    # .mlpeg-nav-link:hover). No left rule — the pill carries the state.
    return {
        "display": "block",
        "padding": "9px 14px",
        "marginBottom": "2px",
        "borderRadius": "999px",
        "fontSize": "13.5px",
        "textDecoration": "none",
        "color": "var(--mlpeg-nav-active-fg)" if is_active else "var(--mlpeg-nav-fg)",
        "fontWeight": "600" if is_active else "500",
        "backgroundColor": "var(--mlpeg-nav-active-bg)" if is_active else "transparent",
    }


def _category_to_path(category_name: str) -> str:
    """
    Convert a category name to a stable URL path.

    Parameters
    ----------
    category_name
        Name of category to convert.

    Returns
    -------
    str
        URL path corresponding to category.
    """
    slug = "".join(
        character.lower() if character.isalnum() else "-" for character in category_name
    )
    slug = "-".join(part for part in slug.split("-") if part)
    if not slug:
        raise ValueError(f"Unable to construct path for {category_name}")
    return f"/category/{slug}"


def _test_suite_to_path(test_suite_id: str) -> str:
    """
    Convert a test suite identifier to a stable URL path.

    Parameters
    ----------
    test_suite_id
        Test suite identifier to convert.

    Returns
    -------
    str
        URL path corresponding to test suite.
    """
    slug = "".join(
        character.lower() if character.isalnum() else "-" for character in test_suite_id
    )
    slug = "-".join(part for part in slug.split("-") if part)
    if not slug:
        raise ValueError(f"Unable to construct path for test suite {test_suite_id}")
    return f"/test-suite/{slug}"


def _test_suite_sidebar_label(test_suite_id: str, label: str) -> Div:
    """
    Build a test suite sidebar label with an optional logo.

    Parameters
    ----------
    test_suite_id
        Test suite identifier used to look up logo metadata.
    label
        Visible test suite label shown in the sidebar.

    Returns
    -------
    Div
        Sidebar label content with optional logo and text.
    """
    config = get_test_suite_config(test_suite_id)
    logo = config.get("logo")
    icon = config.get("icon")
    children = []
    if logo:
        children.append(
            Img(
                src=logo,
                alt=f"{label} logo",
                style={
                    "width": "14px",
                    "height": "14px",
                    "borderRadius": "50%",
                    "objectFit": "cover",
                },
            )
        )
    if icon:
        children.append(Span(icon, **{"aria-hidden": "true"}))
    children.append(Span(label))
    return Div(
        children,
        style={"display": "flex", "alignItems": "center", "gap": "8px"},
    )


def build_sidebar(
    pathname: str | None,
    category_paths: dict[str, str],
    test_suite_paths: dict[str, str] | None = None,
    test_suite_labels: dict[str, str] | None = None,
) -> list[Details]:
    """
    Build sidebar navigation children with active-link highlighting.

    Parameters
    ----------
    pathname
        Current URL pathname.
    category_paths
        Mapping of category name to its URL path.
    test_suite_paths
        Optional mapping of test suite ID to its URL path.
    test_suite_labels
        Optional mapping of test suite ID to display label.

    Returns
    -------
    list[Details]
        Sidebar section elements.
    """
    current_path = pathname or "/"
    summary_active = current_path in ("", "/", "/summary")
    sidebar_sections = [
        Details(
            [
                Summary(
                    "Overview",
                    style={
                        "fontWeight": "600",
                        "fontSize": "11px",
                        "textTransform": "uppercase",
                        "letterSpacing": "0.07em",
                        "color": "var(--mlpeg-muted)",
                        "cursor": "pointer",
                    },
                ),
                Div(
                    [
                        Link(
                            "Summary",
                            href="/",
                            style=_nav_link_style(summary_active),
                            className="sidebar-link",
                        ),
                        Link(
                            COLLECTION_TITLE,
                            href=COLLECTION_PATH,
                            style=_nav_link_style(current_path == COLLECTION_PATH),
                            className="sidebar-link",
                        ),
                    ]
                ),
            ],
            open=True,
        ),
        Details(
            [
                Summary(
                    "Categories",
                    style={
                        "fontWeight": "600",
                        "fontSize": "11px",
                        "textTransform": "uppercase",
                        "letterSpacing": "0.07em",
                        "color": "var(--mlpeg-muted)",
                        "cursor": "pointer",
                    },
                ),
                Div(
                    [
                        Link(
                            category_name,
                            href=category_path,
                            style=_nav_link_style(current_path == category_path),
                            className="sidebar-link",
                        )
                        for category_name, category_path in category_paths.items()
                    ]
                ),
            ],
            open=True,
        ),
    ]

    if test_suite_paths and test_suite_labels:
        sidebar_sections.append(
            Details(
                [
                    Summary(
                        "Test Suites",
                        style={
                            "fontWeight": "600",
                            "fontSize": "11px",
                            "textTransform": "uppercase",
                            "letterSpacing": "0.07em",
                            "color": "var(--mlpeg-muted)",
                            "cursor": "pointer",
                        },
                    ),
                    Div(
                        [
                            Link(
                                _test_suite_sidebar_label(
                                    test_suite_id, test_suite_labels[test_suite_id]
                                ),
                                href=test_suite_path,
                                style=_nav_link_style(current_path == test_suite_path),
                                className="sidebar-link",
                            )
                            for test_suite_id, test_suite_path in (
                                test_suite_paths.items()
                            )
                        ]
                    ),
                ],
                open=True,
            )
        )

    return sidebar_sections


def get_all_tests(
    category: str = "*",
    test: str = "*",
) -> tuple[
    dict[str, dict[str, Dash]],
    dict[str, dict[str, list[Div]]],
    dict[str, dict[str, DataTable]],
    dict[str, dict[str, str]],
    dict[str, dict[str, str]],
]:
    """
    Get layout and register callbacks for all categories.

    Parameters
    ----------
    category
        Name of category directory to search for tests. Default is '*'.
    test
        Name of test directory to search for. Default is '*'.

    Returns
    -------
    tuple
        Apps by test name, and layouts, tables, test suite IDs, and display names
        for all categories.
    """
    # Find Python files e.g. app_OC157.py in mlip_tesing.app module.
    # We will get the category from the parent's parent directory
    # E.g. ml_peg/app/surfaces/OC157/app_OC157.py -> surfaces
    tests = APP_ROOT.glob(f"{category}/{test}/app*.py")
    apps = {}
    layouts = {}
    tables = {}
    test_suites = {}
    # Benchmark directory name -> app display name, which keys the summary columns
    names: dict[str, dict[str, str]] = {}

    # Build all layouts, and register all callbacks to main app.
    for test in tests:
        try:
            # Import test layout/callbacks
            test_name = test.parent.name
            category_name = test.parent.parent.name
            test_module = import_module(
                f"ml_peg.app.{category_name}.{test_name}.app_{test_name}"
            )
            test_app = test_module.get_app()
            apps[test_name] = test_app

            # Get layouts and tables for each category/test
            if category_name not in layouts:
                layouts[category_name] = {}
                tables[category_name] = {}
                test_suites[category_name] = {}
                names[category_name] = {}

            layouts[category_name][test_app.name] = test_app.layout
            tables[category_name][test_app.name] = test_app.table
            test_suites[category_name][test_app.name] = test_app.test_suite_ids
            names[category_name][test_name] = test_app.name

        except FileNotFoundError as err:
            warnings.warn(
                f"Unable to load layout for {test_name} in {category_name} category. "
                f"Full error:\n{err}",
                stacklevel=2,
            )
            continue

        # Register test callbacks
        try:
            test_app.register_callbacks()
        except FileNotFoundError as err:
            warnings.warn(
                f"Unable to register callbacks for {test_name} in {category_name} "
                f"category. Full error:\n{err}",
                stacklevel=2,
            )
            continue

    return apps, layouts, tables, test_suites, names


def _collect_benchmark_speeds(
    all_tables: dict[str, dict[str, DataTable]],
) -> dict[str, str | None]:
    """
    Collect speeds by unique benchmark name.

    Parameters
    ----------
    all_tables
        Tables grouped by category and benchmark.

    Returns
    -------
    dict[str, str | None]
        Speed level for each benchmark name.
    """
    return {
        test_name: getattr(table, "speed", None)
        for tests in all_tables.values()
        for test_name, table in tests.items()
    }


def build_category(
    all_layouts: dict[str, dict[str, list[Div]]],
    all_tables: dict[str, dict[str, DataTable]],
    all_test_suites: dict[str, dict[str, str]],
    all_names: dict[str, dict[str, str]],
) -> tuple[
    dict[str, dict[str, object]],
    dict[str, DataTable],
    dict[str, float],
    set[str],
]:
    """
    Build category layouts and summary tables.

    Parameters
    ----------
    all_layouts
        Layouts of all tests, grouped by category.
    all_tables
        Tables for all tests, grouped by category.
    all_test_suites
        Test suite IDs for all tests, grouped by category.
    all_names
        Display name of each benchmark directory, grouped by category.

    Returns
    -------
    tuple
        Category view metadata, category summary tables, category weights, and all
        discovered test suite IDs.
    """
    category_views = {}
    category_tables = {}
    category_weights = {}
    category_to_title = {}
    test_suite_ids: set[str] = set()

    # `category` corresponds to the category's directory name
    # We will use the loaded `category_title` for IDs/dictionary keys returned
    for category in all_layouts:
        # Get category name and description
        try:
            with open(APP_ROOT / category / f"{category}.yml") as file:
                category_info = safe_load(file)
                category_title = category_info.get("title", category)
                category_descrip = category_info.get("description", "")
                category_weight = category_info.get("weight", 1)
                benchmark_weights = category_info.get("benchmark_weights", {})
        except FileNotFoundError:
            category_title = category
            category_descrip = ""
            category_weight = 1
            benchmark_weights = {}

        category_to_title[category] = category_title

        # Summary columns are keyed by display name, `benchmark_weights` by directory
        display_names = all_names.get(category, {})
        summary_weights = {
            f"{display_names[key]} Score": value
            for key, value in benchmark_weights.items()
            if key in display_names
        }

        # Build category summary table
        summary_table = build_summary_table(
            dict(sorted(all_tables[category].items())),
            table_id=f"{category_title}-summary-table",
            description=category_descrip,
            weights=summary_weights,
        )

        # A category whose benchmarks are all zero-weighted has no score of its own,
        # so it must not block the total score either.
        benchmark_columns = {f"{name} Score" for name in all_tables[category]}
        if benchmark_columns and all(
            summary_weights.get(column, 1.0) == 0 for column in benchmark_columns
        ):
            category_weight = 0

        # Store category weight for overall summary
        category_weights[f"{category_title} Score"] = category_weight

        category_tables[category_title] = summary_table

        # Build weight components for category summary table
        weight_components = build_weight_components(
            header="Weights",
            table=summary_table,
            include_download_controls=False,
            column_widths=getattr(summary_table, "column_widths", None),
        )

        test_entries = []
        for test_name in sorted(all_layouts[category]):
            benchmark_test_suite_ids = all_test_suites[category][test_name]
            test_suite_ids.update(benchmark_test_suite_ids)
            table = all_tables[category][test_name]
            test_entries.append(
                {
                    "name": test_name,
                    "description": getattr(table, "description", "") or "",
                    "test_suite_ids": benchmark_test_suite_ids,
                    "layout": all_layouts[category][test_name],
                    "key": test_name,
                    "speed": getattr(table, "speed", None),
                    "metric_metadata": metric_metadata(table),
                    "bibtex": collect_bibtex(
                        getattr(table, "citation_credits", None),
                        benchmark_test_suite_ids,
                        label=test_name,
                    ),
                }
            )

        category_views[category_title] = {
            "title": category_title,
            "description": category_descrip,
            "summary_table": summary_table,
            "weight_components": weight_components,
            "tests": test_entries,
        }

    # Register callback for all benchmark tables -> category table
    # Category summary table columns add "Score" to name for clarity
    register_benchmark_to_group_callback(
        all_tables, category_to_title, table_id_suffix="-summary-table"
    )

    return category_views, category_tables, category_weights, test_suite_ids


def build_category_page_layout(
    category_view: dict[str, object],
    expand_pref: str | None = None,
) -> Div:
    """
    Build a category page layout.

    Parameters
    ----------
    category_view
        Category metadata including summary table, controls, and benchmark layouts.
    expand_pref
        Persisted preference: ``"expanded"`` opens every card, ``"collapsed"``
        closes every card, and ``None`` opens only the first card.

    Returns
    -------
    Div
        Category page layout.
    """
    category_title = category_view["title"]
    category_description = category_view["description"]
    summary_table = category_view["summary_table"]
    weight_components = category_view["weight_components"]
    tests = category_view["tests"]
    benchmark_section = Div(
        [
            build_benchmark_card(
                test["name"],
                test["layout"],
                open_default=expand_pref == "expanded"
                or (expand_pref is None and index == 0),
            )
            for index, test in enumerate(tests)
        ],
        className="mlpeg-benchmark-grid",
    )

    return Div(
        [
            H1(category_title),
            H3(category_description),
            Div(
                build_bibtex_controls(
                    combine_bibtex(
                        test.get("bibtex", BibTeXExport()) for test in tests
                    ),
                    category_title,
                    preview=True,
                    heading=f"{category_title} bibliography",
                    scope=f"Papers cited across all benchmarks in {category_title}.",
                ),
                className="mlpeg-category-bibliography",
            ),
            Div(
                Div(
                    Div(
                        [
                            build_download_controls(summary_table.id, row=True),
                            build_loading_summary_table(summary_table),
                            Br(),
                            Div(weight_components, className="mlpeg-controls-panel"),
                        ],
                        style=table_wrapper_style(summary_table),
                    ),
                    className="mlpeg-table-scroll",
                ),
                className="mlpeg-summary-card",
            ),
            Div(
                [
                    Div(
                        style={
                            "width": "100%",
                            "height": "1px",
                            "backgroundColor": "var(--mlpeg-divider)",
                        }
                    ),
                ],
                style={"margin": "32px 0 24px"},
            ),
            build_collapse_controls(),
            benchmark_section,
        ]
    )


def build_nav(
    full_app: Dash,
    category_views: dict[str, dict[str, object]],
    test_suite_views: dict[str, dict[str, object]],
    summary_table: DataTable,
    weight_components: Div,
    all_apps: dict[str, Dash],
    benchmark_speeds: dict[str, str | None],
    collection: Collection | None = None,
    combined_test_suite_table: DataTable | None = None,
    test_suite_weight_components: Div | None = None,
) -> None:
    """
    Build page layouts and sidebar navigation.

    Parameters
    ----------
    full_app
        Full application with all sub-apps.
    category_views
        Category metadata required to render page content.
    test_suite_views
        Test suite page metadata for extra grouped benchmark pages.
    summary_table
        Summary table with score from each category.
    weight_components
        Weight sliders, text boxes and reset button.
    all_apps
        Dictionary of all test apps.
    benchmark_speeds
        Speed level of each benchmark, used for the summary cost panel.
    collection
        Parts of the collection page. Default is None, which leaves the
        collection page out of the app.
    combined_test_suite_table
        Test suites summary table shown on the home page, or None when there are
        no external test suites.
    test_suite_weight_components
        Weight controls for the combined test suite summary table, or None.
    """
    category_paths = {
        category_name: _category_to_path(category_name)
        for category_name in sorted(category_views)
    }
    # Test suites first, then papers, alphabetical by label within each
    test_suite_order = sorted(test_suite_views, key=test_suite_sort_key)
    test_suite_paths = {
        test_suite_id: _test_suite_to_path(test_suite_id)
        for test_suite_id in test_suite_order
    }
    test_suite_labels = {
        test_suite_id: test_suite_views[test_suite_id]["label"]
        for test_suite_id in test_suite_order
    }

    _summary_label_style = {
        "cursor": "pointer",
        "fontWeight": "600",
        "fontSize": "11px",
        "textTransform": "uppercase",
        "letterSpacing": "0.07em",
        "color": "var(--mlpeg-muted)",
        "padding": "5px",
    }
    # The colour-scheme dropdown lives in the header settings panel now (see
    # ml_peg.app.utils.settings); its sync callback below is unchanged.
    weight_preset_selector = build_weight_preset_selector(_summary_label_style)

    sidebar = Div(
        [
            build_search_box(),
            Div(
                id="sidebar-nav",
                children=build_sidebar(
                    "/", category_paths, test_suite_paths, test_suite_labels
                ),
                **{"role": "navigation", "aria-label": "Benchmark navigation"},
            ),
        ],
        className="mlpeg-sidebar",
    )

    path_to_category = {path: category for category, path in category_paths.items()}
    path_to_test_suite = {
        path: test_suite_id for test_suite_id, path in test_suite_paths.items()
    }
    category_state_stores = []
    for category_view in category_views.values():
        summary_table_component = category_view["summary_table"]
        category_state_stores.extend(
            [
                Store(
                    id=f"{summary_table_component.id}-computed-store",
                    storage_type="session",
                    data=summary_table_component.data,
                ),
                Store(
                    id=f"{summary_table_component.id}-weight-store",
                    storage_type="session",
                    data=default_weight_store_data(summary_table_component),
                ),
            ]
        )

    # Computed + weight stores for each per-test-suite summary table
    test_suite_state_stores = []
    for test_suite_view in test_suite_views.values():
        fw_table = test_suite_view.get("summary_table")
        if fw_table is None:
            continue
        test_suite_state_stores.extend(
            [
                Store(
                    id=f"{fw_table.id}-computed-store",
                    storage_type="session",
                    data=fw_table.data,
                ),
                Store(
                    id=f"{fw_table.id}-weight-store",
                    storage_type="session",
                    data=default_weight_store_data(fw_table),
                ),
            ]
        )

    collection_state_stores = collection.stores if collection is not None else []

    test_state_stores = []
    for app in all_apps.values():
        test_state_stores.extend(app.stores)

    global_state_stores = [
        Store(
            id="summary-table-weight-store",
            storage_type="session",
            data=default_weight_store_data(summary_table),
        ),
        Store(id="reference-filter", storage_type="session", data=[]),
        Store(id="cmap-store", storage_type="local", data=DEFAULT_COLORMAP),
        # NOTE: the no-flash script in run_app.py reads this store's value
        # straight from localStorage under the key "theme-store" (dcc.Store
        # persists local stores under their component id).
        Store(id="theme-store", storage_type="local"),
        # Zoom level as a percent (100 = default); like theme-store the no-flash
        # script in run_app.py reads it from localStorage before first paint.
        Store(id="zoom-store", storage_type="local"),
        # Font choice (Inter/System); the no-flash script reads it before paint.
        Store(id="font-store", storage_type="local"),
        Store(id="bench-expand-store", storage_type="local"),
        *category_state_stores,
        *test_suite_state_stores,
        *collection_state_stores,
        *test_state_stores,
    ]
    if combined_test_suite_table is not None:
        global_state_stores.append(
            Store(
                id="test-suite-summary-table-weight-store",
                storage_type="session",
                data=default_weight_store_data(combined_test_suite_table),
            )
        )

    full_layout = [
        # Start-up mask: covers the page and tutorial with a spinner until the
        # page is interactive, so the tutorial isn't shown on a still-rendering
        # page where it feels frozen. Hidden by the callback below.
        Div(
            [
                Div(
                    [
                        Div(className="mlpeg-progress-arc"),
                        Span(className="mlpeg-progress-num"),
                    ],
                    className="mlpeg-progress-ring",
                ),
                Span("ML-PEG", className="mlpeg-loader-word"),
                Div("Loading benchmarks…", className="mlpeg-loader-text"),
            ],
            id="startup-mask",
            className="mlpeg-loader",
        ),
        Interval(id="startup-mask-poll", interval=STARTUP_MASK_POLL_MS, n_intervals=0),
        build_onboarding_modal(),
        # Mobile navigation: a fixed hamburger toggles the off-canvas sidebar
        # (styling + breakpoints in theme.css; toggle is the clientside callback
        # below). Hidden on desktop via CSS.
        Button(
            "☰",
            id="mobile-nav-toggle",
            className="mlpeg-hamburger",
            n_clicks=0,
            **{"aria-label": "Toggle navigation menu"},
        ),
        Div(id="sidebar-scrim", n_clicks=0),
        Store(id="mobile-nav-state", storage_type="memory"),
        Location(id="app-location", refresh=False),
        Store(
            id="summary-table-scores-store",
            storage_type="session",
        ),
        *(
            [Store(id="test-suite-summary-table-scores-store", storage_type="session")]
            if combined_test_suite_table is not None
            else []
        ),
        Div(global_state_stores, style={"display": "none"}),
        Div(
            [
                Div(
                    [
                        H1(
                            [
                                Span(
                                    "ML-PEG",
                                    style={
                                        "display": "block",
                                        "fontSize": "1.0em",
                                        "fontWeight": "700",
                                        "letterSpacing": "-0.03em",
                                    },
                                ),
                                Span(
                                    "Machine Learning Performance and "
                                    "Extrapolation Guide",
                                    className="mlpeg-subtitle",
                                    style={
                                        "display": "block",
                                        "marginTop": "6px",
                                        "fontSize": "0.54em",
                                        "fontWeight": "500",
                                        "letterSpacing": "0.01em",
                                        "color": "var(--mlpeg-muted)",
                                    },
                                ),
                                A(
                                    "Read the documentation →",
                                    href="https://ddmms.github.io/ml-peg/",
                                    target="_blank",
                                    rel="noopener noreferrer",
                                    className="mlpeg-doclink",
                                    style={
                                        "display": "block",
                                        "marginTop": "10px",
                                        "fontSize": "0.5em",
                                        "fontWeight": "600",
                                        "color": "var(--mlpeg-accent)",
                                        "textDecoration": "none",
                                    },
                                ),
                            ],
                            className="mlpeg-header",
                        ),
                        build_header_controls(global_state_stores),
                    ],
                    className="mlpeg-topbar",
                ),
                Div(
                    [
                        sidebar,
                        Div(
                            [
                                Div(
                                    [
                                        get_model_filter(MODELS),
                                        weight_preset_selector,
                                        build_reference_selector(
                                            all_apps, _summary_label_style
                                        ),
                                        build_global_weights(
                                            summary_table, category_views
                                        ),
                                        get_element_filter(),
                                        build_model_order_controls(),
                                    ],
                                    className="mlpeg-controls-toolbar",
                                ),
                                Store(
                                    id="selected-models-store",
                                    storage_type="session",
                                    data=MODELS,
                                ),
                                Store(
                                    id="summary-table-computed-store",
                                    storage_type="session",
                                    data=summary_table.data,
                                ),
                                *(
                                    [
                                        Store(
                                            id="test-suite-summary-table-computed-store",
                                            storage_type="session",
                                            data=combined_test_suite_table.data,
                                        )
                                    ]
                                    if combined_test_suite_table is not None
                                    else []
                                ),
                                Store(
                                    id="filter-recompute-done",
                                    storage_type="memory",
                                ),
                                Loading(
                                    Div(id="page-content"),
                                    fullscreen=False,
                                    custom_spinner=build_page_loading_spinner(),
                                    target_components={"page-content": "children"},
                                    show_initially=False,
                                    delay_show=150,
                                    delay_hide=300,
                                    overlay_style={
                                        "visibility": "visible",
                                        "opacity": 1,
                                    },
                                    parent_style={
                                        "position": "relative",
                                        "minHeight": "60vh",
                                    },
                                ),
                            ],
                            className="mlpeg-content",
                            **{"role": "main"},
                        ),
                    ],
                    className="mlpeg-body",
                ),
            ],
            style={
                "flex": "1",
                "marginBottom": "40px",
                "display": "flex",
                "flexDirection": "column",
            },
        ),
        build_footer(),
    ]

    full_app.layout = Div(
        full_layout,
        className="mlpeg-shell",
        # Widths of the pinned columns, which offset each other's sticky
        # left in theme.css. Set here so CSS inherits them.
        style={
            "--hide-col-w": f"{HIDE_COLUMN_WIDTH}px",
            "--mlip-col-w": f"{get_mlip_column_width()}px",
        },
    )

    # Shell clientside callbacks (start-up mask + mobile nav) live in shell.py to
    # keep this module short; see register_shell_callbacks for details.
    register_shell_callbacks()
    register_storage_callbacks()
    register_settings_callbacks()
    register_model_order_callbacks()
    register_bug_report_callbacks(global_state_stores)
    search_entries = build_search_entries(
        category_paths, test_suite_paths, test_suite_labels, category_views
    )
    register_search_callbacks(search_entries)

    collection_page = (
        collection.build_page(search_entries) if collection is not None else None
    )

    @callback(
        Output("model-filter-checklist", "value"),
        Output("selected-models-store", "data"),
        Input("model-filter-checklist", "value"),
        Input("selected-models-store", "data"),
        prevent_initial_call=False,
    )
    def sync_model_filter(
        checklist_value: list[str] | None,
        stored_selection: list[str] | None,
    ) -> tuple[list[str], list[str] | object]:
        """
        Keep the model selector checklist and backing store synchronised.

        Parameters
        ----------
        checklist_value
            Current selection from the model filter control.
        stored_selection
            Previously persisted selection from ``selected-models-store``.

        Returns
        -------
        tuple[list[str], list[str] | object]
            Updated checklist value and store payload. The second element may be
            ``dash.no_update`` when only syncing from store to UI.
        """
        trigger_id = ctx.triggered_id

        if trigger_id in (None, "selected-models-store"):
            stored = stored_selection if stored_selection is not None else MODELS
            return stored, no_update
        if trigger_id == "model-filter-checklist":
            selected = checklist_value or []
            return selected, selected
        raise PreventUpdate

    @callback(
        Output("selected-models-store", "data", allow_duplicate=True),
        Input("show-all-models-button", "n_clicks"),
        State("selected-models-store", "data"),
        prevent_initial_call=True,
    )
    def show_all_models(_n_clicks: int, selected: list[str] | None) -> list[str]:
        """
        Restore every model to the global selection.

        Parameters
        ----------
        _n_clicks
            Click count, unused beyond triggering the callback.
        selected
            Models currently selected in the global model filter.

        Returns
        -------
        list[str]
            The full model list.
        """
        if selected is not None and list(selected) == MODELS:
            raise PreventUpdate
        return MODELS

    @callback(
        Output("cmap-dropdown", "value"),
        Output("cmap-store", "data"),
        Input("cmap-dropdown", "value"),
        Input("cmap-store", "data"),
        prevent_initial_call=False,
    )
    def sync_cmap(
        cmap_name: str | None, stored_cmap: str | None
    ) -> tuple[str, str | object]:
        """
        Keep the colour scheme dropdown and backing store synchronised.

        Parameters
        ----------
        cmap_name
            Matplotlib colormap name selected from the dropdown control.
        stored_cmap
            Previously persisted colormap name from ``cmap-store``.

        Returns
        -------
        tuple[str, str | object]
            Dropdown value and store payload, or ``dash.no_update`` when only
            the dropdown needs syncing from the stored value.
        """
        trigger_id = ctx.triggered_id

        if trigger_id in (None, "cmap-store"):
            selected = stored_cmap or DEFAULT_COLORMAP
            return selected, no_update
        if trigger_id == "cmap-dropdown":
            selected = cmap_name or DEFAULT_COLORMAP
            return selected, selected
        raise PreventUpdate

    register_weight_preset_callbacks(
        summary_table, default_weight_store_data(summary_table)
    )

    @callback(
        Output("model-filter-details", "open"),
        Input("app-location", "pathname"),
        prevent_initial_call=False,
    )
    def toggle_filter_panel(pathname: str | None) -> bool:
        """
        Expand the visible-models panel on the summary page only.

        Parameters
        ----------
        pathname
            Current URL pathname.

        Returns
        -------
        bool
            ``True`` when the summary page is active, otherwise ``False``.
        """
        return pathname in (None, "", "/", "/summary")

    # Global lookup of every benchmark's precomputed layout, keyed by display
    # name, so the lazy-mount callback can inject a card's body on demand.
    benchmark_layouts: dict[str, object] = {}
    for category_view in category_views.values():
        for test in category_view["tests"]:
            benchmark_layouts[test["name"]] = test["layout"]

    @callback(
        Output({"type": "bench-body", "index": MATCH}, "children"),
        Output({"type": "bench-toggle", "index": MATCH}, "className"),
        Output({"type": "bench-toggle", "index": MATCH}, "aria-expanded"),
        Input({"type": "bench-toggle", "index": MATCH}, "n_clicks"),
        State({"type": "bench-toggle", "index": MATCH}, "aria-expanded"),
        prevent_initial_call=True,
    )
    def toggle_benchmark(n_clicks: int, expanded: str) -> tuple[object, str, str]:
        """
        Mount a benchmark card's body on expand and unmount it on collapse.

        Parameters
        ----------
        n_clicks
            Click count on the card header (unused; presence triggers the toggle).
        expanded
            The header's current ``aria-expanded`` value.

        Returns
        -------
        tuple[object, str, str]
            New body children, the header className reflecting the state, and the
            matching ``aria-expanded`` value.
        """
        key = ctx.triggered_id["index"]
        if expanded == "true":
            return None, "mlpeg-bench-header", "false"
        return (
            benchmark_layouts.get(key),
            "mlpeg-bench-header mlpeg-bench-header--open",
            "true",
        )

    @callback(
        Output({"type": "bench-body", "index": ALL}, "children", allow_duplicate=True),
        Output(
            {"type": "bench-toggle", "index": ALL}, "className", allow_duplicate=True
        ),
        Output(
            {"type": "bench-toggle", "index": ALL},
            "aria-expanded",
            allow_duplicate=True,
        ),
        Input("bench-open-request", "data"),
        State({"type": "bench-toggle", "index": ALL}, "id"),
        State({"type": "bench-toggle", "index": ALL}, "aria-expanded"),
        prevent_initial_call=True,
    )
    def open_benchmark_from_search(
        request: dict[str, object] | None,
        toggle_ids: list[dict[str, str]],
        expanded: list[str],
    ) -> tuple[list[object], list[str], list[str]]:
        """
        Expand the benchmark card named by a search-result jump.

        Unlike the per-card toggle this states a desired outcome rather than
        flipping the current one, so repeated requests for the same card are
        harmless: a single selection can trigger the jump more than once.

        Parameters
        ----------
        request
            Jump request holding the target card's display ``name``.
        toggle_ids
            Pattern-matching ids of every card header on the page.
        expanded
            Each header's current ``aria-expanded`` value.

        Returns
        -------
        tuple[list[object], list[str], list[str]]
            Body children, header classNames and ``aria-expanded`` values, left
            unchanged for every card except the requested one.

        Raises
        ------
        PreventUpdate
            If no card matches, or the requested card is already open.
        """
        name = (request or {}).get("name")
        bodies: list[object] = [no_update] * len(toggle_ids)
        classes: list[str] = [no_update] * len(toggle_ids)
        aria: list[str] = [no_update] * len(toggle_ids)

        for index, toggle_id in enumerate(toggle_ids):
            if toggle_id["index"] != name or expanded[index] == "true":
                continue
            bodies[index] = benchmark_layouts.get(toggle_id["index"])
            classes[index] = "mlpeg-bench-header mlpeg-bench-header--open"
            aria[index] = "true"
            return bodies, classes, aria

        raise PreventUpdate

    @callback(
        Output({"type": "bench-body", "index": ALL}, "children", allow_duplicate=True),
        Output(
            {"type": "bench-toggle", "index": ALL}, "className", allow_duplicate=True
        ),
        Output(
            {"type": "bench-toggle", "index": ALL},
            "aria-expanded",
            allow_duplicate=True,
        ),
        Output("bench-expand-store", "data"),
        Input("collapse-all-benchmarks", "n_clicks"),
        State({"type": "bench-body", "index": ALL}, "id"),
        prevent_initial_call=True,
    )
    def collapse_all_benchmarks(
        collapse_clicks: int,
        body_ids: list[dict[str, str]],
    ) -> tuple[list[object], list[str], list[str], str]:
        """
        Collapse every benchmark card on the current page.

        Also records the choice in ``bench-expand-store`` so it applies as the
        on-load preference for other pages. Per-card toggles deliberately do
        not write the store — it is a preference, not a mirror of every card.

        Parameters
        ----------
        collapse_clicks
            Click count on the "Collapse all" button.
        body_ids
            Pattern-matching ids of every card body on the page.

        Returns
        -------
        tuple[list[object], list[str], list[str], str]
            New body children, header classNames, the matching ``aria-expanded``
            values, and the persisted preference.
        """
        if collapse_clicks:
            return (
                [None] * len(body_ids),
                ["mlpeg-bench-header"] * len(body_ids),
                ["false"] * len(body_ids),
                "collapsed",
            )
        raise PreventUpdate

    # Cache built category/test-suite page layouts. The router previously rebuilt
    # the whole page (summary table + every benchmark card) on every navigation;
    # the views are fixed after build, so a layout only depends on (kind, name,
    # expansion preference) — at most three entries per page. Makes repeat
    # navigation instant without merging the default and collapsed states.
    page_layout_cache: dict[tuple[str, str, str | None], Div] = {}

    @callback(
        Output("page-content", "children"),
        Output("sidebar-nav", "children"),
        Input("app-location", "pathname"),
        State("bench-expand-store", "data"),
    )
    def select_page(
        pathname: str | None,
        expand_pref: str | None,
    ) -> tuple[Div, list[Details]]:
        """
        Select page contents to be displayed.

        Parameters
        ----------
        pathname
            Current URL pathname.
        expand_pref
            Persisted benchmark expansion preference ("expanded", "collapsed"
            or ``None``).

        Returns
        -------
        Div
            Summary or category contents to be displayed.
        """
        if expand_pref not in ("expanded", "collapsed"):
            expand_pref = None
        sidebar_children = build_sidebar(
            pathname, category_paths, test_suite_paths, test_suite_labels
        )

        if pathname in (None, "", "/", "/summary"):
            summary_counts = (
                f"{len(category_views)} categories · {len(all_apps)} benchmarks"
                f" · {len(test_suite_views)} test suites"
            )
            return Div(
                [
                    H1("Categories Summary"),
                    build_bibtex_controls(
                        combine_bibtex(
                            test.get("bibtex", BibTeXExport())
                            for view in category_views.values()
                            for test in view["tests"]
                        ),
                        "all-benchmarks",
                        scope="References for all benchmarks, regardless of filters.",
                    ),
                    Div(
                        summary_counts,
                        className="mlpeg-chip",
                    ),
                    Div(
                        "Scores range from 0 (worst) to 1 (best).",
                        className="mlpeg-chip",
                    ),
                    Div(
                        Div(
                            Div(
                                [
                                    build_download_controls(summary_table.id, row=True),
                                    build_loading_summary_table(summary_table),
                                    Br(),
                                    Div(
                                        weight_components,
                                        className="mlpeg-controls-panel",
                                    ),
                                ],
                                style=table_wrapper_style(summary_table),
                            ),
                            className="mlpeg-table-scroll",
                        ),
                        className="mlpeg-summary-card",
                    ),
                    *(
                        [
                            H1(
                                "Test Suites Summary",
                                style={"marginTop": "32px"},
                            ),
                            Div(
                                Div(
                                    Div(
                                        [
                                            build_download_controls(
                                                combined_test_suite_table.id, row=True
                                            ),
                                            build_loading_summary_table(
                                                combined_test_suite_table
                                            ),
                                            Br(),
                                            Div(
                                                test_suite_weight_components,
                                                className="mlpeg-controls-panel",
                                            ),
                                        ],
                                        style=table_wrapper_style(
                                            combined_test_suite_table
                                        ),
                                    ),
                                    className="mlpeg-table-scroll",
                                ),
                                className="mlpeg-summary-card",
                            ),
                        ]
                        if combined_test_suite_table is not None
                        else []
                    ),
                    build_speed_panel(benchmark_speeds, title_font_size="32px"),
                    build_faqs(),
                ]
            ), sidebar_children

        if pathname == COLLECTION_PATH and collection_page is not None:
            return Div([collection_page]), sidebar_children

        selected_test_suite = path_to_test_suite.get(pathname)
        if selected_test_suite is not None:
            key = ("test_suite", selected_test_suite, expand_pref)
            if key not in page_layout_cache:
                page_layout_cache[key] = build_test_suite_page_layout(
                    test_suite_views[selected_test_suite], expand_pref
                )
            return Div([page_layout_cache[key]]), sidebar_children

        selected_category = path_to_category.get(pathname)
        if selected_category is None:
            return Div([H3("Page not found")]), sidebar_children
        key = ("category", selected_category, expand_pref)
        if key not in page_layout_cache:
            page_layout_cache[key] = build_category_page_layout(
                category_views[selected_category], expand_pref
            )
        return Div([page_layout_cache[key]]), sidebar_children


def build_full_app(full_app: Dash, category: str = "*", test: str = "*") -> None:
    """
    Build full app layout and register callbacks.

    Parameters
    ----------
    full_app
        Full application with all sub-apps.
    category
        Category to build app for. Default is `*`, corresponding to all categories.
    test
        Test to build app for. Default is `*`, corresponding to all tests.
    """
    # Get layouts and tables for each test, grouped by categories
    all_apps, all_layouts, all_tables, all_test_suites, all_names = get_all_tests(
        category=category, test=test
    )

    if not all_layouts:
        raise ValueError("No tests were built successfully")

    register_filter_tables_callback(all_apps)
    register_element_filter_callbacks()
    register_filter_loading_callback()

    # Combine tests into categories and create category summary
    cat_views, cat_tables, cat_weights, test_suite_ids = build_category(
        all_layouts, all_tables, all_test_suites, all_names
    )
    test_suite_views = build_test_suite_views(cat_views, test_suite_ids)
    # Build per-test-suite summary tables and the combined test suite summary
    test_suite_tables, test_suite_grouping = build_test_suite_summary_tables(
        all_tables, all_test_suites, test_suite_views
    )
    combined_test_suite_table = None
    test_suite_weight_components = None
    if test_suite_tables:
        combined_test_suite_table = build_summary_table(
            dict(
                sorted(
                    test_suite_tables.items(),
                    key=lambda item: test_suite_sort_key(item[0]),
                )
            ),
            table_id="test-suite-summary-table",
            header_labels={
                fid: str(test_suite_views[fid]["label"]) for fid in test_suite_tables
            },
        )
        test_suite_weight_components = build_weight_components(
            header="Weights",
            table=combined_test_suite_table,
            include_download_controls=False,
            column_widths=combined_test_suite_table.column_widths,
        )
        register_benchmark_to_group_callback(
            test_suite_grouping,
            {fid: fid for fid in test_suite_grouping},
            table_id_suffix="-test-suite-summary-table",
        )
    collection = build_collection(cat_views, all_tables)

    # Build overall summary table
    summary_table = build_summary_table(
        dict(sorted(cat_tables.items())), weights=cat_weights
    )
    weight_components = build_weight_components(
        header="Weights",
        table=summary_table,
        include_download_controls=False,
        column_widths=summary_table.column_widths,
    )
    # Build summary and category pages and navigation
    benchmark_speeds = _collect_benchmark_speeds(all_tables)

    build_nav(
        full_app,
        cat_views,
        test_suite_views,
        summary_table,
        weight_components,
        all_apps,
        benchmark_speeds,
        collection,
        combined_test_suite_table,
        test_suite_weight_components,
    )
    register_onboarding_callbacks()
