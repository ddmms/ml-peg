"""Test suite page and summary-table builders for the ML-PEG app."""

from __future__ import annotations

from typing import TypedDict

from dash.dash_table import DataTable
from dash.html import H1, H2, A, Br, Div, Img, Span

from ml_peg.app.utils.build_bibtex import build_bibtex_controls
from ml_peg.app.utils.build_components import (
    build_benchmark_card,
    build_collapse_controls,
    build_download_controls,
    build_loading_summary_table,
    build_speed_panel,
    build_summary_table,
    build_weight_components,
    table_wrapper_style,
)
from ml_peg.app.utils.icons import GITHUB_ICON
from ml_peg.app.utils.utils import get_test_suite_config
from ml_peg.utils.bibtex import BibTeXExport, combine_bibtex


class CategoryTest(TypedDict):
    """One benchmark's entry within a category view."""

    name: str
    test_suite_ids: list[str]
    layout: Div
    key: str
    speed: str | None
    bibtex: BibTeXExport


class CategoryView(TypedDict):
    """Data needed to build a single category page."""

    title: str
    description: str
    summary_table: DataTable
    weight_components: Div
    tests: list[CategoryTest]


class _TestSuiteViewRequired(TypedDict):
    """Keys always present in a test suite page view."""

    test_suite_id: str
    label: str
    speeds: dict[str, str | None]
    bibtex: BibTeXExport
    # Each benchmark is kept as a (name, layout) pair so the test suite page can
    # wrap it in a lazy-mounted collapsible card (see build_test_suite_page_layout).
    benchmarks_by_category: dict[str, list[tuple[str, Div]]]


class TestSuiteView(_TestSuiteViewRequired, total=False):
    """
    Data needed to build a single test suite page.

    Inherits the required keys and adds the summary table and weight controls,
    which are only set once the test_suite's summary table has been built.
    """

    summary_table: DataTable
    weight_components: Div


def build_test_suite_views(
    category_views: dict[str, CategoryView],
    test_suite_ids: set[str],
) -> dict[str, TestSuiteView]:
    """
    Build extra test-suite-focused page metadata for non-default test suites.

    Parameters
    ----------
    category_views
        Category metadata including benchmark layout components.
    test_suite_ids
        All test suite IDs discovered from benchmark apps.

    Returns
    -------
    dict[str, TestSuiteView]
        Mapping of test suite ID to grouped benchmark layouts by category.
    """
    test_suite_views: dict[str, TestSuiteView] = {}
    for test_suite_id in sorted(test_suite_ids):
        if test_suite_id == "ml_peg":
            continue

        benchmarks_by_category: dict[str, list[tuple[str, Div]]] = {}
        speeds: dict[str, str | None] = {}
        exports = []
        for category_name, category_view in category_views.items():
            matching = [
                test
                for test in category_view["tests"]
                if test_suite_id in test["test_suite_ids"]
            ]
            if matching:
                exports.extend(test.get("bibtex", BibTeXExport()) for test in matching)
                benchmarks_by_category[category_name] = [
                    (test["name"], test["layout"]) for test in matching
                ]
                speeds.update({test["key"]: test["speed"] for test in matching})

        if benchmarks_by_category:
            test_suite_views[test_suite_id] = {
                "test_suite_id": test_suite_id,
                "label": get_test_suite_config(test_suite_id)["label"],
                "benchmarks_by_category": benchmarks_by_category,
                "speeds": speeds,
                "bibtex": combine_bibtex(exports),
            }

    return test_suite_views


def build_test_suite_summary_tables(
    all_tables: dict[str, dict[str, DataTable]],
    all_test_suites: dict[str, dict[str, str]],
    test_suite_views: dict[str, TestSuiteView],
) -> tuple[dict[str, DataTable], dict[str, dict[str, DataTable]]]:
    """
    Build a per-test-suite summary table for each test suite page.

    Parameters
    ----------
    all_tables
        Benchmark tables grouped by category.
    all_test_suites
        Test suite ids for each benchmark, grouped by category.
    test_suite_views
        Test suite page metadata, keyed by the test suites to build tables for.
        ``ml_peg`` and empty test suites are already excluded.

    Returns
    -------
    tuple[dict[str, DataTable], dict[str, dict[str, DataTable]]]
        Per-test-suite summary tables keyed by test suite id, and the
        {test_suite_id: {benchmark_name: benchmark_table}} grouping.
    """
    test_suite_tables: dict[str, DataTable] = {}
    test_suite_grouping: dict[str, dict[str, DataTable]] = {}

    for test_suite_id in test_suite_views:
        # Gather benchmark tables tagged with this test suite (deterministic order)
        benchmarks: dict[str, DataTable] = {}
        for category in sorted(all_tables):
            for test_name in sorted(all_tables[category]):
                if test_suite_id in all_test_suites[category][test_name]:
                    benchmarks[test_name] = all_tables[category][test_name]
        if not benchmarks:
            continue

        summary_table = build_summary_table(
            benchmarks,
            table_id=f"{test_suite_id}-test-suite-summary-table",
            description=str(test_suite_views[test_suite_id]["label"]),
        )
        weight_components = build_weight_components(
            header="Weights",
            table=summary_table,
            include_download_controls=False,
            column_widths=getattr(summary_table, "column_widths", None),
        )
        test_suite_views[test_suite_id]["summary_table"] = summary_table
        test_suite_views[test_suite_id]["weight_components"] = weight_components
        test_suite_tables[test_suite_id] = summary_table
        test_suite_grouping[test_suite_id] = benchmarks

    return test_suite_tables, test_suite_grouping


def build_test_suite_page_layout(
    test_suite_view: TestSuiteView,
    expand_pref: str | None = None,
) -> Div:
    """
    Build a test-suite-focused page with its summary table and benchmark sections.

    Parameters
    ----------
    test_suite_view
        Test suite page metadata with grouped benchmark layouts by category.
    expand_pref
        Persisted preference: ``"expanded"`` opens every card, ``"collapsed"``
        closes every card, and ``None`` opens only the first card on the page.

    Returns
    -------
    Div
        Test suite page layout.
    """
    test_suite_label = test_suite_view["label"]
    benchmarks_by_category = test_suite_view["benchmarks_by_category"]
    config = get_test_suite_config(test_suite_view["test_suite_id"])
    summary_table = test_suite_view.get("summary_table")
    weight_components = test_suite_view.get("weight_components")

    link_style = {
        "display": "inline-flex",
        "alignItems": "center",
        "gap": "6px",
        "padding": "6px 12px",
        "borderRadius": "8px",
        "backgroundColor": "var(--mlpeg-surface)",
        "border": "1px solid var(--mlpeg-border)",
        "color": "var(--mlpeg-ink-2)",
        "fontSize": "13px",
        "fontWeight": "500",
        "textDecoration": "none",
    }
    link_specs = []
    if config.get("paper_url"):
        link_specs.append((Span("📄"), "Paper", config["paper_url"]))
    if config.get("project_url"):
        link_specs.append((Span("🌐"), "Website", config["project_url"]))
    if config.get("github"):
        github_icon = Img(src=GITHUB_ICON, style={"height": "15px", "display": "block"})
        link_specs.append((github_icon, "GitHub", config["github"]))
    links = [
        A([icon, label], href=href, target="_blank", style=link_style)
        for icon, label, href in link_specs
    ]

    description_box_children = []
    if config.get("description"):
        description_box_children.append(
            Div(
                config["description"],
                style={
                    "fontSize": "15px",
                    "lineHeight": "1.6",
                    "color": "var(--mlpeg-ink-2)",
                    "maxWidth": "760px",
                },
            )
        )
    if links:
        description_box_children.append(
            Div(
                links,
                style={
                    "display": "flex",
                    "flexWrap": "wrap",
                    "gap": "10px",
                    "marginTop": "12px" if description_box_children else "0",
                },
            )
        )

    description_box_block = []
    if description_box_children:
        description_box_block.append(
            Div(
                description_box_children,
                style={
                    "backgroundColor": "var(--mlpeg-surface-2)",
                    "border": "1px solid var(--mlpeg-border)",
                    "borderRadius": "12px",
                    "padding": "16px 20px",
                    "marginTop": "10px",
                    "marginBottom": "8px",
                    "width": "fit-content",
                    "maxWidth": "820px",
                },
            )
        )

    # Wrap each benchmark in a lazy-mounted collapsible card so heavy test suite
    # pages (e.g. MACE-POLAR-1 with many benchmarks) hydrate instantly instead of
    # rendering every benchmark up front. Only the first card on the page opens by
    # default, unless the user has saved an expanded or collapsed preference.
    sections = []
    card_index = 0
    for category_name, tests in benchmarks_by_category.items():
        sections.append(
            Div(
                style={
                    "width": "100%",
                    "height": "1px",
                    "backgroundColor": "var(--mlpeg-divider)",
                    "margin": "32px 0 0",
                }
            )
        )
        sections.append(
            H2(
                category_name,
                style={
                    "color": "var(--mlpeg-heading)",
                    "fontSize": "30px",
                    "marginTop": "24px",
                    "marginBottom": "12px",
                },
            )
        )
        cards = []
        for name, layout in tests:
            cards.append(
                build_benchmark_card(
                    name,
                    layout,
                    open_default=expand_pref == "expanded"
                    or (expand_pref is None and card_index == 0),
                )
            )
            card_index += 1
        # Same grid class as category pages: an implicit `auto` track sizes to
        # max-content, so a wide benchmark table would stretch the track and the
        # .mlpeg-table-scroll wrapper inside it would have nothing to scroll
        # against — the test suite pages kept the inline grid and missed that.
        sections.append(Div(cards, className="mlpeg-benchmark-grid"))

    summary_block = []
    if summary_table is not None:
        # Wrap in the same scroll-card as category pages so a wide test suite
        # summary (e.g. MACE-POLAR-1's many benchmark columns) scrolls inside
        # its card instead of spanning the whole page.
        summary_block = [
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
        ]

    return Div(
        [
            H1(f"{test_suite_label} Benchmarks"),
            build_bibtex_controls(
                test_suite_view.get("bibtex", BibTeXExport()),
                test_suite_view["test_suite_id"],
                scope="All source references. Model and element filters do not apply.",
            ),
            *description_box_block,
            Div(
                (
                    "These benchmarks also appear on their category pages and "
                    "share the same benchmark controls, so weight and threshold "
                    "edits stay in sync across both views."
                ),
                style={
                    "fontSize": "13px",
                    "fontStyle": "italic",
                    "color": "var(--mlpeg-ink-3)",
                    "marginTop": "8px",
                    "marginBottom": "8px",
                },
            ),
            *summary_block,
            build_speed_panel(test_suite_view["speeds"]),
            build_collapse_controls(),
            *sections,
        ]
    )
