"""Tests for sidebar search metadata and query matching."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ml_peg.app.utils.search import (
    build_search_entries,
    match_entries,
    metric_metadata,
    parse_query,
)
from ml_peg.app.utils.speed import SPEED_LEVELS
from ml_peg.app.utils.theory import summarise_theory, theory_families


@pytest.mark.parametrize(
    "level, expected",
    [
        ("CCSD(T)/CBS", ["Coupled cluster"]),
        ("DLPNO-CCSD(T)", ["Coupled cluster"]),
        ("PBEsol", ["DFT"]),
        ("r2SCAN-3c", ["DFT"]),
        ("optB86b+vdW", ["DFT"]),
        ("Experimental", ["Experimental"]),
        ("ph-AFQMC", ["Quantum Monte Carlo"]),
        # A composite reference belongs to every family it draws on
        ("wb97md3 + 1b CCSD(T)", ["Coupled cluster", "DFT"]),
        ("", []),
        (None, []),
        ("some-new-method", []),
    ],
)
def test_theory_families(level: str | None, expected: list[str]) -> None:
    """Free-text levels of theory are grouped into searchable families."""
    assert theory_families(level) == expected


def test_summarise_theory_deduplicates() -> None:
    """Repeated and missing metric levels collapse to unique sorted labels."""
    labels, families = summarise_theory(["PBE", "PBE", None, " CCSD(T) ", ""])

    assert labels == ["CCSD(T)", "PBE"]
    assert families == ["Coupled cluster", "DFT"]


def test_metric_metadata_reads_table_metadata() -> None:
    """Metric names, tooltips and levels are collected off the loaded table."""
    table = SimpleNamespace(
        metric_levels_of_theory={"Overall MAE": "Experimental", "Charged MAE": None},
        tooltip_header={
            # Markdown tooltips, as the build_table decorator writes them, and
            # the plain strings older saved tables still hold
            "Overall MAE": {"value": "Mean Absolute Error for all systems"},
            "Charged MAE": "Mean Absolute Error for charged systems",
        },
    )

    assert metric_metadata(table) == {
        "metrics": ["Charged MAE", "Overall MAE"],
        "metric_docs": [
            "Mean Absolute Error for charged systems",
            "Mean Absolute Error for all systems",
        ],
        "theory_labels": ["Experimental"],
        "theory_families": ["Experimental"],
    }


def test_metric_metadata_drops_composed_theory_line() -> None:
    """The level of theory appended to a tooltip is not part of the metric."""
    table = SimpleNamespace(
        metric_levels_of_theory={"Overall MAE": "PBE"},
        tooltip_header={
            "Overall MAE": {
                # As load_metrics_config composes it: tooltip, unit, then the
                # level of theory on its own markdown line
                "value": "Mean Absolute Error [eV/atom]  \nLevel of theory: PBE",
                "type": "markdown",
            }
        },
    )

    metadata = metric_metadata(table)

    assert metadata["metric_docs"] == ["Mean Absolute Error [eV/atom]"]
    assert metadata["theory_labels"] == ["PBE"]


def test_metric_metadata_skips_shared_columns() -> None:
    """Columns every benchmark carries are not searchable metrics."""
    table = SimpleNamespace(
        metric_levels_of_theory={"Overall MAE": "PBE"},
        tooltip_header={
            "MLIP": "Model identifier, hover for configuration details.",
            "Model": "Name of the model",
            "Score": "Weighted score across metrics",
            "Overall MAE": {"value": "Mean Absolute Error"},
        },
    )

    metadata = metric_metadata(table)

    assert metadata["metrics"] == ["Overall MAE"]
    assert metadata["metric_docs"] == ["Mean Absolute Error"]


def test_metric_metadata_without_metadata() -> None:
    """A table built without metric metadata contributes nothing."""
    assert metric_metadata(SimpleNamespace()) == {
        "metrics": [],
        "metric_docs": [],
        "theory_labels": [],
        "theory_families": [],
    }


def test_metric_metadata_feeds_search_entries() -> None:
    """
    What ``metric_metadata`` produces is what ``build_search_entries`` reads.

    The other tests here hand-write that dict, so a key renamed on one side
    alone would leave them passing while the app quietly lost every badge and
    metric match. This one passes the real thing through.
    """
    table = SimpleNamespace(
        metric_levels_of_theory={"Adsorption MAE": "PBE"},
        tooltip_header={
            "MLIP": "Model identifier",
            "Adsorption MAE": {"value": "Mean Absolute Error of adsorption [eV]"},
        },
    )

    entries = build_search_entries(
        category_paths={"Surfaces": "/category/surfaces"},
        test_suite_paths={},
        test_suite_labels={},
        category_views={
            "Surfaces": {
                "tests": [
                    {
                        "name": "S24",
                        "description": "Surface adsorption energies",
                        "speed": "fast",
                        "metric_metadata": metric_metadata(table),
                    }
                ]
            }
        },
    )
    benchmark = next(entry for entry in entries if entry["label"] == "S24")

    assert "adsorption mae" in benchmark["fields"]["metric"]
    assert "mean absolute error of adsorption" in benchmark["fields"]["metric"]
    assert "model identifier" not in benchmark["fields"]["metric"]
    assert "pbe" in benchmark["fields"]["theory"]
    assert "dft" in benchmark["fields"]["theory"]
    assert benchmark["badges"] == [
        {"text": "DFT", "title": "PBE"},
        {"text": "Fast", "title": SPEED_LEVELS["fast"]["tooltip"]},
    ]


@pytest.mark.parametrize(
    "query, expected",
    [
        ("S30L", [(None, "s30l")]),
        ("theory:Experimental", [("theory", "experimental")]),
        ("LEVEL:PBE", [("theory", "pbe")]),
        ("cat:surfaces speed:fast", [("category", "surfaces"), ("speed", "fast")]),
        ('theory:"coupled cluster"', [("theory", "coupled cluster")]),
        ("mae theory:PBE", [(None, "mae"), ("theory", "pbe")]),
        # An unknown prefix is not a field, so the term is searched literally
        ("http://example.com", [(None, "http://example.com")]),
        ("   ", []),
        # A field halfway through being typed constrains nothing yet
        ("theory:", []),
        ("S30L theory:", [(None, "s30l")]),
        # ... but a word that merely ends in a colon is still a term
        ("note:", [(None, "note:")]),
    ],
)
def test_parse_query(query: str, expected: list[tuple[str | None, str]]) -> None:
    """Field prefixes, quoting and plain terms are split out of a query."""
    assert parse_query(query) == expected


@pytest.fixture
def entries() -> list[dict[str, object]]:
    """
    Build search entries for two categories of benchmark.

    Returns
    -------
    list[dict[str, object]]
        Entries covering a category page, a test suite page and three
        benchmarks with contrasting metadata.
    """
    return build_search_entries(
        category_paths={
            "Supramolecular Complexes": "/category/supramolecular-complexes",
            "Surfaces": "/category/surfaces",
        },
        test_suite_paths={"mlip_arena": "/test_suite/mlip_arena"},
        test_suite_labels={"mlip_arena": "MLIP Arena"},
        category_views={
            "Supramolecular Complexes": {
                "tests": [
                    {
                        "name": "S30L",
                        "description": "Host-guest association energies",
                        "speed": "fast",
                        "metric_metadata": {
                            "metrics": ["Overall MAE", "Charged MAE"],
                            "metric_docs": ["Mean Absolute Error for all systems"],
                            "theory_labels": ["Experimental"],
                            "theory_families": ["Experimental"],
                        },
                    },
                    {
                        "name": "LNCI16",
                        "description": "Large non-covalent complexes",
                        "speed": "slow",
                        "metric_metadata": {
                            "metrics": ["Overall MAE"],
                            "metric_docs": ["Mean Absolute Error"],
                            "theory_labels": ["DLPNO-CCSD(T)/CBS"],
                            "theory_families": ["Coupled cluster"],
                        },
                    },
                ]
            },
            "Surfaces": {
                "tests": [
                    {
                        "name": "S24",
                        "description": "Surface adsorption energies",
                        "speed": "fast",
                        "metric_metadata": {
                            "metrics": ["Adsorption MAE"],
                            "metric_docs": ["Mean Absolute Error of adsorption"],
                            "theory_labels": ["PBE"],
                            "theory_families": ["DFT"],
                        },
                    }
                ]
            },
        },
    )


def labels(matches: list[dict[str, object]]) -> list[str]:
    """
    List the labels of matched entries.

    Parameters
    ----------
    matches
        Entries returned by ``match_entries``.

    Returns
    -------
    list[str]
        Label of each match, in the order returned.
    """
    return [match["label"] for match in matches]


def test_match_plain_term_searches_every_field(
    entries: list[dict[str, object]],
) -> None:
    """A bare term still matches names, descriptions and now metadata too."""
    assert labels(match_entries(entries, "S30L")) == ["S30L"]
    assert labels(match_entries(entries, "host-guest")) == ["S30L"]
    assert labels(match_entries(entries, "Experimental")) == ["S30L"]
    assert labels(match_entries(entries, "adsorption")) == ["S24"]


def test_match_restricted_to_theory(entries: list[dict[str, object]]) -> None:
    """A ``theory:`` term matches only the level of theory field."""
    assert labels(match_entries(entries, "theory:experimental")) == ["S30L"]
    assert labels(match_entries(entries, "theory:ccsd")) == ["LNCI16"]
    assert labels(match_entries(entries, 'theory:"coupled cluster"')) == ["LNCI16"]
    assert labels(match_entries(entries, "theory:dft")) == ["S24"]
    # "Surfaces" appears in a description and a category, but in no theory label
    assert match_entries(entries, "theory:surface") == []


def test_match_restricted_to_other_fields(entries: list[dict[str, object]]) -> None:
    """Metric, speed, category and kind terms each match their own field."""
    assert labels(match_entries(entries, "metric:charged")) == ["S30L"]
    assert labels(match_entries(entries, "speed:slow")) == ["LNCI16"]
    # The category's own page belongs to the category, so it is listed too
    assert labels(match_entries(entries, "cat:surfaces")) == ["S24", "Surfaces"]
    assert labels(match_entries(entries, "kind:category")) == [
        "Supramolecular Complexes",
        "Surfaces",
    ]
    assert labels(match_entries(entries, "kind:suite")) == ["MLIP Arena"]


def test_test_suite_searchable_by_id(entries: list[dict[str, object]]) -> None:
    """A test suite page is reachable by the id naming it in the URL."""
    assert labels(match_entries(entries, "mlip_arena")) == ["MLIP Arena"]
    assert labels(match_entries(entries, "name:mlip_arena")) == ["MLIP Arena"]


def test_bare_term_does_not_match_kind(entries: list[dict[str, object]]) -> None:
    """A bare term skips the kind field, which holds words users type by chance."""
    # "cat" is typed on the way to "catalysis", not to list every category
    assert match_entries(entries, "cat") == []
    assert match_entries(entries, "benchmark") == []
    # Still reachable by naming the field
    assert labels(match_entries(entries, "kind:benchmark")) == ["LNCI16", "S24", "S30L"]


def test_bare_term_does_not_match_speed_runtime(
    entries: list[dict[str, object]],
) -> None:
    """Speed is searchable by level and label, but not by its runtime text."""
    assert match_entries(entries, "min") == []
    assert labels(match_entries(entries, "fast")) == ["S24", "S30L"]


def test_speed_matches_without_its_punctuation() -> None:
    """Nobody types the underscore in "multi_day" or the hyphen in "Multi-day"."""
    entries = build_search_entries(
        category_paths={"Surfaces": "/category/surfaces"},
        test_suite_paths={},
        test_suite_labels={},
        category_views={
            "Surfaces": {
                "tests": [
                    {"name": "S24", "description": "", "speed": "multi_day"},
                ]
            }
        },
    )

    assert labels(match_entries(entries, "multi day")) == ["S24"]
    assert labels(match_entries(entries, "multi_day")) == ["S24"]
    assert labels(match_entries(entries, "speed:multi-day")) == ["S24"]


def test_match_combines_terms(entries: list[dict[str, object]]) -> None:
    """Every term must match, so terms narrow the results."""
    assert labels(match_entries(entries, "mae theory:dft")) == ["S24"]
    assert match_entries(entries, "mae theory:dft speed:slow") == []
    assert labels(match_entries(entries, "speed:fast metric:mae")) == ["S24", "S30L"]


def test_match_orders_name_matches_first(entries: list[dict[str, object]]) -> None:
    """Entries whose name starts with the typed term come first."""
    assert labels(match_entries(entries, "s")) == [
        "S24",
        "S30L",
        "Supramolecular Complexes",
        "Surfaces",
        "LNCI16",
    ]


def test_empty_query_matches_nothing(entries: list[dict[str, object]]) -> None:
    """A blank query lists nothing rather than everything."""
    assert match_entries(entries, "   ") == []


def test_entries_carry_badges(entries: list[dict[str, object]]) -> None:
    """Benchmarks show their theory family and speed; pages show neither."""
    badges = {
        entry["label"]: [badge["text"] for badge in entry["badges"]]
        for entry in entries
    }

    assert badges["S30L"] == ["Experimental", "Fast"]
    assert badges["LNCI16"] == ["Coupled cluster", "Slow"]
    assert badges["Surfaces"] == []


def test_theory_badges_name_their_levels(entries: list[dict[str, object]]) -> None:
    """A summarised family keeps the levels behind it as hover text."""
    badges = {entry["label"]: entry["badges"] for entry in entries}

    assert badges["LNCI16"][0] == {
        "text": "Coupled cluster",
        "title": "DLPNO-CCSD(T)/CBS",
    }
    assert badges["LNCI16"][1]["title"] == SPEED_LEVELS["slow"]["tooltip"]
