"""Tests for user-defined benchmark collections."""

from __future__ import annotations

from types import SimpleNamespace

from dash import no_update
from dash.dash_table import DataTable
from dash.html import Div
import pytest

from ml_peg.app.utils.build_collections import (
    benchmark_columns,
    build_benchmark_index,
    build_collection_page_layout,
    changed_keys,
    collection_weights,
    rescore_rows,
    resolve_query,
    update_members,
)
from ml_peg.app.utils.search import build_search_entries, match_entries, metric_metadata


def _table(name: str) -> DataTable:
    """
    Build a stand-in benchmark table.

    Parameters
    ----------
    name
        Benchmark name the table belongs to.

    Returns
    -------
    DataTable
        Table with only the id the collection code reads.
    """
    return DataTable(id=f"{name}-table")


def _views(categories: dict[str, list[str]]) -> dict[str, dict[str, object]]:
    """
    Build category views covering the given benchmarks.

    Parameters
    ----------
    categories
        Benchmark names, keyed by category title.

    Returns
    -------
    dict[str, dict[str, object]]
        Category views in the shape ``build_benchmark_index`` expects.
    """
    return {
        title: {
            "title": title,
            "tests": [
                {"name": name, "layout": None, "speed": "fast"} for name in names
            ],
        }
        for title, names in categories.items()
    }


def _tables(categories: dict[str, list[str]]) -> dict[str, dict[str, DataTable]]:
    """
    Build the benchmark tables matching ``_views``.

    Parameters
    ----------
    categories
        Benchmark names, keyed by category title.

    Returns
    -------
    dict[str, dict[str, DataTable]]
        Tables keyed by category then benchmark name.
    """
    return {
        title: {name: _table(name) for name in names}
        for title, names in categories.items()
    }


def test_build_benchmark_index_orders_by_category() -> None:
    """Benchmarks are indexed by name, in category then benchmark order."""
    categories = {"Physicality": ["Extensivity"], "Bulk": ["Iron Properties"]}

    index = build_benchmark_index(_views(categories), _tables(categories))

    assert list(index) == ["Iron Properties", "Extensivity"]
    assert index["Extensivity"]["category"] == "Physicality"
    assert index["Extensivity"]["table"].id == "Extensivity-table"


def test_build_benchmark_index_rejects_duplicate_names() -> None:
    """A name in two categories would make membership ambiguous."""
    categories = {"Physicality": ["Extensivity"], "Bulk": ["Extensivity"]}

    with pytest.raises(ValueError, match="appears in both"):
        build_benchmark_index(_views(categories), _tables(categories))


def test_collection_weights_zero_everything_outside_the_collection() -> None:
    """Only members carry weight, so only they count towards the score."""
    columns = ["A Score", "B Score", "C Score"]

    weights = collection_weights(["A", "C"], columns, None, None)

    assert weights == {"A Score": 1.0, "B Score": 0.0, "C Score": 1.0}


def test_collection_weights_use_remembered_weights() -> None:
    """Members keep the weight remembered for them, even a deliberate zero."""
    columns = ["A Score", "B Score", "C Score"]
    remembered = {"A Score": 3.0, "B Score": 0.0}

    weights = collection_weights(["A", "B", "C"], columns, None, remembered)

    # C has nothing remembered, so starts counting fully
    assert weights == {"A Score": 3.0, "B Score": 0.0, "C Score": 1.0}


def test_collection_weights_ignore_remembered_non_members() -> None:
    """A remembered weight does not bring a benchmark back into the score."""
    weights = collection_weights([], ["A Score"], None, {"A Score": 2.0})

    assert weights == {"A Score": 0.0}


def test_collection_weights_zero_columns_the_table_no_longer_has() -> None:
    """A stored column from an older build cannot count towards the score."""
    weights = collection_weights(["A"], ["A Score"], {"Gone Score": 1.0}, None)

    assert weights == {"A Score": 1.0, "Gone Score": 0.0}


def test_changed_keys_patches_only_differences() -> None:
    """Unchanged keys are left alone, so concurrent edits to them survive."""
    patch = changed_keys({"A": 1.0, "B": 2.0}, {"A": 1.0, "B": 3.0})

    assert [op["location"] for op in patch.to_plotly_json()["operations"]] == [["B"]]
    assert changed_keys({"A": 1.0}, {"A": 1.0}) is no_update


def test_benchmark_columns_excludes_reserved_columns() -> None:
    """MLIP, Score and friends are not benchmarks to collect."""
    table = DataTable(
        id="collection-table",
        columns=[{"id": "MLIP"}, {"id": "Score"}, {"id": "A Score"}],
    )

    assert benchmark_columns(table) == ["A Score"]


def test_resolve_query_returns_matching_benchmarks_only() -> None:
    """Categories and test suites match the query but cannot be collected."""
    categories = {"Physicality": ["Extensivity"]}
    entries = build_search_entries(
        {"Physicality": "/category/physicality"},
        {"suite": "/test-suite/suite"},
        {"suite": "Physicality suite"},
        _views(categories),
    )

    assert resolve_query(entries, "physicality") == ["Extensivity"]
    assert resolve_query(entries, "extensivity") == ["Extensivity"]
    assert resolve_query(entries, "nothing-matches-this") == []


@pytest.mark.parametrize(
    "selected, trigger, expected",
    [
        (["A"], "collection-clear", []),
        (["A"], "collection-add", ["A", "B", "C"]),
        (["A"], {"type": "collection-result", "index": "B"}, ["A", "B"]),
        # A result toggle removes what is already collected
        (["A", "B"], {"type": "collection-result", "index": "A"}, ["B"]),
        (["A", "B"], {"type": "collection-remove", "index": "B"}, ["A"]),
        (None, {"type": "collection-result", "index": "B"}, ["B"]),
    ],
)
def test_update_members(
    selected: list[str] | None, trigger: str | dict, expected: list[str]
) -> None:
    """Each control adds, removes or clears as its label says."""
    assert update_members(selected, trigger, ["A", "B", "C"]) == expected


def test_rescore_rows_fixes_stale_scores() -> None:
    """Scores saved under other weights are recomputed from the members."""
    rows = [{"MLIP": "m", "A Score": 0.2, "B Score": 0.8, "Score": None}]

    rescored = rescore_rows(
        rows, {"A Score": 1.0, "B Score": 0.0}, ["A Score", "B Score"]
    )

    assert rescored[0]["Score"] == pytest.approx(0.2)
    # The saved rows are left as they were
    assert rows[0]["Score"] is None


def test_rescore_rows_skips_up_to_date_scores() -> None:
    """Nothing is sent back when the saved scores already match."""
    rows = [{"MLIP": "m", "A Score": 0.2, "B Score": 0.8, "Score": 0.2}]

    weights = {"A Score": 1.0, "B Score": 0.0}

    assert rescore_rows(rows, weights, ["A Score", "B Score"]) is no_update
    assert rescore_rows(None, {"A Score": 1.0}, ["A Score"]) is no_update


def test_rescore_rows_drops_columns_the_table_no_longer_has() -> None:
    """A benchmark removed from the build cannot count, whatever its weight."""
    rows = [{"MLIP": "m", "id": "m", "A Score": 0.2, "Gone Score": 0.8, "Score": 0.2}]

    # No weight for the removed column, as after a write that omits it
    rescored = rescore_rows(rows, {"A Score": 1.0}, ["A Score"])

    assert rescored == [{"MLIP": "m", "id": "m", "A Score": 0.2, "Score": 0.2}]


@pytest.mark.parametrize(
    ("query", "matches"),
    [
        ("theory:GGA", ["Mixed", "PBE"]),
        ("theory:meta-GGA", ["Mixed", "SCAN"]),
        ('theory:"GGA + U"', ["Hubbard"]),
        ('theory:"Hybrid DFT"', ["Hybrid"]),
        ("theory:hybrid", ["Hybrid"]),
        ("theory:DFT", ["Hubbard", "Hybrid", "Mixed", "PBE", "SCAN"]),
        ("theory:Reference-free", ["Stability"]),
        ("theory:GGA theory:Meta-GGA", ["Mixed"]),
    ],
)
def test_reference_family_search(query, matches):
    """Sidebar and collection searches share the registry and match any metric."""
    levels = {
        "PBE": ["PBE+D3"],
        "Mixed": ["PBEsol", "r2SCAN"],
        "SCAN": ["SCAN"],
        "Hybrid": ["B3LYP/def2-TZVP"],
        "Hubbard": ["PBE+U"],
        "Stability": ["Reference-free"],
    }
    views = _views({"Test": list(levels)})
    for test in views["Test"]["tests"]:
        table = SimpleNamespace(
            metric_levels_of_theory={
                f"Metric {i}": level for i, level in enumerate(levels[test["name"]])
            }
        )
        test["metric_metadata"] = metric_metadata(table)
    entries = build_search_entries({"Test": "/test"}, {}, {}, views)
    assert [item["label"] for item in match_entries(entries, query)] == matches
    assert resolve_query(entries, query) == matches


def test_collection_mounts_without_the_full_score_matrix() -> None:
    """The first render is small and preserves the full table for later scoring."""
    table = DataTable(
        id="collection-table",
        columns=[{"id": "MLIP"}, {"id": "Score"}, {"id": "A Score"}],
        data=[{"MLIP": "model", "A Score": 0.8}],
        style_data_conditional=[{"if": {"column_id": "A Score"}, "color": "red"}],
    )
    page = build_collection_page_layout({}, table, Div())
    initial = page[table.id]
    assert not benchmark_columns(initial)
    assert not initial.data
    assert not initial.style_data_conditional
    assert benchmark_columns(table) == ["A Score"]
    assert table.data[0]["A Score"] == 0.8
