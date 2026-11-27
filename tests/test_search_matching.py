"""Tests for the search metadata collected from each benchmark."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ml_peg.app.utils.search import metric_metadata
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
