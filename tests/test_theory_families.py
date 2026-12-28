"""Tests that every benchmark's level of theory is searchable by family."""

from __future__ import annotations

import json

import pytest
from yaml import safe_load

from ml_peg.analysis import ANALYSIS_ROOT
from ml_peg.analysis.utils.utils import load_metrics_config
from ml_peg.app.utils.load import rebuild_table
from ml_peg.app.utils.reference_weights import reference_weights
from ml_peg.app.utils.theory import (
    REFERENCE_CATEGORIES,
    THEORY_FAMILIES,
    reference_category,
    reference_group,
    theory_families,
    validate_metric_reference,
)
from ml_peg.app.utils.utils import (
    _categorize_benchmark_level,
    build_level_of_theory_warnings,
)


@pytest.mark.parametrize(
    "level", ["Reference-free", "reference free", "Reference-free "]
)
def test_reference_free_warning(level):
    """All accepted spellings of reference-free metrics suppress mismatch icons."""
    styles, _ = build_level_of_theory_warnings(
        [{"MLIP": "A", "id": "A", "M": 2}], {"A": "PBE"}, {"M": level}, {}
    )
    assert not styles
    assert reference_group(level) == "Reference-free"


def test_legacy_reference_selection():
    """Saved sessions keep their selected metrics after the label change."""
    levels = {"Stability": "Reference-free", "Error": "PBE"}
    assert reference_weights(
        None, levels, levels, {"included": ["Reference free"]}
    ) == {
        "Stability": 1,
        "Error": 0,
    }


@pytest.mark.parametrize(
    ("level", "warning"),
    [
        ("ph-AFQMC", "high_level"),
        ("CCSDT(Q)/CBS", "high_level"),
        ("Experimental", "experimental"),
        ("r2SCAN", "dft"),
    ],
)
def test_warning_category(level, warning):
    """The warning follows the method's registered family."""
    assert _categorize_benchmark_level(level) == warning


def levels_of_theory() -> dict[str, list[str]]:
    """
    Collect the level of theory of every metric defined under the analysis root.

    Returns
    -------
    dict[str, list[str]]
        Each level-of-theory label, mapped to the metrics.yml paths that use
        it, relative to the analysis root.
    """
    levels: dict[str, list[str]] = {}

    for path in sorted(ANALYSIS_ROOT.glob("*/*/metrics.yml")):
        config = safe_load(path.read_text()) or {}
        for name, metric in config["metrics"].items():
            source = str(path.relative_to(ANALYSIS_ROOT))
            validate_metric_reference(metric, f"{source} [{name}]")
            if metric["level_of_theory"] is None:
                assert (source, name) == (
                    "physicality/water_slab_dipoles/metrics.yml",
                    "σ",
                )
                continue
            levels.setdefault(metric["level_of_theory"], []).append(source)

    return levels


def test_every_level_of_theory_has_a_family() -> None:
    """
    No benchmark's reference is unreachable by a family search.

    A level of theory matching no family is still searchable by its exact
    label, so the app does not break; it just drops out of "theory:DFT" and
    friends silently. This fails instead, naming the file to fix.
    """
    unrecognised = {
        level: sorted(set(sources))
        for level, sources in levels_of_theory().items()
        if not theory_families(level)
    }

    assert not unrecognised, (
        "Levels of theory matching no family in THEORY_FAMILIES. Add a "
        f"fragment for each, or a new family: {unrecognised}"
    )


def test_levels_of_theory_are_found() -> None:
    """The guard above is reading real data, not an empty glob."""
    levels = levels_of_theory()

    assert len(levels) > 20
    assert "Experimental" in levels


def test_families_are_distinguishable() -> None:
    """No family's fragments are a subset of another's, which would alias them."""
    overlapping = {
        (family, other)
        for family, fragments in THEORY_FAMILIES.items()
        for other, other_fragments in THEORY_FAMILIES.items()
        if family != other
        and any(
            fragment in other_fragment or other_fragment in fragment
            for fragment in fragments
            for other_fragment in other_fragments
        )
    }

    assert not overlapping


def test_unique_reference_categories():
    """One category per method, including case and alias variants."""
    for category, methods in REFERENCE_CATEGORIES.items():
        for method in methods:
            assert reference_category(method) == category


@pytest.mark.parametrize(
    ("level", "category"),
    [
        ("PBE", "GGA"),
        ("PBE+D3", "GGA"),
        ("PBE+U", "GGA + U"),
        ("r2SCAN-3c", "Meta-GGA"),
        ("CCSD(T)/CBS", "Coupled cluster"),
        ("wb97md3 + 1b CCSD(T)", "Mixed references"),
        ("Experimental", "Experiment"),
    ],
)
def test_registered_method(level, category):
    """Only the reference level is needed in a new metric."""
    validate_metric_reference({"level_of_theory": level}, "example metric")
    assert reference_category(level) == category


def test_missing_reference_key():
    """An absent key is distinct from an explicitly unresolved reference."""
    with pytest.raises(ValueError, match="example metric"):
        validate_metric_reference({}, "example metric")
    assert reference_group(None) == "Unspecified"


@pytest.mark.parametrize("level", [" ", "Unspecified", "new-PBE-method"])
def test_invalid_metric_reference(level):
    """Missing or unregistered declarations identify the offending metric."""
    with pytest.raises(ValueError, match="example metric"):
        validate_metric_reference({"level_of_theory": level}, "example metric")


@pytest.mark.parametrize(
    ("benchmark", "metrics", "old_level", "level", "category"),
    [
        (
            "bulk_crystal/materials_discovery",
            ("Stability F1", "DAF", "Energy above hull MAE", "Failed relaxations"),
            "PBE",
            "PBE(+U)",
            "GGA + U",
        ),
        (
            "physicality/water_slab_dipoles",
            ("σ",),
            None,
            None,
            None,
        ),
        (
            "physicality/water_slab_dipoles",
            ("Fraction Breakdown Candidates",),
            None,
            "revPBE-D3",
            "GGA",
        ),
        (
            "physicality/water_cl2_relaxation",
            ("Cl2_stability",),
            None,
            "Reference-free",
            "Reference-free",
        ),
        (
            "molecular/BMIMCl_RDF",
            ("Cl-C Bonds Formed",),
            "Reference free",
            "Reference-free",
            "Reference-free",
        ),
        (
            "nebs/grambow_organics",
            ("Convergence Rate",),
            None,
            "Reference-free",
            "Reference-free",
        ),
        (
            "nebs/grambow_organics",
            ("Barrier Height MAE",),
            "wB97X-D3/def2-TZVP",
            "wB97X-D3/def2-TZVP",
            "Hybrid DFT",
        ),
        (
            "molecular_reactions/tautomers",
            ("MAE", "Tautomer Score"),
            None,
            "ωB97M-D3(BJ)/def2-TZVPPD",
            "Hybrid DFT",
        ),
        (
            "nebs/li_diffusion",
            ("Path B error", "Path C error"),
            "Perdew-Wang",
            "Perdew-Wang",
            "GGA",
        ),
        (
            "molecular_dynamics/bond_length_distribution",
            ("Bond Length Deviation",),
            "DFT",
            "B3LYP/6-31G(2df,p)",
            "Hybrid DFT",
        ),
    ],
)
def test_corrected_benchmark_references(
    tmp_path, benchmark, metrics, old_level, level, category
):
    """Current analysis metadata must not reclassify historical results."""
    thresholds, _, _ = load_metrics_config(ANALYSIS_ROOT / benchmark / "metrics.yml")
    for metric in metrics:
        assert thresholds[metric]["level_of_theory"] == level
        assert reference_category(thresholds[metric]["level_of_theory"]) == category

    path = tmp_path / benchmark / "table.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "columns": [
                    {"name": key, "id": key} for key in ("MLIP", "Score", *metrics)
                ],
                "data": [],
                "weights": dict.fromkeys(metrics, 1),
                "tooltip_header": {},
                "thresholds": {
                    key: {"good": 0, "bad": 1, "unit": "-"} for key in metrics
                },
                "metric_levels_of_theory": dict.fromkeys(metrics, old_level),
            }
        )
    )
    table = rebuild_table(path, id="benchmark")
    recorded = "Reference-free" if old_level == "Reference free" else old_level
    assert table.metric_levels_of_theory == dict.fromkeys(metrics, recorded)


def test_legacy_threshold_references(tmp_path):
    """Use only the saved thresholds when the per-metric mapping is absent."""
    path = tmp_path / "molecular_reactions" / "tautomers" / "table.json"
    path.parent.mkdir(parents=True)
    metrics = ("MAE", "Tautomer Score")
    table = {
        "columns": [{"name": key, "id": key} for key in ("MLIP", "Score", *metrics)],
        "data": [],
        "weights": dict.fromkeys(metrics, 1),
        "tooltip_header": {},
        "thresholds": {key: {"good": 0, "bad": 1, "unit": "-"} for key in metrics},
    }
    table["thresholds"]["Tautomer Score"]["level"] = "DFT"
    path.write_text(json.dumps(table))
    levels = rebuild_table(path, id="legacy").metric_levels_of_theory
    assert levels == {"MAE": None, "Tautomer Score": "DFT"}
    assert reference_weights(None, metrics, levels, ["Unspecified"]) == {
        "MAE": 1,
        "Tautomer Score": 0,
    }
    assert reference_weights(None, metrics, levels, ["DFT"]) == {
        "MAE": 0,
        "Tautomer Score": 1,
    }
