"""Tests that every benchmark's level of theory is searchable by family."""

from __future__ import annotations

from yaml import safe_load

from ml_peg.analysis import ANALYSIS_ROOT
from ml_peg.app.utils.theory import THEORY_FAMILIES, theory_families


def levels_of_theory() -> dict[str, list[str]]:
    """
    Collect the level of theory of every metric defined under the analysis root.

    Returns
    -------
    dict[str, list[str]]
        Each level-of-theory label, mapped to the metrics.yml paths that use
        it, relative to the analysis root. Metrics leaving it undefined are
        skipped: a missing reference is the benchmark author's call, whereas an
        unrecognised one is a gap in THEORY_FAMILIES.
    """
    levels: dict[str, list[str]] = {}

    for path in sorted(ANALYSIS_ROOT.glob("*/*/metrics.yml")):
        config = safe_load(path.read_text()) or {}
        for metric in (config.get("metrics") or {}).values():
            level = (metric or {}).get("level_of_theory")
            if isinstance(level, str) and level.strip():
                source = str(path.relative_to(ANALYSIS_ROOT))
                levels.setdefault(level.strip(), []).append(source)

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
