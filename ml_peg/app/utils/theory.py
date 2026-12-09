"""Grouping of reference level-of-theory labels into searchable families."""

from __future__ import annotations

from collections.abc import Iterable

# Categories in display order, with fallback method labels for older tables.
REFERENCE_CATEGORIES = {
    "LDA": {"lda"},
    "GGA": {"pbe", "pbesol", "rpbe", "revpbe", "revpbe-d3", "gga-pw91", "pw91"},
    "GGA + U": {"pbe+u"},
    "Meta-GGA": {"rscan", "scan", "r²scan", "tpss"},
    "Hybrid DFT": {"b3lyp-d3(bj)", "wb97x-d3", "ωb97m-v"},
    "Nonlocal vdW functionals": {"optb86b+vdw", "optb88-vdw"},
    "Other DFT": {"dft", "perdew-wang"},
    "Perturbation theory": {"mp2"},
    "Coupled cluster": {
        "ccsd(t)",
        "ccsd(t)-f12",
        "ccsdt(q)",
        "dlpno-ccsd(t)",
        "pno-lccsd(t)-f12",
    },
    "Quantum Monte Carlo": {"dmc", "ph-afqmc", "fciqmc"},
    "Mixed references": {"wb97md3 + 1b ccsd(t)", "ωb97m + 1b ccsd(t)+d3"},
    "Other references": set(),
    "Experiment": {"experimental"},
    "Reference free": {"reference free"},
}


def validate_metric_reference(metadata: dict, source: str) -> None:
    """
    Check the reference metadata on a benchmark metric.

    Parameters
    ----------
    metadata
        Metric definition or table threshold entry.
    source
        Filename and metric name to report in validation errors.
    """
    level = metadata.get("level_of_theory")
    if not isinstance(level, str) or level.strip().casefold() in {"", "unspecified"}:
        raise ValueError(f"{source}: specify level_of_theory or use 'Reference free'")
    category = metadata.get("level_of_theory_category")
    if category not in REFERENCE_CATEGORIES:
        raise ValueError(
            f"{source}: level_of_theory_category must be one of "
            f"{', '.join(REFERENCE_CATEGORIES)} (got {category!r})"
        )
    if (level == "Reference free") != (category == "Reference free"):
        raise ValueError(f"{source}: use 'Reference free' for both method and category")


# Levels of theory are free text in each benchmark's `metrics.yml`, so a search
# for "coupled cluster" or "DFT" cannot match them directly. Each family lists
# the lowercase fragments that identify it; a label matching fragments from more
# than one family (e.g. "wb97md3 + 1b CCSD(T)") belongs to all of them.
# Ordered most specific first, so a fragment shared with a broader family (e.g.
# "qmc" inside "afqmc") is still attributed correctly.
THEORY_FAMILIES: dict[str, tuple[str, ...]] = {
    "Experimental": ("experiment",),
    "Reference free": ("reference free",),
    "Coupled cluster": ("ccsd", "cepa", "lno-cc", "pno-cc"),
    "Perturbation theory": ("mp2",),
    "Quantum Monte Carlo": ("qmc", "dmc", "fciqmc"),
    "DFT": (
        "b3lyp",
        "b97",
        "blyp",
        "dft",
        "hse",
        "lda",
        "m06",
        "optb86",
        "optb88",
        "pbe",
        "perdew-wang",
        "pw91",
        "revpbe",
        "scan",
        "tpss",
        "vwn",
    ),
}


def theory_families(level: str | None) -> list[str]:
    """
    Find the families a level-of-theory label belongs to.

    Parameters
    ----------
    level
        Level-of-theory label, as written in a benchmark's ``metrics.yml``, or
        None for a metric that does not define one.

    Returns
    -------
    list[str]
        Matching family names, in ``THEORY_FAMILIES`` order. Empty when the
        label is missing or unrecognised.
    """
    if not level:
        return []

    text = level.casefold()
    return [
        family
        for family, fragments in THEORY_FAMILIES.items()
        if any(fragment in text for fragment in fragments)
    ]


def summarise_theory(levels: Iterable[str | None]) -> tuple[list[str], list[str]]:
    """
    Summarise the levels of theory used by a benchmark's metrics.

    Parameters
    ----------
    levels
        Level-of-theory label of each metric, with None where undefined.

    Returns
    -------
    tuple[list[str], list[str]]
        Sorted unique labels, and the families they belong to in
        ``THEORY_FAMILIES`` order.
    """
    labels = sorted({level.strip() for level in levels if level and level.strip()})
    families = {family for label in labels for family in theory_families(label)}

    return labels, [family for family in THEORY_FAMILIES if family in families]
