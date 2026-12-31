"""Grouping of reference level-of-theory labels into searchable families."""

from __future__ import annotations

from collections.abc import Iterable

# Register each method once under its dropdown heading, in display order.
# Use the part before the basis set slash. Aliases below share a selectable group.
REFERENCE_CATEGORIES = {
    "LDA": {"LDA"},
    "GGA": {
        "PBE",
        "PBEsol",
        "RPBE",
        "revPBE",
        "revPBE-D3",
        "GGA-PW91",
        "PW91",
        "Perdew-Wang",
    },
    "GGA + U": {"PBE+U", "PBE(+U)"},
    "Meta-GGA": {"RSCAN", "SCAN", "r²SCAN", "TPSS"},
    "Hybrid DFT": {
        "B3LYP",
        "ωB97M-D3(BJ)",
        "B3LYP-D3(BJ)",
        "wB97X-D3",
        "ωB97M-V",
        "revPBE0+D3",
    },
    "Nonlocal vdW functionals": {"optB86b+vdW", "optB88-vdW"},
    "Other DFT": {"DFT"},
    "Perturbation theory": {"MP2", "RPA@PBE0"},
    "Coupled cluster": {
        "CCSD(T)",
        "CCSD(T)-F12",
        "CCSDT(Q)",
        "DLPNO-CCSD(T)",
        "PNO-LCCSD(T)-F12",
    },
    "Quantum Monte Carlo": {"DMC", "ph-AFQMC", "FCIQMC"},
    "Mixed references": {"wb97md3 + 1b CCSD(T)", "ωB97M + 1b CCSD(T)+D3"},
    "Other references": set(),
    "Experiment": {"Experimental"},
    "Reference-free": {"Reference-free"},
}


# Match whole labels so PBE+U, RPBE, PBEsol and mixed references stay distinct.
_REFERENCE_GROUPS = {
    "Reference-free": ("Reference-free", "Reference free"),
    "PBE": (
        "PBE",
        "PBE+D3",
        "PBE-D3",
        "PBE-D3(0)",
        "PBE-D3(BJ)",
        "PBE+D3(BJ)",
        "PBE+D3(0)",
        "PBE-D4",
        "PBE+D4",
    ),
    "RPBE": ("RPBE", "RPBE+D3", "RPBE-D3", "RPBE-D3(0)", "RPBE+D3(0)"),
    "r²SCAN": ("r2SCAN", "r²SCAN", "r2SCAN-3c", "r²SCAN-3c"),
}
_ALIASES = {
    label.casefold(): group
    for group, labels in _REFERENCE_GROUPS.items()
    for label in labels
}


def reference_group(level: str | None) -> str:
    """
    Return the selectable group for a metric's reference label.

    Parameters
    ----------
    level
        Reference label from the metric metadata.

    Returns
    -------
    str
        Selectable reference group.
    """
    label = level.strip() if isinstance(level, str) else ""
    return _ALIASES.get(label.casefold(), label or "Unspecified")


_METHOD_CATEGORIES = {
    method.casefold(): category
    for category, methods in REFERENCE_CATEGORIES.items()
    for method in methods
}


def reference_category(level: str | None) -> str | None:
    """
    Look up a reference method without changing the displayed basis set.

    Parameters
    ----------
    level
        Full reference label from the metric or a saved table.

    Returns
    -------
    str | None
        Registered category, or None for unknown or missing references.
    """
    method = (level or "").partition("/")[0].strip()
    return _METHOD_CATEGORIES.get(reference_group(method).casefold())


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
    # An explicit null preserves an unresolved reference as Unspecified.
    # The benchmark inventory test guards against new unresolved entries.
    if "level_of_theory" in metadata and metadata["level_of_theory"] is None:
        return
    level = metadata.get("level_of_theory")
    if not isinstance(level, str) or level.strip().casefold() in {"", "unspecified"}:
        raise ValueError(f"{source}: specify level_of_theory or use 'Reference-free'")
    if reference_category(level) is None:
        raise ValueError(
            f"{source}: register {level!r} in REFERENCE_CATEGORIES "
            "in ml_peg/app/utils/theory.py"
        )


# Free-text search fallback for older tables with unregistered methods.
THEORY_FAMILIES: dict[str, tuple[str, ...]] = {
    "Experimental": ("experiment",),
    "Reference-free": ("reference-free", "reference free"),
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

    category = reference_category(level)
    if category == "Experiment":
        return ["Experimental"]
    if category == "Mixed references":
        return ["Coupled cluster", "DFT"]
    if category in {
        "Reference-free",
        "Coupled cluster",
        "Quantum Monte Carlo",
        "Perturbation theory",
    }:
        return [category]
    if category and category != "Other references":
        return ["DFT"]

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
