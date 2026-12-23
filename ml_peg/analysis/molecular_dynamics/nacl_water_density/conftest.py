"""Configure NaCl density analysis without running new simulations."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """
    Register analysis input and averaging options.

    Parameters
    ----------
    parser
        Pytest command-line parser.
    """
    group = parser.getgroup("nacl-density-analysis")
    group.addoption("--nacl-analysis-input-dir", default=None)
    group.addoption("--nacl-reference-file", default=None)
    group.addoption(
        "--nacl-run-tag", help="Read the original tagged simulation outputs"
    )
    # Keep accepting the original production command with the fixed benchmark cutoff.
    group.addoption(
        "--nacl-equilibration-ps", type=float, choices=(500.0,), default=500.0
    )
