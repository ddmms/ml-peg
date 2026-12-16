"""Allow locally staged NaCl structures in place of the input archive."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """
    Register an optional local structure directory.

    Parameters
    ----------
    parser
        Pytest argument parser.
    """
    parser.addoption("--nacl-input-dir", type=str, default=None)
