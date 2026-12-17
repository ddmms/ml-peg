"""Select the input structure to run with the --system option."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """
    Add the crystal-selection option.

    Parameters
    ----------
    parser
        Pytest argument parser.
    """
    try:
        # Zero-based index into the sorted inputs: Al, Cu, Fe, Ni, Ti
        parser.addoption(
            "--system", action="store", default=0, type=int, choices=range(5)
        )
    except ValueError:
        pass


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """
    Parametrise over the system requested, so each is logged separately.

    Read as a fixture, the system would not reach the run log, and every system
    would be recorded as the same calculation.

    Parameters
    ----------
    metafunc
        Test being collected.
    """
    if "system" in metafunc.fixturenames:
        metafunc.parametrize("system", [metafunc.config.getoption("--system")])
