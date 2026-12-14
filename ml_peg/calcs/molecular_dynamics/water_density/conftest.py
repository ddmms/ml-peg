"""Obtain the system_id input argument."""

from __future__ import annotations

import pytest


def pytest_addoption(parser):
    """
    Add pytest option.

    Parameters
    ----------
    parser
        Parser to use.
    """
    parser.addoption("--temperature-idx", action="store", default=0, type=int)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """
    Parametrise over the selection requested, so each is logged separately.

    Read as a fixture, the selection would not reach the run log, and every
    selection would be recorded as the same calculation.

    Parameters
    ----------
    metafunc
        Test being collected.
    """
    if "temperature_idx" in metafunc.fixturenames:
        metafunc.parametrize(
            "temperature_idx", [metafunc.config.getoption("--temperature-idx")]
        )
