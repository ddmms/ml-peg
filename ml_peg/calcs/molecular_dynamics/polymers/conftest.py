"""Pytest CLI options for the polymers benchmark."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """
    Register the polymer-benchmark CLI options.

    Note that ``--models`` (used to restrict to a subset of MLIPs from
    ``models.yml``) is registered by the root ``conftest.py``, not here.

    Parameters
    ----------
    parser
        Pytest argument parser injected by the framework.
    """
    parser.addoption("--poly-id", action="store", default="PS", type=str)
    parser.addoption("--time-prefactor", action="store", default=1.0, type=float)


@pytest.fixture
def time_prefactor(request: pytest.FixtureRequest) -> float:
    """
    Return the ``--time-prefactor`` value (multiplier on all stage durations).

    Parameters
    ----------
    request
        Pytest fixture request injected by the test suite.

    Returns
    -------
    float
        The value passed to ``--time-prefactor`` on the command line.
    """
    return float(request.config.getoption("--time-prefactor"))


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """
    Parametrise over the polymer requested, so each is logged separately.

    Read as a fixture, the polymer would not reach the run log, and every
    polymer would be recorded as the same calculation. ``--time-prefactor``
    stays a fixture, as it tunes how long the calculation runs rather than
    selecting which calculation runs, and has no set of valid values to
    enumerate.

    Parameters
    ----------
    metafunc
        Test being collected.
    """
    if "poly_id" in metafunc.fixturenames:
        metafunc.parametrize("poly_id", [metafunc.config.getoption("--poly-id")])
