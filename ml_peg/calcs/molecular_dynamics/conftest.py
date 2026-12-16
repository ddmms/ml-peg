"""Shared options and fixtures for the molecular_dynamics tests."""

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
    parser.addoption("--cas", action="store", default=None, type=str)
    parser.addoption("--list-cas", action="store_true", default=False)


def pytest_generate_tests(metafunc):
    """
    Parametrise calculations over the requested CAS selection.

    This ensures that different CAS selections are recorded separately
    in the run log and handled correctly by --skip-completed.

    Parameters
    ----------
    metafunc
        Test function being collected.
    """
    if "cas" in metafunc.fixturenames:
        metafunc.parametrize(
            "cas",
            [metafunc.config.getoption("--cas")],
            indirect=True,
        )


@pytest.fixture
def cas(request):
    """
    Get cas argument.

    Parameters
    ----------
    request
        Request.

    Returns
    -------
    option

        Requested command line argument.
    """
    return request.config.getoption("--cas")


@pytest.fixture
def list_cas(request) -> bool:
    """
    Get the list-cas flag.

    Parameters
    ----------
    request
        Request.

    Returns
    -------
    option
        Requested command line argument.
    """
    return request.config.getoption("--list-cas")


@pytest.fixture
def precomputed(request) -> bool:
    """
    Get precomputed flag.

    Parameters
    ----------
    request
        Request.

    Returns
    -------
    option
        Requested command line argument.
    """
    return request.config.getoption("--precomputed")
