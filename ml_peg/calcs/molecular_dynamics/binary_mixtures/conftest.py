"""Command line options for the binary mixtures benchmark."""

from __future__ import annotations

import pytest


def pytest_addoption(parser):
    """
    Add pytest options.

    Parameters
    ----------
    parser
        Parser to use.
    """
    parser.addoption("--box-id", action="store", default=0, type=int)
    # None: the protocol length set in calc_binary_mixtures.py
    parser.addoption("--run-ps", action="store", default=None, type=float)
    # Run models whose pre-computed runs are already on S3
    parser.addoption("--recompute", action="store_true", default=False)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """
    Parametrise over the box requested, so each is logged separately.

    Read as a fixture, the box would not reach the run log, and every box would be
    recorded as the same calculation.

    Parameters
    ----------
    metafunc
        Test being collected.
    """
    if "box_id" in metafunc.fixturenames:
        metafunc.parametrize("box_id", [metafunc.config.getoption("--box-id")])


@pytest.fixture
def run_ps(request):
    """
    Get the total NPT length (equilibration plus production) in ps.

    Parameters
    ----------
    request
        Request.

    Returns
    -------
    float | None
        Run length in ps, or ``None`` for the benchmark protocol.
    """
    return request.config.getoption("--run-ps")


@pytest.fixture
def recompute(request):
    """
    Get whether to rerun models whose runs are already on S3.

    Parameters
    ----------
    request
        Request.

    Returns
    -------
    bool
        Whether to run the box regardless of the runs on S3.
    """
    return request.config.getoption("--recompute")
