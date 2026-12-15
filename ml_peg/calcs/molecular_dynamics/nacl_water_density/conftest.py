"""Select NaCl inputs and configure density calculations."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml_peg import models
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models.get_models import get_model_names

NACL_PAIRS = (4, 8, 12, 16, 20)


def pytest_addoption(parser: pytest.Parser) -> None:
    """
    Register NaCl density calculation options.

    Parameters
    ----------
    parser
        Pytest command-line parser.
    """
    group = parser.getgroup("nacl-water-density")
    group.addoption("--nacl-input-dir", default=None)
    group.addoption("--nacl-steps", type=int, default=1_000_000)
    group.addoption("--nacl-log-interval", type=int, default=100)
    group.addoption("--nacl-device", choices=("cpu", "cuda"), default="cuda")
    group.addoption("--nacl-precision", choices=("low", "high"), default="low")
    group.addoption("--nacl-seed", type=int, default=12345)
    group.addoption("--nacl-output-tag", default=None)
    group.addoption("--nacl-walltime-hours", type=float, default=None)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """
    Collect one calculation per input structure and selected model.

    Parameters
    ----------
    metafunc
        Calculation function and pytest configuration.
    """
    if "model_name" in metafunc.fixturenames:
        names = get_model_names(models.current_models)
        metafunc.parametrize("model_name", names, scope="module")


@pytest.fixture(scope="module", params=NACL_PAIRS, ids=lambda pairs: f"conc-{pairs}")
def input_path(request: pytest.FixtureRequest) -> Path:
    """
    Locate a required starting structure at runtime.

    Parameters
    ----------
    request
        Concentration parameter and optional local input-directory override.

    Returns
    -------
    Path
        Pre-equilibrated extxyz for one of the five benchmark concentrations.
    """
    local_dir = request.config.getoption("--nacl-input-dir")
    input_dir = (
        Path(local_dir).resolve()
        if local_dir
        else download_s3_data(
            filename="nacl_water_density_v1.zip",
            key="inputs/molecular_dynamics/nacl_water_density/nacl_water_density_v1.zip",
        )
        / "nacl_water_density/equilibrated_structures_xyz"
    )
    return input_dir / f"conc-{request.param}.extxyz"


@pytest.fixture(scope="module")
def output_tag(request: pytest.FixtureRequest) -> str:
    """
    Choose an independent output directory for this invocation.

    Parameters
    ----------
    request
        Pytest fixture request.

    Returns
    -------
    str
        Run label shared by every concentration.
    """
    from datetime import datetime, timezone
    import re

    tag = request.config.getoption("--nacl-output-tag")
    if tag is None:
        tag = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise pytest.UsageError("Output tag must contain letters, digits, - or _")
    return tag
