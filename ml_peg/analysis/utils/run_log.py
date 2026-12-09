"""Read how each model's calculations went, for analysis to report."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from warnings import warn

import pytest

from ml_peg.calcs.utils.run_log import describe_run, read_cases

if TYPE_CHECKING:
    from collections.abc import Iterable

# Results from these runs are partial, so cannot be scored
UNUSABLE_STATES = ("failed", "incomplete")


def has_outputs(calc_path: Path | str, model: str) -> bool:
    """
    Check whether a model has anything worth reading for a benchmark.

    Files are the evidence, not the run log, so results from before logging are
    still read, and a model killed before writing anything is still skipped.

    Parameters
    ----------
    calc_path
        Output directory of the benchmark's calculations.
    model
        Name of the model.

    Returns
    -------
    bool
        Whether the model left any outputs behind.
    """
    model_path = Path(calc_path) / model
    return model_path.is_dir() and any(model_path.iterdir())


def completed_models(
    calc_path: Path | str,
    models: Iterable[str],
    models_file: Path | str | None = None,
) -> list[str]:
    """
    Get the models whose calculations finished, so are worth analysing.

    A model that failed or was interrupted cannot have a valid score, and the app
    reports its state instead, so it is left out rather than scored from partial
    results. Results from before logging have no state, so are judged by whether
    they left any outputs.

    Parameters
    ----------
    calc_path
        Output directory of the benchmark's calculations.
    models
        Models the analysis covers.
    models_file
        Path to model definitions YAML file to judge staleness against. Default is
        `None`, using models.yml.

    Returns
    -------
    list[str]
        Models with results to read.
    """
    states = model_run_states(calc_path, models, models_file)
    return [
        model
        for model in models
        if states[model]["state"] not in UNUSABLE_STATES
        and has_outputs(calc_path, model)
    ]


def reference_path(
    calc_path: Path | str, model: str = "mock", models_file: Path | str | None = None
) -> Path:
    """
    Get the outputs that reference values should be read from.

    The mock calculation computes every structure, so its outputs hold the
    complete set of references. Reading them from whichever model happens to be
    complete instead leaves an analysis silently without references when none is.

    Parameters
    ----------
    calc_path
        Output directory of the benchmark's calculations.
    model
        Model whose outputs hold the references. Default is "mock".
    models_file
        Path to model definitions YAML file to judge staleness against. Default is
        `None`, using models.yml.

    Returns
    -------
    Path
        Directory holding the reference outputs.
    """
    path = Path(calc_path) / model
    if not has_outputs(calc_path, model):
        # Skipped rather than scored, as with the structure info the analysis
        # reads from the same calculation
        pytest.skip(
            f"{path} does not exist. Please run {model} calculation.",
            allow_module_level=True,
        )

    state, note = describe_run(read_cases(calc_path, model), models_file)
    if state not in ("completed", "not run"):
        warn(
            f"References are read from {model}, whose calculations are {state}"
            f"{f' ({note})' if note else ''}, so some may be missing.",
            stacklevel=2,
        )
    return path


def model_run_states(
    calc_path: Path | str,
    models: Iterable[str],
    models_file: Path | str | None = None,
) -> dict[str, dict[str, str]]:
    """
    Describe how each model's calculations for a benchmark went.

    Lets analysis distinguish a model that was never run from one that ran and
    failed, which otherwise both produce no results.

    Parameters
    ----------
    calc_path
        Output directory of the benchmark's calculations, containing one
        directory per model.
    models
        Models to describe.
    models_file
        Path to model definitions YAML file to judge staleness against. Default is
        `None`, using models.yml.

    Returns
    -------
    dict[str, dict[str, str]]
        State of each model, and a note explaining it, keyed by model name.
    """
    calc_path = Path(calc_path)
    states = {}
    for model in models:
        state, note = describe_run(read_cases(calc_path, model), models_file)
        states[model] = {"state": state, "note": note}
    return states
