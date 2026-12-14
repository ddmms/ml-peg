"""Read how each model's calculations went, for analysis to report."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from ml_peg.calcs.utils.run_log import (
    RUN_LOG_DIR,
    benchmark_id,
    describe_run,
    has_outputs,
    read_cases,
    result_files,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

# Results from these runs are partial, so cannot be scored
UNUSABLE_STATES = ("failed", "incomplete")


def completed_models(
    calc_path: Path | str,
    models: Iterable[str],
    models_file: Path | str | None = None,
    log_path: Path | str | None = None,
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
    log_path
        Directory holding the models' run logs, if not `calc_path`, as for results
        grouped into subdirectories by a single calculation. Default is `None`.

    Returns
    -------
    list[str]
        Models with results to read.
    """
    log_path = calc_path if log_path is None else log_path
    states = model_run_states(log_path, models, models_file)
    return [
        model
        for model in models
        if states[model]["state"] not in UNUSABLE_STATES
        and has_outputs(calc_path, model)
    ]


def result_dirs(model_path: Path | str) -> list[Path]:
    """
    Get the directories a model's results are grouped into.

    The run log is written as a directory alongside the results, so must be left
    out by any analysis reading a model's output directories, as must hidden
    directories, such as those an operating system leaves behind.

    Parameters
    ----------
    model_path
        Directory holding the model's outputs.

    Returns
    -------
    list[Path]
        Sorted paths of the result directories.
    """
    model_path = Path(model_path)
    if not model_path.is_dir():
        return []

    return sorted(
        path
        for path in model_path.iterdir()
        if path.is_dir() and path.name != RUN_LOG_DIR and not path.name.startswith(".")
    )


def models_without_references(
    calc_path: Path | str, model: str, models_file: Path | str | None = None
) -> list[str]:
    """
    Find models holding results that the reference outputs have no entry for.

    A model cannot have computed a structure the references do not cover, so this
    means the reference calculation is missing outputs, whatever its run log says.
    Models whose results are failed, incomplete or stale are not compared.
    Comparing the files themselves catches this for results logged before logging
    existed, and for results deleted since they were logged.

    Parameters
    ----------
    calc_path
        Output directory of the benchmark's calculations.
    model
        Model whose outputs hold the references.
    models_file
        Path to model definitions YAML file. Default is `None`, using models.yml.

    Returns
    -------
    list[str]
        Names of models with results the references do not cover.
    """
    from ml_peg.models.get_models import get_model_names

    calc_path = Path(calc_path)
    reference = result_files(calc_path / model)

    # Only defined models are compared, as a benchmark may keep directories of
    # its own alongside them, holding files no model was ever meant to produce
    return [
        name
        for name in get_model_names(None, models_file)
        if name != model
        and result_files(calc_path / name) - reference
        # Results from an older protocol may cover structures since dropped
        and model_state(calc_path, name, models_file)[0]
        not in (*UNUSABLE_STATES, "stale")
    ]


def reference_path(
    calc_path: Path | str, model: str = "mock", models_file: Path | str | None = None
) -> Path:
    """
    Get the outputs that reference values should be read from.

    The mock calculation computes every structure, so its outputs hold the
    complete set of references. Reading them from whichever model happens to be
    complete instead leaves an analysis silently without references when none is.

    An incomplete reference set is skipped rather than scored. Metrics are
    computed over whichever structures the references cover, so a reference
    calculation that wrote only some of them would score every model over that
    subset, reporting a plausible value rather than an obviously missing one.

    The reference calculation's own log decides this: one that did not complete,
    or whose results no longer reflect the current definition, is not read, even
    when every model is missing the same structures and so nothing looks amiss.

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

    # The log is trusted to say whether the references are complete, rather than
    # the analysis counting structures it has no independent way to know
    state, note = model_state(calc_path, model, models_file)
    if state not in ("completed", "unlogged"):
        pytest.skip(
            f"References are read from {model}, whose calculations are {state}"
            f"{f' ({note})' if note else ''}, so every model would be scored over "
            f"only the structures it managed to write. "
            f"Please re-run {model} calculation.",
            allow_module_level=True,
        )

    # Checked against the files rather than the log, as results logged before
    # logging existed, or deleted since, leave the log agreeing with nothing
    if incomplete := models_without_references(calc_path, model, models_file):
        pytest.skip(
            f"References in {path} are missing results that "
            f"{', '.join(incomplete)} produced, so every model would be scored "
            f"over only the structures {model} covers. "
            f"Please re-run {model} calculation.",
            allow_module_level=True,
        )
    return path


def logged_configs(
    calc_path: Path | str, models: Iterable[str], log_path: Path | str | None = None
) -> dict[str, dict]:
    """
    Get the configuration each model's results were actually produced with.

    The app reports a model's settings alongside its results, so the definition
    recorded when the calculation ran is what it should show, rather than the
    current one, which may since have been edited.

    Where a model's cases were logged under more than one configuration, the most
    recent is reported, as the others no longer describe all of the results.

    Parameters
    ----------
    calc_path
        Output directory of the benchmark's calculations.
    models
        Models the analysis covers.
    log_path
        Directory holding the models' run logs, if not `calc_path`. Default is
        `None`.

    Returns
    -------
    dict[str, dict]
        Logged configuration of each model, leaving out models whose runs
        recorded none, such as those run before configurations were recorded.
    """
    log_path = calc_path if log_path is None else log_path

    configs = {}
    for model in models:
        latest = None
        for run in read_cases(log_path, model).values():
            config = (run.get("model_config") or {}).get("config")
            started = run.get("started") or ""
            if config and (latest is None or started >= latest[0]):
                latest = (started, config)
        if latest is not None:
            configs[model] = latest[1]
    return configs


def model_state(
    calc_path: Path | str, model: str, models_file: Path | str | None = None
) -> tuple[str, str]:
    """
    Describe how one model's calculations for a benchmark went.

    Parameters
    ----------
    calc_path
        Output directory of the benchmark's calculations.
    model
        Name of the model.
    models_file
        Path to model definitions YAML file to judge staleness against. Default is
        `None`, using the file each run recorded.

    Returns
    -------
    tuple[str, str]
        State to report, and a note explaining it.
    """
    calc_path = Path(calc_path)
    return describe_run(
        read_cases(calc_path, model),
        models_file,
        has_outputs(calc_path, model),
        benchmark_id(calc_path.parent),
    )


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
        state, note = model_state(calc_path, model, models_file)
        states[model] = {"state": state, "note": note}
    return states
