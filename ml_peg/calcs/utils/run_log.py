"""Record when calculations ran, and whether they completed."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from functools import cache, lru_cache
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, packages_distributions, version
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
from typing import Any, Literal
from uuid import uuid4
import warnings

from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import d3_backend

#: Version of the run log format, to allow analysis to reject logs it cannot read.
SCHEMA_VERSION = 1

#: Name of the directory, within each model's output directory, holding one log
#: file per case. Each case writes only its own file, so jobs running different
#: cases of the same model at once cannot overwrite each other's records, on any
#: filesystem, without relying on file locks.
RUN_LOG_DIR = "run_log"

#: Key used for a benchmark that runs a model only once, so has no parameters to
#: distinguish its cases by.
DEFAULT_CASE = "default"

#: States a case is reported in, worst first, so that a model running many cases is
#: reported by the worst of them rather than by whichever finished last.
CASE_STATES = ("failed", "incomplete", "stale", "skipped", "completed")

#: Status of a calculation. A log left as "running" indicates the process died
#: without ever reaching `end_run`, such as a scheduler timeout or an OOM kill.
Status = Literal["running", "completed", "failed", "skipped"]

#: Maximum number of distinct warnings recorded per run, and maximum length of each
#: warning message, to keep logs readable when a benchmark warns per structure.
MAX_UNIQUE_WARNINGS = 20
MAX_WARNING_CHARS = 300

#: Maximum length of a recorded error message and traceback.
MAX_ERROR_CHARS = 500
MAX_TRACEBACK_CHARS = 4000

#: Packages whose installed versions affect results for every model.
CORE_PACKAGES = ("ase", "numpy", "torch")

#: Environment variable disabling run logging. Set by the ``--no-run-log`` option,
#: as benchmarks built on mlipx are run by dvc in a subprocess, which no pytest
#: option can reach.
DISABLE_ENV_VAR = "ML_PEG_NO_RUN_LOG"

# Protocol version of results from before logging, when every benchmark was at 1
UNLOGGED_VERSION = 1

# Model definition fields that do not change results, so are not hashed.
# `performance_kwargs` names kwargs that are themselves not hashed, so changing
# the declaration only changes how the rest is judged
METADATA_FIELDS = frozenset(
    (
        "level_of_theory",
        "datasets",
        "additional_supported_elements",
        "device",
        "backend",
        "performance_kwargs",
    )
)

# Longest value shown when reporting a field that changed, as reasons are read in
# the app's tooltips
MAX_VALUE_CHARS = 40

# Default object repr, which changes every run
MEMORY_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")

#: Name of the constant each calculation declares its protocol version with.
CALC_VERSION_NAME = "CALC_VERSION"


def logging_disabled() -> bool:
    """
    Check whether run logging has been turned off.

    Returns
    -------
    bool
        Whether `DISABLE_ENV_VAR` is set to anything but "0" or the empty string.
    """
    return os.environ.get(DISABLE_ENV_VAR, "") not in ("", "0")


def benchmark_id(path: Path) -> str | None:
    """
    Get the "category/test" identifier for a calculation script or directory.

    Parameters
    ----------
    path
        Path to a ``calc_*.py`` script, or to the benchmark directory containing it.

    Returns
    -------
    str | None
        Identifier of the benchmark, or `None` if `path` is not a benchmark.
    """
    directory = path.parent if path.suffix == ".py" else path
    if not directory.is_relative_to(CALCS_ROOT):
        return None
    parts = directory.relative_to(CALCS_ROOT).parts
    if len(parts) != 2:
        return None
    return "/".join(parts)


def calc_script(path: Path) -> Path | None:
    """
    Get the script a benchmark's calculations are defined in.

    Parameters
    ----------
    path
        Path to a ``calc_*.py`` script, or to the benchmark directory containing it.

    Returns
    -------
    Path | None
        Path to the script, or `None` if `path` is not a benchmark.
    """
    if benchmark_id(path) is None:
        return None
    return path if path.suffix == ".py" else path / f"calc_{path.name}.py"


@cache
def calc_protocol(script: Path) -> dict[str, Any]:
    """
    Describe the calculation protocol a benchmark currently defines.

    Read from the source rather than imported, as importing a benchmark loads
    every model it is parametrised over.

    Parameters
    ----------
    script
        Path to the benchmark's ``calc_*.py`` script.

    Returns
    -------
    dict[str, Any]
        Declared protocol version, and a digest of the script declaring it. The
        version is `None` where the script declares none, or cannot be read.
    """
    import ast

    try:
        source = script.read_bytes()
    except OSError:
        return {"version": None, "script_sha256": None}

    protocol: dict[str, Any] = {
        "version": None,
        "script_sha256": sha256(source).hexdigest(),
    }
    try:
        module = ast.parse(source)
    except SyntaxError:
        return protocol

    # Only module level assignments are read, keeping the version static
    for node in module.body:
        targets = getattr(node, "targets", [getattr(node, "target", None)])
        for target in targets:
            if isinstance(target, ast.Name) and target.id == CALC_VERSION_NAME:
                try:
                    protocol["version"] = ast.literal_eval(node.value)
                except ValueError:
                    protocol["version"] = None
    return protocol


def _timestamp() -> str:
    """
    Get the current time as a UTC timestamp.

    Returns
    -------
    str
        Current time, in ISO 8601 format.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run_git(*args: str) -> str | None:
    """
    Run a git command in the repository containing ml_peg.

    Run without taking git's optional locks, as `git status` would otherwise take
    the index lock to write back a refreshed index. Every logged run would then
    contend with the user's own git commands, and with the other jobs of a sweep,
    for a repository the logging only reads.

    Parameters
    ----------
    *args
        Arguments passed to git.

    Returns
    -------
    str | None
        Stripped standard output, or `None` if git failed or is unavailable.
    """
    try:
        result = subprocess.run(
            ("git", "--no-optional-locks", *args),
            cwd=CALCS_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _package_version(name: str) -> str | None:
    """
    Get the installed version of a package without importing it.

    Parameters
    ----------
    name
        Name of the package.

    Returns
    -------
    str | None
        Installed version, or `None` if the package is not installed.
    """
    try:
        return version(name)
    except PackageNotFoundError:
        return None


@lru_cache(maxsize=1)
def _static_environment() -> dict[str, Any]:
    """
    Describe the code and environment the calculations are running from.

    Cached, as nothing recorded here can change within a single process.

    Returns
    -------
    dict[str, Any]
        Versions, source revision and host identifying the run.
    """
    from ml_peg import __version__

    commit = _run_git("rev-parse", "HEAD")
    # uv.lock pins the resolved environment, but a run may not have been synced from
    # it, so the installed versions below are recorded as well
    lock = CALCS_ROOT.parent.parent / "uv.lock"

    return {
        "ml_peg_version": __version__,
        "git_commit": commit,
        # Tracked changes only: benchmarks write their results into the working
        # tree, so counting untracked files would report every run as dirty,
        # including because of its own outputs
        "git_dirty": (
            bool(_run_git("status", "--porcelain", "--untracked-files=no"))
            if commit
            else None
        ),
        "uv_lock_sha256": _file_digest(lock),
        "python_version": platform.python_version(),
        "packages": {
            name: _package_version(name)
            for name in CORE_PACKAGES
            if _package_version(name)
        },
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }


def _file_digest(path: Path) -> str | None:
    """
    Get the SHA256 digest of a file.

    Parameters
    ----------
    path
        Path to the file to hash.

    Returns
    -------
    str | None
        Hex digest, or `None` if the file does not exist.
    """
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _device() -> str | None:
    """
    Get the accelerator in use, if torch has been loaded and sees one.

    Returns
    -------
    str | None
        Name of the CUDA device, or `None` if torch is unused or on CPU.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(torch.cuda.current_device())
    except Exception:
        return None
    return None


@lru_cache(maxsize=1)
def _distributions() -> dict[str, list[str]]:
    """
    Map each importable top-level module to the distributions providing it.

    Cached, as it scans every installed distribution.

    Returns
    -------
    dict[str, list[str]]
        Distribution names, keyed by top-level import name.
    """
    return packages_distributions()


def _module_version(module: str) -> str | None:
    """
    Get the installed version of the distribution providing a module.

    Parameters
    ----------
    module
        Dotted path of the module a model is loaded from.

    Returns
    -------
    str | None
        Installed version, or `None` if the module is not provided by an installed
        distribution.
    """
    top_level = module.split(".")[0]
    if not top_level:
        return None
    # Import names often differ from distribution names, such as mace and mace-torch
    for distribution in _distributions().get(top_level, (top_level,)):
        if installed := _package_version(distribution):
            return installed
    return None


def model_config(
    model_name: str, models_file: Path | str | None = None
) -> dict[str, Any]:
    """
    Describe the configuration a model was loaded from.

    Parameters
    ----------
    model_name
        Name of the model, as defined in the models file.
    models_file
        Path to model definitions YAML file. Default is `None`, using models.yml.

    Returns
    -------
    dict[str, Any]
        Model source, its configuration, and a digest of the part of that
        configuration determining its results, used by analysis to detect results
        produced by a since-changed model definition. The configuration is
        recorded whole, so that a setting which does not change results, such as
        the device, can still be checked.
    """
    from ml_peg.models.get_models import _load_models_yaml, default_models_file

    try:
        config = _load_models_yaml(models_file).get(model_name)
    except (OSError, ValueError):
        config = None

    if config is None:
        return {"name": model_name, "config": None, "config_sha256": None}

    module = str(config.get("module", ""))
    return {
        "name": model_name,
        "models_file": str(models_file if models_file else default_models_file()),
        "module": config.get("module"),
        "module_version": _module_version(module),
        "config": deepcopy(config),
        "config_sha256": config_digest(config),
    }


def results_config(
    config: dict[str, Any], performance: Iterable[str] | None = None
) -> dict[str, Any]:
    """
    Get the part of a model's configuration that determines its results.

    Fields in `METADATA_FIELDS`, and any kwarg the model names in its
    `performance_kwargs`, are left out: they select how a result is computed, such
    as the device or an accelerated kernel, rather than what is computed.

    Parameters
    ----------
    config
        Model configuration, as defined in the models file.
    performance
        Kwargs to treat as performance settings, rather than those `config` itself
        names. Default is `None`, using the configuration's own.

    Returns
    -------
    dict[str, Any]
        Configuration fields that change results.
    """
    performance = set(
        config.get("performance_kwargs") or () if performance is None else performance
    )
    relevant = {
        key: value for key, value in config.items() if key not in METADATA_FIELDS
    }
    if performance and isinstance(kwargs := relevant.get("kwargs"), dict):
        relevant["kwargs"] = {
            key: value for key, value in kwargs.items() if key not in performance
        }
    return relevant


def config_digest(config: dict[str, Any]) -> str:
    """
    Digest the part of a model's configuration that determines its results.

    Parameters
    ----------
    config
        Model configuration, as defined in the models file.

    Returns
    -------
    str
        Digest of the configuration fields that change results.
    """
    return _digest(results_config(config))


def _digest(data: Any) -> str:
    """
    Digest configuration fields, however they were loaded.

    Hashed rather than compared directly, so that a value read back from a log
    matches the same value read from YAML, which may not be the same type.

    Parameters
    ----------
    data
        Configuration fields to digest.

    Returns
    -------
    str
        Digest of the fields.
    """
    return sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


def changed_fields(
    logged: dict[str, Any], current: dict[str, Any], prefix: str = ""
) -> list[str]:
    """
    Describe how two model configurations differ.

    Parameters
    ----------
    logged
        Configuration a run recorded.
    current
        Configuration the model is now defined by.
    prefix
        Dotted path of the mapping being compared, for nested fields. Default is
        `""`, comparing the configurations themselves.

    Returns
    -------
    list[str]
        One description per field that differs, naming the old and new values.
    """
    changed = []
    for key in sorted(set(logged) | set(current)):
        before, after = logged.get(key), current.get(key)
        if before == after:
            continue
        name = f"{prefix}{key}"
        # Reported per kwarg, rather than as the whole mapping, so that the field
        # responsible is readable
        if isinstance(before, dict) and isinstance(after, dict):
            changed.extend(changed_fields(before, after, f"{name}."))
        else:
            changed.append(f"{name}: {_short(before)} -> {_short(after)}")
    return changed


def _short(value: Any) -> str:
    """
    Describe a configuration value briefly enough to read in a tooltip.

    Parameters
    ----------
    value
        Value to describe.

    Returns
    -------
    str
        Value as text, elided if long.
    """
    text = json.dumps(value, default=str)
    return text if len(text) <= MAX_VALUE_CHARS else f"{text[:MAX_VALUE_CHARS]}..."


def summarise_warnings(counts: Counter[tuple[str, str]]) -> dict[str, Any]:
    """
    Summarise the warnings emitted by a run.

    Benchmarks catch per-structure failures and warn rather than raising, so the
    warnings are often the only record that part of a run did not succeed.

    Parameters
    ----------
    counts
        Number of times each (category, message) pair was emitted.

    Returns
    -------
    dict[str, Any]
        Total and per-message warning counts, truncated to the most common messages.
    """
    most_common = counts.most_common(MAX_UNIQUE_WARNINGS)
    return {
        "total": sum(counts.values()),
        "n_unique": len(counts),
        "truncated": len(counts) > len(most_common),
        "messages": [
            {"category": category, "message": message, "count": count}
            for (category, message), count in most_common
        ],
    }


def format_warning(category: str, message: str) -> tuple[str, str]:
    """
    Normalise a warning for counting.

    Parameters
    ----------
    category
        Name of the warning category.
    message
        Warning message.

    Returns
    -------
    tuple[str, str]
        Category and truncated message, suitable as a counter key.
    """
    text = " ".join(str(message).split())
    if len(text) > MAX_WARNING_CHARS:
        text = f"{text[:MAX_WARNING_CHARS]}..."
    return category, text


def format_error(
    exc_type: str, message: str, traceback: str | None = None
) -> dict[str, str]:
    """
    Describe an exception that ended a run.

    Parameters
    ----------
    exc_type
        Name of the exception class.
    message
        Exception message.
    traceback
        Formatted traceback. Default is `None`.

    Returns
    -------
    dict[str, str]
        Truncated description of the error.
    """
    error = {"type": exc_type, "message": str(message)[:MAX_ERROR_CHARS]}
    if traceback:
        error["traceback"] = traceback[-MAX_TRACEBACK_CHARS:]
    return error


def log_path(out_path: Path | str, model_name: str) -> Path:
    """
    Get the directory holding a model's run logs.

    Parameters
    ----------
    out_path
        Output directory of the benchmark, containing one directory per model.
    model_name
        Name of the model.

    Returns
    -------
    Path
        Directory holding one log file per case the model has run.
    """
    return Path(out_path) / model_name / RUN_LOG_DIR


def case_path(out_path: Path | str, model_name: str, case: str) -> Path:
    """
    Get the path to the log file of one case.

    Case keys hold characters unsafe in filenames, such as brackets and
    parameter values, so the file is named by a digest of the key, and the key
    itself is stored inside.

    Parameters
    ----------
    out_path
        Output directory of the benchmark, containing one directory per model.
    model_name
        Name of the model.
    case
        Key of the case, from `case_id`.

    Returns
    -------
    Path
        Path to the case's log file.
    """
    digest = sha256(case.encode()).hexdigest()[:16]
    return log_path(out_path, model_name) / f"{digest}.json"


def case_id(case: str | None = None, params: dict[str, Any] | None = None) -> str:
    """
    Get the key a run is logged under.

    Parameters are named rather than positional, and the model is not among them,
    so the key identifies the same calculation however many models were run, and
    whichever order they were defined in.

    Parameters
    ----------
    case
        Identifier of what ran, such as the name of the test function. Default is
        `None`, identifying it by `params` alone.
    params
        Parameters distinguishing this case from others of the same benchmark and
        model. Default is `None`.

    Returns
    -------
    str
        Key identifying the case within its model's log.

    Raises
    ------
    ValueError
        If a parameter's string form includes a memory address, so would differ on
        every run.
    """
    arguments = (
        ",".join(f"{key}={value}" for key, value in sorted(params.items()))
        if params
        else ""
    )
    if MEMORY_ADDRESS.search(arguments):
        raise ValueError(
            f"Parameters {arguments} would be logged under a different key each run. "
            "Parametrise over a name or ID instead of the object itself."
        )
    if case and arguments:
        return f"{case}[{arguments}]"
    return case or arguments or DEFAULT_CASE


def has_outputs(calc_path: Path | str, model: str) -> bool:
    """
    Check whether a model has anything worth reading for a benchmark.

    Files are the evidence, not the run log, so results from before logging are
    still read, and a model killed before writing anything is still skipped. The
    logs are written into the same directory, so are not themselves evidence that
    the calculation produced anything.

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
    return bool(result_files(Path(calc_path) / model))


def result_files(model_path: Path | str) -> set[str]:
    """
    Get the result files a model has written for a benchmark.

    Files are searched for at any depth, as benchmarks may group results into
    subdirectories. The run logs are left out, as the logging writes them either
    way, as are hidden files, such as those an operating system leaves behind.

    Parameters
    ----------
    model_path
        Directory holding the model's outputs.

    Returns
    -------
    set[str]
        Paths of the result files, relative to `model_path`.
    """
    model_path = Path(model_path)
    if not model_path.is_dir():
        return set()

    files = set()
    for path in model_path.rglob("*"):
        parts = path.relative_to(model_path).parts
        if parts[0] == RUN_LOG_DIR or any(part.startswith(".") for part in parts):
            continue
        if path.is_file():
            files.add("/".join(parts))
    return files


def read_cases(out_path: Path | str, model_name: str) -> dict[str, dict[str, Any]]:
    """
    Read the most recent run of each case logged for a model.

    Parameters
    ----------
    out_path
        Output directory of the benchmark, containing one directory per model.
    model_name
        Name of the model.

    Returns
    -------
    dict[str, dict[str, Any]]
        Most recent run of each case, keyed by case, in order of key. Empty if the
        model has never been run.
    """
    cases: dict[str, dict[str, Any]] = {}
    for path in sorted(log_path(out_path, model_name).glob("*.json")):
        if (logged := _read_case(path)) is not None:
            key, run = logged
            cases[key] = run
    return dict(sorted(cases.items()))


def collect_runs(
    category: str = "*",
    test: str = "*",
    models: str | None = None,
    models_file: Path | str | None = None,
) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    """
    Read every case run by each model, for each matching benchmark.

    Benchmarks are often parametrised over more than the model, so each model's
    cases are reported separately rather than reduced to one outcome, which would
    let a later case hide an earlier failure.

    Models that have been run but are no longer defined are included, so results
    left behind by a since-removed model are still visible, and may be selected by
    `models`.

    Parameters
    ----------
    category
        Category of benchmarks to read. Default is `*`, corresponding to all
        categories.
    test
        Benchmark to read. Default is `*`, corresponding to all benchmarks.
    models
        Models to read, in a comma-separated list. Default is `None`, corresponding
        to all defined models.
    models_file
        Path to model definitions YAML file. Default is `None`, using models.yml.

    Returns
    -------
    dict[str, dict[str, dict[str, dict[str, Any]]]]
        Most recent run of each case, keyed by benchmark, model then case. Empty
        where a model has never been run.
    """
    from ml_peg.models.get_models import get_model_names

    # Selection is applied here, rather than by get_model_names, so that a model
    # that has been run but since removed can still be named
    selected = (
        {name.strip() for name in models.split(",")}
        if isinstance(models, str)
        else None
    )
    defined = get_model_names(None, models_file)
    if selected is not None:
        defined = [name for name in defined if name in selected]

    runs: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    matched: set[str] = set(defined)
    for script in sorted(CALCS_ROOT.glob(f"{category}/{test}/calc_*.py")):
        benchmark = benchmark_id(script)
        if benchmark is None:
            continue

        out_path = script.parent / "outputs"
        logged = sorted(
            {path.parents[1].name for path in out_path.glob(f"*/{RUN_LOG_DIR}/*.json")}
        )
        if selected is not None:
            logged = [name for name in logged if name in selected]
        matched.update(logged)

        # Defined models first, so the table reads in the order models are listed
        names = dict.fromkeys((*defined, *logged))
        runs[benchmark] = {name: read_cases(out_path, name) for name in names}

    if selected is not None and (unknown := sorted(selected - matched)):
        warnings.warn(
            f"Model name(s) not defined, and never run: {', '.join(unknown)}",
            stacklevel=2,
        )

    return runs


def summarise_cases(
    cases: dict[str, dict[str, Any]], models_file: Path | str | None = None
) -> tuple[Counter[str], dict[str, Any] | None]:
    """
    Count the state of every case a model ran, worst first.

    Parameters
    ----------
    cases
        Most recent run of each case, keyed by case.
    models_file
        Path to model definitions YAML file to judge staleness against. Default is
        `None`, using models.yml.

    Returns
    -------
    tuple[Counter[str], dict[str, Any] | None]
        Number of cases in each state, and the first case in the worst state, to
        report as the reason the model is in that state.
    """
    states = Counter(case_state(run, models_file) for run in cases.values())

    worst = next((state for state in CASE_STATES if states[state]), None)
    example = next(
        (
            run
            for run in cases.values()
            if case_state(run, models_file) == worst and worst is not None
        ),
        None,
    )
    return states, example


def case_state(run: dict[str, Any], models_file: Path | str | None = None) -> str:
    """
    Get the state of a single case.

    Parameters
    ----------
    run
        Logged run of one case.
    models_file
        Path to model definitions YAML file to judge staleness against. Default is
        `None`, using models.yml.

    Returns
    -------
    str
        State of the case, as one of `CASE_STATES`.
    """
    status = run.get("status")
    if status == "running":
        # Nothing finalised the case, so it was interrupted, unless still running
        return "incomplete"
    if status == "completed" and is_stale(run, models_file):
        return "stale"
    return status if status in CASE_STATES else "failed"


def stale_reasons(
    run: dict[str, Any], models_file: Path | str | None = None
) -> list[str]:
    """
    Check whether anything determining a run's results has since changed.

    Parameters
    ----------
    run
        Logged run to check.
    models_file
        Path to model definitions YAML file to compare against. Default is `None`,
        using the file the run recorded, or models.yml if that no longer exists.

    Returns
    -------
    list[str]
        Why the run no longer reflects the current benchmark, empty if nothing it
        depends on has changed.
    """
    reasons = []

    logged_version = (run.get("protocol") or {}).get("version")
    script = calc_script(CALCS_ROOT / str(run.get("benchmark")))
    current_version = calc_protocol(script)["version"] if script else None
    # A run logged before either version was declared cannot be compared
    if (
        logged_version is not None
        and current_version is not None
        and logged_version != current_version
    ):
        reasons.append(f"protocol v{logged_version} -> v{current_version}")

    logged_model = run.get("model_config") or {}
    logged_digest = logged_model.get("config_sha256")
    recorded_file = logged_model.get("models_file")
    if models_file is None and recorded_file and Path(recorded_file).is_file():
        models_file = recorded_file
    if logged_digest is not None:
        current = model_config(run["model"], models_file)
        logged_config = logged_model.get("config")
        performance = (current["config"] or {}).get("performance_kwargs") or ()
        if current["config_sha256"] is None:
            reasons.append("model no longer defined")
        elif logged_config is None:
            # Logged before configurations were recorded, so only the digest can
            # be compared, and the field responsible cannot be named
            if logged_digest != current["config_sha256"]:
                reasons.append("model definition changed")
        else:
            # Both judged by the current declaration, so that naming a kwarg as
            # performance-only stops it invalidating results logged before that
            logged_relevant = results_config(logged_config, performance)
            current_relevant = results_config(current["config"], performance)
            # Decided by the digest, as it is what the fields amount to. Listing
            # the fields only describes the difference, and cannot tell a key
            # that is absent from one explicitly set to null
            if _digest(logged_relevant) != _digest(current_relevant):
                changed = changed_fields(logged_relevant, current_relevant)
                reasons.append(
                    f"model definition changed ({'; '.join(changed)})"
                    if changed
                    else "model definition changed"
                )

    return reasons


def is_stale(run: dict[str, Any], models_file: Path | str | None = None) -> bool:
    """
    Check whether a run's results no longer reflect the current benchmark.

    Parameters
    ----------
    run
        Logged run to check.
    models_file
        Path to model definitions YAML file to compare against. Default is `None`,
        using models.yml.

    Returns
    -------
    bool
        Whether the protocol or the model definition have since changed.
    """
    return bool(stale_reasons(run, models_file))


def format_timestamp(timestamp: str | None) -> str:
    """
    Format a logged timestamp for display.

    Parameters
    ----------
    timestamp
        Timestamp in ISO 8601 format, or `None` if it was not recorded.

    Returns
    -------
    str
        Date and time, to the minute.
    """
    if not timestamp:
        return "-"
    try:
        return datetime.fromisoformat(timestamp).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return timestamp


def describe_run(
    cases: dict[str, dict] | None,
    models_file: Path | str | None = None,
    has_results: bool = False,
    benchmark: str | None = None,
) -> tuple[str, str]:
    """
    Describe the state of every case a model ran, and why it is in that state.

    A benchmark is often parametrised over more than the model, so a model is
    reported by the worst of its cases. Reporting only the last would let a case
    that succeeded hide one that failed.

    Parameters
    ----------
    cases
        Most recent run of each case, keyed by case. Empty or `None` if the
        calculation has never been run.
    models_file
        Path to model definitions YAML file to judge staleness against. Default is
        `None`, using models.yml.
    has_results
        Whether the model has results, telling results from before logging apart
        from a model never run. Default is `False`.
    benchmark
        Identifier of the benchmark, to judge results from before logging against
        its protocol version. Default is `None`.

    Returns
    -------
    tuple[str, str]
        State to report, and a note explaining it.
    """
    if not cases:
        if not has_results:
            return "not run", ""
        script = calc_script(CALCS_ROOT / benchmark) if benchmark else None
        version = calc_protocol(script)["version"] if script else None
        if isinstance(version, int) and version > UNLOGGED_VERSION:
            return "stale", (
                f"results predate logging, protocol v{UNLOGGED_VERSION} -> v{version}"
            )
        return "unlogged", "results predate logging"

    states, example = summarise_cases(cases, models_file)
    state = worst_state(states)
    return state, state_note(state, states, example, models_file)


def worst_state(states: Counter[str]) -> str:
    """
    Get the state a model is reported in, given the state of each of its cases.

    Parameters
    ----------
    states
        Number of cases in each state.

    Returns
    -------
    str
        Worst state any of the model's cases is in.
    """
    return next(state for state in CASE_STATES if states[state])


def state_note(
    state: str,
    states: Counter[str],
    example: dict | None,
    models_file: Path | str | None = None,
) -> str:
    """
    Explain why a model is in the state it is.

    Parameters
    ----------
    state
        State the model is reported in.
    states
        Number of cases in each state.
    example
        A case in that state, to report the reason from.
    models_file
        Path to model definitions YAML file to judge staleness against. Default is
        `None`, using models.yml.

    Returns
    -------
    str
        Note explaining the state, naming how many cases are in it if not all are.
    """
    total = sum(states.values())
    count = states[state]
    # Only worth saying when the model did not run as one case, or not all agree
    prefix = f"{count}/{total} cases, " if total > 1 and count < total else ""

    if state == "failed" and example:
        error = example.get("error") or {}
        message = " ".join(str(error.get("message", "")).split())
        return f"{prefix}{error.get('type', 'error')}: {message[:60]}"
    if state == "incomplete" and example:
        return f"{prefix}started {format_timestamp(example.get('started'))}"
    if state == "stale" and example:
        return f"{prefix}{', '.join(stale_reasons(example, models_file))}"
    return prefix.rstrip(", ")


def _read_case(path: Path) -> tuple[str, dict[str, Any]] | None:
    """
    Read the log of one case.

    Parameters
    ----------
    path
        Path to the case's log file.

    Returns
    -------
    tuple[str, dict[str, Any]] | None
        Key of the case and its most recent run, or `None` if the file is
        missing, unreadable, or written in a newer schema.
    """
    try:
        log = json.loads(path.read_text(encoding="utf8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(log, dict):
        return None

    # Written by a newer ml_peg, so its cases may not mean what is expected here
    schema = log.get("schema_version", SCHEMA_VERSION)
    if isinstance(schema, int) and schema > SCHEMA_VERSION:
        warnings.warn(
            f"Ignoring {path}, written in run log schema v{schema}, newer than the "
            f"v{SCHEMA_VERSION} this version of ml_peg reads",
            stacklevel=2,
        )
        return None

    key, run = log.get("case"), log.get("run")
    if not isinstance(key, str) or not isinstance(run, dict):
        return None
    return key, run


def _write_case(path: Path, case: str, run: dict[str, Any]) -> None:
    """
    Write the log of one case, replacing it atomically.

    A partially written log would be unreadable by analysis, so the replacement is
    staged in the same directory and moved into place.

    Parameters
    ----------
    path
        Path to the case's log file.
    case
        Key of the case.
    run
        Most recent run of the case.

    Warns
    -----
    UserWarning
        If the log cannot be written, so a logging failure never stops a
        calculation.
    """
    log = {"schema_version": SCHEMA_VERSION, "case": case, "run": run}
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Suffixed so a reader globbing for logs never sees one half written
        with NamedTemporaryFile(
            "w", encoding="utf8", dir=path.parent, suffix=".tmp", delete=False
        ) as file:
            temporary = Path(file.name)
            json.dump(log, file, indent=2, default=str)
        # Temporary files are owner-only by default
        temporary.chmod(0o666 & ~UMASK)
        temporary.replace(path)
    except OSError as exc:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        warnings.warn(f"Could not write run log {path}: {exc}", stacklevel=3)


def _umask() -> int:
    """
    Get the process's file creation mask.

    The mask can only be read by setting it, so it is restored immediately.

    Returns
    -------
    int
        Permission bits withheld from newly created files.
    """
    mask = os.umask(0)
    os.umask(mask)
    return mask


# Read once, as reading briefly changes it for the whole process
UMASK = _umask()


def start_run(
    out_path: Path | str,
    model_name: str,
    benchmark: str | None = None,
    params: dict[str, Any] | None = None,
    case: str | None = None,
    options: dict[str, Any] | None = None,
) -> tuple[Path, str, dict[str, Any]]:
    """
    Record the start of a calculation.

    The run is logged as "running" before the calculation begins, so a run killed
    without warning, such as by a scheduler timeout, is still distinguishable from
    one that was never started.

    Each case is logged to its own file, replacing whatever was recorded for it
    before, so a re-run updates its own result rather than appending to a history,
    and nothing recorded for any other case is read or written. A re-run that only
    skips leaves a completed result in place.

    Each attempt is identified, so that `end_run` can tell whether another attempt
    at the same case ran alongside it, and report that the results are a mixture
    of the two.

    Parameters
    ----------
    out_path
        Output directory of the benchmark, containing one directory per model.
    model_name
        Name of the model being run.
    benchmark
        Identifier of the benchmark. Default is `None`, deriving it from `out_path`.
    params
        Parameters distinguishing this run from others of the same benchmark and
        model, such as a pressure index. Default is `None`.
    case
        Identifier of the case, such as the test function. Default is `None`,
        deriving one from `params`.
    options
        Values of options that tune the run without identifying it. Default is
        `None`.

    Returns
    -------
    tuple[Path, str, dict[str, Any]]
        Path to the case's log file, the case logged, and the attempt's record,
        to be passed to `end_run`.
    """
    out_path = Path(out_path)
    case = case_id(case, params)
    path = case_path(out_path, model_name, case)
    attempt = uuid4().hex
    benchmark = benchmark if benchmark else benchmark_id(out_path.parent)
    # Found through the benchmark, as a benchmark need not write below its own
    # directory, and the protocol belongs to the script rather than the outputs
    script = calc_script(CALCS_ROOT / benchmark) if benchmark else None

    run = {
        "attempt": attempt,
        "benchmark": benchmark,
        "model": model_name,
        "params": params or {},
        "options": options or {},
        "protocol": dict(calc_protocol(script)) if script else {"version": None},
        "status": "running",
        "started": _timestamp(),
        "finished": None,
        "duration_s": None,
        # Copied, as `end_run` finalises this record in place, and the cached
        # environment is otherwise shared by every run in the process
        "environment": deepcopy(_static_environment()),
        "model_config": model_config(model_name),
    }
    # Record the requested D3 implementation outside the model and resume keys.
    run["environment"]["d3_backend"] = d3_backend()
    # Kept so a re-run that only skips does not erase a completed result
    previous = _read_case(path)
    if previous and previous[0] == case and previous[1]["status"] == "completed":
        run["previous"] = previous[1]
    _write_case(path, case, run)
    return path, case, run


def end_run(
    path: Path,
    case: str,
    run: dict[str, Any],
    status: Status,
    error: dict[str, str] | None = None,
    warning_counts: Counter[tuple[str, str]] | None = None,
) -> None:
    """
    Record the end of a calculation.

    Updates only the file of the case started by `start_run`, so jobs running
    other cases of the same model at the same time are unaffected.

    The attempt's own record is written, rather than whatever is in the file, so
    that a record is never half one attempt and half another when the same case
    is run twice at once. The outcome kept is the one finalised last, as its
    results are the ones left on disk.

    Parameters
    ----------
    path
        Path to the case's log file, as returned by `start_run`.
    case
        Case to finalise, as returned by `start_run`.
    run
        Record of the attempt to finalise, as returned by `start_run`.
    status
        Outcome of the run.
    error
        Description of the exception that ended the run, from `format_error`.
        Default is `None`.
    warning_counts
        Number of times each (category, message) pair was warned. Default is `None`.

    Warns
    -----
    UserWarning
        If there is no record to finalise, or another attempt at the case ran at
        the same time, so the results on disk are a mixture of the two.
    """
    logged = _read_case(path)
    # Checked against the stored key, so two keys sharing a digest are noticed
    if logged is None or logged[0] != case:
        warnings.warn(f"No run to finalise for '{case}' in {path}", stacklevel=2)
        return
    # Logs from before attempts were identified have none to compare against
    if (logged_attempt := logged[1].get("attempt")) is not None and (
        logged_attempt != run.get("attempt")
    ):
        warnings.warn(
            f"'{case}' in {path} was run by another job at the same time, so its "
            "results may be a mixture of both",
            stacklevel=2,
        )
    previous = run.pop("previous", None)
    if status == "skipped" and previous is not None:
        _write_case(path, case, previous)
        return

    finished = datetime.now(timezone.utc)
    run["status"] = status
    run["finished"] = finished.isoformat(timespec="seconds")
    try:
        started = datetime.fromisoformat(run["started"])
        run["duration_s"] = round((finished - started).total_seconds(), 1)
    except (TypeError, ValueError):
        run["duration_s"] = None
    if error:
        run["error"] = error
    if warning_counts is not None:
        run["warnings"] = summarise_warnings(warning_counts)
    if device := _device():
        run["environment"]["device"] = device

    _write_case(path, case, run)


@contextmanager
def log_run(
    out_path: Path | str,
    model_name: str,
    benchmark: str | None = None,
    params: dict[str, Any] | None = None,
    case: str | None = None,
) -> Iterator[None]:
    """
    Log a calculation that pytest does not run directly, such as a zntrack node.

    Warnings raised within the block are captured alongside the outcome. Does
    nothing if logging has been turned off, as these calculations run in a
    subprocess that the pytest plugin is not loaded into.

    Parameters
    ----------
    out_path
        Output directory of the benchmark, containing one directory per model.
    model_name
        Name of the model being run.
    benchmark
        Identifier of the benchmark. Default is `None`, deriving it from `out_path`.
    params
        Parameters distinguishing this run from others of the same benchmark and
        model. Default is `None`.
    case
        Identifier of the case, distinguishing blocks that log the same model for
        the same benchmark. Default is `None`, deriving one from `params`.

    Yields
    ------
    None
        Yielded while the calculation runs.
    """
    import traceback as traceback_module

    if logging_disabled():
        yield
        return

    path, case, run = start_run(out_path, model_name, benchmark, params, case)
    failure: BaseException | None = None
    error = None

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        try:
            yield
        except BaseException as exc:
            failure = exc
            error = format_error(
                type(exc).__name__, str(exc), traceback_module.format_exc()
            )

    counts = Counter(
        format_warning(warning.category.__name__, warning.message)
        for warning in recorded
    )
    # Re-emit, as recording them above suppresses them
    for warning in recorded:
        warnings.warn_explicit(
            warning.message,
            warning.category,
            warning.filename,
            warning.lineno,
        )

    if failure is None:
        end_run(path, case, run, "completed", warning_counts=counts)
    elif not isinstance(failure, KeyboardInterrupt):
        end_run(path, case, run, "failed", error, counts)
    # Interrupted runs are left as running, so reported incomplete
    if failure is not None:
        raise failure
