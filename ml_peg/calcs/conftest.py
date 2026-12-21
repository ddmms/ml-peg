"""Configure pytest for calculations."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from os import environ
from pathlib import Path
import sys
from typing import TYPE_CHECKING, get_args
from warnings import catch_warnings, simplefilter

from pytest import Config, Item, MonkeyPatch, Parser, fixture, hookimpl, mark, skip

from ml_peg import models
from ml_peg.calcs.utils.run_log import (
    DISABLE_ENV_VAR,
    Status,
    benchmark_id,
    case_id,
    case_state,
    end_run,
    format_error,
    format_warning,
    has_outputs,
    logging_disabled,
    read_cases,
    start_run,
)

if TYPE_CHECKING:
    from collections.abc import Generator
    from typing import Any
    from warnings import WarningMessage

    from _pytest.nodes import Node
    from _pytest.reports import TestReport
    from _pytest.runner import CallInfo

#: Parameter names that calculations use for the model under test.
MODEL_PARAMS = ("mlip", "model_name")


def _case(item: Item) -> str:
    """
    Get the case a test is logged under.

    The name of the test function, rather than its node id. Node ids number
    parameters whose values have no readable form, including the model, so a
    node id changes when the set of models run changes, which would log the same
    calculation under a different key. The parameters are recorded separately,
    by name.

    Parameters
    ----------
    item
        Test being logged.

    Returns
    -------
    str
        Name of the test function, without the script it is defined in, or the
        parameters it was run with, both of which the log records separately.
    """
    return item.originalname or item.name


@fixture(autouse=True)
def release_gpu_memory() -> Iterator[None]:
    """
    Release the GPU memory cached by PyTorch during a test, after completion.

    Yields
    ------
    None
        Control to the test.
    """
    yield
    torch = sys.modules.get("torch")
    if torch is not None:  # only call if torch is imported
        torch.cuda.empty_cache()  # does nothing unless CUDA is initialised


def pytest_addoption(parser: Parser) -> None:
    """
    Add custom CLI inputs to pytest.

    Parameters
    ----------
    parser
        Pytest parser object.
    """
    parser.addoption(
        "--d3-backend",
        choices=get_args(models.D3Backend),
        help="Backend for added D3 corrections (default: torch-dftd).",
    )
    parser.addoption(
        "--backend",
        choices=("native", *models.SYMMETRIX_BACKENDS),
        help="Override the inference backend for this calculation.",
    )
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Run slow benchmarks",
    )
    parser.addoption(
        "--run-very-slow",
        action="store_true",
        default=False,
        help="Run very slow benchmarks",
    )
    parser.addoption(
        "--run-multi-day",
        action="store_true",
        default=False,
        help="Run multi-day benchmarks",
    )
    parser.addoption(
        "--run-mock",
        action="store_true",
        default=False,
        help="Include mock model in tests",
    )
    parser.addoption(
        "--mock-only",
        action="store_true",
        default=False,
        help="Only run mock model, ignoring other models",
    )
    parser.addoption(
        "--skip-completed",
        action="store_true",
        default=False,
        help=(
            "Skip calculations already logged as completed, to resume a run rather "
            "than repeat it"
        ),
    )
    parser.addoption(
        "--no-run-log",
        action="store_true",
        default=False,
        help=(
            "Do not record run logs in benchmark output directories. May also be "
            "set by exporting ML_PEG_NO_RUN_LOG=1."
        ),
    )


def _model_name(params: dict[str, Any]) -> str | None:
    """
    Get the model a test is parametrised over.

    Parameters
    ----------
    params
        Parameters of the test, from its callspec.

    Returns
    -------
    str | None
        Name of the model, or `None` if the test is not run per model.
    """
    for name in MODEL_PARAMS:
        if name not in params:
            continue
        value = params[name]
        # Tests take either (model_name, model) or just the name
        return value[0] if isinstance(value, tuple) else value
    return None


def _target(item: Item) -> tuple[Path, str, str, dict[str, Any]] | None:
    """
    Get what a test would be logged as, if it is a calculation.

    Parameters
    ----------
    item
        Test to describe.

    Returns
    -------
    tuple[Path, str, str, dict[str, Any]] | None
        Output directory, model, benchmark and remaining parameters, or `None`
        if the test is not a calculation run for a single model.
    """
    path = Path(item.path)
    benchmark = benchmark_id(path)
    if benchmark is None or not path.name.startswith("calc_"):
        return None

    params = dict(item.callspec.params) if getattr(item, "callspec", None) else {}
    model_name = _model_name(params)
    if model_name is None:
        return None

    out_path = getattr(item.module, "OUT_PATH", path.parent / "outputs")
    extra = {key: value for key, value in params.items() if key not in MODEL_PARAMS}
    return out_path, model_name, benchmark, extra


def logged_options(item: Item) -> dict[str, Any]:
    """
    Get the values of options a benchmark records without parametrising them.

    Parameters
    ----------
    item
        Test being run.

    Returns
    -------
    dict[str, Any]
        Value of each option named in the module's ``LOGGED_OPTIONS``.
    """
    names = getattr(item.module, "LOGGED_OPTIONS", ())
    return {name: item.config.getoption(name) for name in names}


def already_completed(item: Item) -> bool:
    """
    Check whether a calculation has already been run to completion.

    Parameters
    ----------
    item
        Test to check.

    Returns
    -------
    bool
        Whether the case this test logs is recorded as completed, and nothing it
        depends on has changed since.

    Notes
    -----
    Results are looked for in ``OUT_PATH/<model>``, or in each directory listed in
    the calculation module's ``RESULT_PATHS``, if it writes them elsewhere. That may
    instead be a function of the case's parameters other than the model.
    """
    target = _target(item)
    if target is None:
        return False
    out_path, model_name, _, params = target
    result_paths = getattr(item.module, "RESULT_PATHS", [out_path])
    if callable(result_paths):  # Per case, from its parameters other than the model
        result_paths = result_paths(params)

    case = read_cases(out_path, model_name).get(case_id(_case(item), params))
    return (
        case is not None
        # Judged against the models file this run is using, not the one the case
        # recorded, as resuming asks whether running now would produce the same
        # results. Reporting a past run judges it by its own file instead
        and case_state(case, models.models_file) == "completed"
        and case.get("options", {}) == logged_options(item)
        # Catches results deleted wholesale. Deleting only some is not detected,
        # so delete the run log alongside any results removed by hand
        and all(has_outputs(path, model_name) for path in result_paths)
    )


class RunLogger:
    """
    Record when each benchmark ran for each model, and whether it completed.

    Calculations are logged without any benchmark needing to opt in, by reading the
    model from the test's parameters and the output directory from its module.
    """

    def __init__(self) -> None:
        """Initialise an empty record of in-progress runs."""
        self.log_paths: dict[str, tuple[Path, str, dict[str, Any]]] = {}
        self.warnings: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
        self.errors: dict[str, dict[str, str]] = {}
        self.statuses: dict[str, Status] = {}

    def pytest_runtest_setup(self, item: Item) -> None:
        """
        Log the start of a calculation.

        Skipped tests raise before this runs, so are not logged at all, leaving a
        missing log to mean the calculation was never attempted.

        Parameters
        ----------
        item
            Test about to be run.
        """
        target = _target(item)
        if target is None:
            return
        out_path, model_name, benchmark, params = target
        # Keyed by node id while running; logged per test function and parameters
        self.log_paths[item.nodeid] = start_run(
            out_path,
            model_name,
            benchmark,
            params or None,
            case=_case(item),
            options=logged_options(item),
        )

    def pytest_warning_recorded(
        self, warning_message: WarningMessage, nodeid: str
    ) -> None:
        """
        Count a warning raised by a test.

        Benchmarks warn rather than raise when an individual structure fails, so
        these counts are the only record of a run that completed only in part.

        Parameters
        ----------
        warning_message
            Warning raised, as recorded by pytest.
        nodeid
            Identifier of the test that raised it.
        """
        # Most tests are never logged, and their counters would never be freed
        if nodeid not in self.log_paths:
            return
        self.warnings[nodeid][
            format_warning(
                warning_message.category.__name__, str(warning_message.message)
            )
        ] += 1

    def pytest_exception_interact(
        self, node: Node, call: CallInfo, report: TestReport
    ) -> None:
        """
        Record the exception that ended a calculation.

        Parameters
        ----------
        node
            Test that raised the exception.
        call
            Information about the phase that raised it.
        report
            Report for that phase.
        """
        if call.excinfo is None or node.nodeid not in self.log_paths:
            return
        # The first error is kept, as later ones, such as in teardown, may follow
        self.errors.setdefault(
            node.nodeid,
            format_error(
                call.excinfo.typename, str(call.excinfo.value), report.longreprtext
            ),
        )

    def pytest_runtest_logreport(self, report: TestReport) -> None:
        """
        Record the outcome of one phase of a calculation.

        Parameters
        ----------
        report
            Report for one phase of a test.
        """
        if report.nodeid not in self.log_paths:
            return

        if report.failed:
            # A failure in any phase, including teardown, fails the whole run
            self.statuses[report.nodeid] = "failed"
        elif report.skipped:
            self.statuses.setdefault(report.nodeid, "skipped")
        elif report.when == "call":
            self.statuses.setdefault(report.nodeid, "completed")

    @hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item: Item) -> Generator[None, object, object]:
        """
        Log a calculation once pytest has finished with it.

        Warnings are flushed, and exceptions reported, only after the final phase of
        a test, so the log is written here rather than from a report. Wrapping
        first puts this outside pytest's own warnings capture, which would
        otherwise flush after the log had been written.

        Parameters
        ----------
        item
            Test being run.

        Returns
        -------
        object
            Result of running the test protocol.

        Yields
        ------
        None
            Yielded while the test runs.
        """
        if _target(item) is None:
            return (yield)

        try:
            # Benchmarks warn once per failed structure, which the default filter
            # would collapse to a single record, losing how many actually failed
            with catch_warnings():
                simplefilter("always")
                return (yield)
        finally:
            self._finalise(item.nodeid)

    def _finalise(self, nodeid: str) -> None:
        """
        Write the outcome of a finished calculation to its log.

        Parameters
        ----------
        nodeid
            Identifier of the test that ran.
        """
        logged = self.log_paths.pop(nodeid, None)
        warning_counts = self.warnings.pop(nodeid, Counter())
        error = self.errors.pop(nodeid, None)
        status = self.statuses.pop(nodeid, None)
        # Interrupted (e.g. Ctrl-C), so left as running
        if logged is None or status is None:
            return
        path, case, run = logged
        end_run(path, case, run, status, error, warning_counts)


def pytest_configure(config: Config) -> None:
    """
    Configure pytest to custom CLI inputs.

    Parameters
    ----------
    config
        Pytest configuration object.
    """
    # Create custom markers for speed tiers
    config.addinivalue_line("markers", "fast: seconds to minutes on GPU")
    config.addinivalue_line("markers", "medium: tens of minutes on GPU")
    config.addinivalue_line("markers", "slow: mark test as slow calculations")
    config.addinivalue_line("markers", "very_slow: mark test as very slow calculations")
    config.addinivalue_line(
        "markers", "multi_day: mark test as requiring multiple GPU days"
    )

    # DVC subprocesses inherit both overrides. Restore them after pytest.
    patch = MonkeyPatch()
    for option, variable in (
        ("--backend", models.BACKEND_ENV_VAR),
        ("--d3-backend", models.D3_BACKEND_ENV_VAR),
    ):
        if backend := config.getoption(option):
            patch.setenv(variable, backend)
    config.add_cleanup(patch.undo)

    # Set mock options from CLI input
    models.run_mock = config.getoption("--run-mock")
    models.mock_only = config.getoption("--mock-only")

    # Set in the environment, not just read from the option, so that it reaches
    # benchmarks that dvc runs in a subprocess, which log themselves via log_run
    if config.getoption("--no-run-log"):
        environ[DISABLE_ENV_VAR] = "1"

    if not logging_disabled():
        config.pluginmanager.register(RunLogger())


@hookimpl(wrapper=True)
def pytest_runtest_call(item: Item) -> Generator[None, None, None]:
    """
    Skip custom checkpoints whose architecture is known only on extraction.

    Parameters
    ----------
    item
        Calculation being run.

    Yields
    ------
    None
        Control to the calculation.
    """
    try:
        yield
    except models.UnsupportedSymmetrixModelError as exc:
        skip(f"Symmetrix cannot run {item.name}: {exc}")

    # Resolve the per-model backend after CLI overrides, including registry-only runs.
    if target := _target(item):
        from ml_peg.models.get_models import _load_models_yaml

        config = _load_models_yaml().get(target[1], {})
        if config.get("backend") == "symmetrix":
            item.user_properties.append(("backend", "symmetrix"))


def pytest_collection_modifyitems(config: Config, items: list[Item]) -> None:
    """
    Skip slow tests, and any already completed when resuming.

    Parameters
    ----------
    config
        Pytest configuration object.
    items
        Collected test items, marked in place to skip slow tests.
    """
    skip_done = mark.skip(reason="already completed, and --skip-completed was given")
    skip_slow = mark.skip(reason="need --run-slow option to run")
    skip_very_slow = mark.skip(reason="need --run-very-slow option to run")
    skip_multi_day = mark.skip(reason="need --run-multi-day option to run")
    resuming = config.getoption("--skip-completed")
    unsupported = set()
    if config.getoption("--backend") in models.SYMMETRIX_BACKENDS:
        from ml_peg.models.get_models import _load_models_yaml, supports_symmetrix

        unsupported = {
            name
            for name, cfg in _load_models_yaml().items()
            if not supports_symmetrix(cfg)
        }
    for item in items:
        if unsupported and hasattr(item, "callspec"):
            name = _model_name(item.callspec.params)
            if name in unsupported:
                item.add_marker(mark.skip(reason=f"Symmetrix does not support {name}"))
                continue
        # Checked first, as a completed calculation is worth skipping whatever
        # speed tier it belongs to
        if resuming and already_completed(item):
            item.add_marker(skip_done)
        elif "multi_day" in item.keywords and not config.getoption("--run-multi-day"):
            item.add_marker(skip_multi_day)
        elif "very_slow" in item.keywords and not config.getoption("--run-very-slow"):
            item.add_marker(skip_very_slow)
        elif "slow" in item.keywords and not config.getoption("--run-slow"):
            item.add_marker(skip_slow)
