"""
Configure pytest.

Based on https://docs.pytest.org/en/latest/example/simple.html.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING

from pytest import Config, Item, Parser

from ml_peg import models
from ml_peg.calcs import CALCS_ROOT

if TYPE_CHECKING:
    from _pytest.reports import TestReport
    from _pytest.terminal import TerminalReporter


def pytest_addoption(parser: Parser) -> None:
    """
    Add flag to run tests for extra MLIPs.

    Parameters
    ----------
    parser
        Pytest parser object.
    """
    parser.addoption(
        "--models",
        action="store",
        default=None,
        help="MLIPs, in comma-separated list. Default is all models",
    )
    parser.addoption(
        "--models-file",
        action="store",
        default=None,
        help="Filepath to model definitions. Default models.yml in models directory.",
    )
    parser.addoption(
        "--test-suite",
        action="store",
        default=None,
        help=(
            "Run only tests belonging to these MLIP test suite(s), as a "
            "comma-separated list of test suite ids. Default is all tests."
        ),
    )


def _is_calculation(path: Path) -> bool:
    """
    Return whether a path is an ML-PEG calculation benchmark script.

    Parameters
    ----------
    path
        Absolute path to a test file.

    Returns
    -------
    bool
        Whether `path` is a ``calc_*.py`` script at
        ``<CALCS_ROOT>/<category>/<benchmark>/``.
    """
    return (
        path.is_relative_to(CALCS_ROOT)
        and len(path.relative_to(CALCS_ROOT).parts) == 3
        and path.name.startswith("calc_")
        and path.suffix == ".py"
    )


class CitationReporter:
    """
    Report citations for the calculation benchmarks that actually ran.

    Parameters
    ----------
    config
        Pytest configuration object.
    """

    def __init__(self, config: Config) -> None:
        """
        Initialise an empty record of executed calculations.

        Parameters
        ----------
        config
            Pytest configuration object.
        """
        self.rootpath = Path(config.rootpath)
        self.script_paths: set[Path] = set()
        self.test_suite_ids: dict[Path, set[str]] = {}

    def pytest_collection_modifyitems(self, items: list[Item]) -> None:
        """
        Record the source test suites attached to calculation tests.

        Parameters
        ----------
        items
            Collected test items.
        """
        for item in items:
            if not _is_calculation(item.path):
                continue
            ids = {
                test_suite_id
                for marker in item.iter_markers(name="test_suite")
                for test_suite_id in marker.args
            }
            if ids:
                self.test_suite_ids.setdefault(item.path, set()).update(ids)

    def pytest_runtest_logreport(self, report: TestReport) -> None:
        """
        Record calculation tests that reached their call phase.

        Parameters
        ----------
        report
            Test report emitted by pytest for one test phase.
        """
        if report.when != "call" or report.skipped:
            return
        # Reports have no absolute path, and fspath is relative to the rootdir
        path = self.rootpath / report.fspath
        if _is_calculation(path):
            self.script_paths.add(path)

    def pytest_terminal_summary(self, terminalreporter: TerminalReporter) -> None:
        """
        Print citation guidance for the calculations that ran.

        Parameters
        ----------
        terminalreporter
            Pytest terminal reporter used to write the summary.
        """
        if not self.script_paths:
            return

        # Imported here so collection does not pay for loading the citation module
        from ml_peg.utils.citations import CitationMetadataError, build_run_citations

        # Invalid metadata is reported rather than ending the run in a traceback
        try:
            summary = build_run_citations(
                self.script_paths,
                test_suite_ids_by_script=self.test_suite_ids,
            )
        except CitationMetadataError as err:
            terminalreporter.write_line("")
            terminalreporter.write_line(
                f"Could not build citation summary: {err}", yellow=True
            )
            return
        terminalreporter.write_line("")
        terminalreporter.write_line(summary)


def pytest_configure(config: Config) -> None:
    """
    Configure pytest to custom markers and CLI inputs.

    Parameters
    ----------
    config
        Pytest configuration object.
    """
    # Create custom markers (also registered in pyproject.toml for repo-level runs;
    # kept here so installed-package runs outside the repo register them too).
    config.addinivalue_line(
        "markers",
        "test_suite(*ids): mark test as belonging to MLIP test suite(s)",
    )
    config.addinivalue_line("markers", "fast: seconds to minutes on GPU")
    config.addinivalue_line("markers", "medium: tens of minutes on GPU")
    config.addinivalue_line("markers", "slow: mark test as slow calculations")
    config.addinivalue_line("markers", "very_slow: mark test as very slow calculations")
    config.addinivalue_line(
        "markers", "multi_day: mark test as requiring multiple GPU days"
    )

    # Set current models from CLI input
    models.current_models = config.getoption("--models")
    model_file = config.getoption("--models-file")
    if model_file:
        models.models_file = model_file
        # Absolute, as dvc subprocesses run from the benchmark directory
        os.environ[models.MODELS_FILE_ENV_VAR] = str(Path(model_file).resolve())

    config.pluginmanager.register(CitationReporter(config))


def pytest_terminal_summary(terminalreporter: TerminalReporter) -> None:
    """
    Show environment diagnostics when collection or a test fails to import a package.

    Parameters
    ----------
    terminalreporter
        Pytest terminal reporter containing the completed test reports.
    """
    reports = terminalreporter.stats.get("failed", []) + terminalreporter.stats.get(
        "error", []
    )
    # Inspect the reported exception, not source lines containing import statements.
    import_failed = any(
        getattr(getattr(report.longrepr, "reprcrash", None), "message", "").startswith(
            ("ModuleNotFoundError:", "ImportError:")
        )
        # Pytest wraps module-import errors in a plain-text collection report.
        or str(report.longrepr).startswith("ImportError while importing test module ")
        for report in reports
    )
    if not import_failed:
        return

    terminalreporter.write_sep("=", "ML-PEG environment hint", yellow=True)
    terminalreporter.write_line(f"Python: {sys.executable}")
    terminalreporter.write_line(
        "Import failed. Install dependencies for your model: "
        "uv sync --extra <model-extra>"
    )
    terminalreporter.write_line(
        "For tests using D3, include both: uv sync --extra <model-extra> --extra d3"
    )


def pytest_collection_modifyitems(config: Config, items: list[Item]) -> None:
    """
    Deselect tests outside the requested test suite(s).

    Parameters
    ----------
    config
        Pytest configuration object.
    items
        Collected test items, modified in place to remove deselected tests.
    """
    # Keep only tests tagged with one of the requested test suites
    test_suite = config.getoption("--test-suite")
    if not test_suite:
        return
    requested = {name.strip() for name in test_suite.split(",") if name.strip()}
    selected = []
    deselected = []
    for item in items:
        item_test_suites = {
            fw for marker in item.iter_markers(name="test_suite") for fw in marker.args
        }
        (selected if item_test_suites & requested else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = selected
