"""Set up commandline interface."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, get_args

from typer import Context, Exit, Option, Typer
from yaml import safe_load

from ml_peg import __version__
from ml_peg.analysis import ANALYSIS_ROOT
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.utils.run_log import describe_run, format_timestamp
from ml_peg.cli.profile import register_profile_command
from ml_peg.models import D3Backend

if TYPE_CHECKING:
    from collections import Counter

    from rich.table import Table


def get_categories(root: Path, script_prefix: str) -> tuple[str, ...]:
    """
    Get current categories.

    Parameters
    ----------
    root
        Root directory to search for categories in.
    script_prefix
        Prefix of script files to match for e.g. "calc" for calc_test.py.

    Returns
    -------
    tuple[str, ...]
        Tuple of sorted category names. Uses glob matches for `script_prefix` within
        the `root` directory.
    """
    return ("*",) + tuple(
        sorted(
            {
                path.parent.parent.name
                for path in root.glob(f"*/*/{script_prefix}_*.py")
                if path.is_file() and path.parent.parent.is_dir()
            }
        )
    )


def get_tests(root: Path, script_prefix: str, category: str = "*") -> tuple[str, ...]:
    """
    Get current tests.

    Parameters
    ----------
    root
        Root directory to search for tests in.
    script_prefix
        Prefix of script files to match for e.g. "calc" for calc_test.py.
    category
        Category in which to search for tests. Default is `*`, corresponding to all
        categories.

    Returns
    -------
    tuple[str, ...]
        Tuple of sorted test names. Uses glob matches for `script_prefix` within
        the `root` directory.
    """
    return tuple(
        sorted(
            {
                path.parent.name
                for path in root.glob(f"{category}/*/{script_prefix}_*.py")
                if path.is_file()
                and path.parent.is_dir()
                and path.name == f"{script_prefix}_{path.parent.name}.py"
            }
        )
    )


_TEST_ROOTS: dict[str, Path] = {
    "calc": CALCS_ROOT,
    "analyse": ANALYSIS_ROOT,
    "app": APP_ROOT,
}


def complete_test(ctx: Context, incomplete: str) -> list[str]:
    """
    Complete test names for the invoked command, scoped to ``--category``.

    The command name (``ctx.info_name``) doubles as the script prefix, e.g.
    ``calc`` -> ``calc_*.py`` in ``CALCS_ROOT``.

    Parameters
    ----------
    ctx
        Typer context, used to identify the command and the selected category.
    incomplete
        Partially typed test name.

    Returns
    -------
    list[str]
        Matching test names.
    """
    root = _TEST_ROOTS.get(ctx.info_name)
    if root is None:
        return []
    category = ctx.params.get("category") or "*"
    return [
        test
        for test in get_tests(root, ctx.info_name, category)
        if test.startswith(incomplete)
    ]


def complete_models(ctx: Context, incomplete: str) -> list[str]:
    """
    Complete comma-separated model names from ``models.yml``.

    Parameters
    ----------
    ctx
        Typer context, used to read ``--models-file`` if provided.
    incomplete
        Partially typed value; only the segment after the last comma is completed.

    Returns
    -------
    list[str]
        Matching model names, preserving any already-typed comma-separated prefix.
    """
    from ml_peg.models.get_models import get_model_names

    names = sorted(get_model_names(filepath=ctx.params.get("models_file")))

    prefix, sep, last = incomplete.rpartition(",")
    head = f"{prefix}{sep}" if sep else ""
    return [
        f"{head}{name}" for name in names if name.startswith(last) and name not in head
    ]


def get_test_suites() -> tuple[str, ...]:
    """
    Get available MLIP test suite ids.

    Returns
    -------
    tuple[str, ...]
        Tuple of "*" followed by sorted test suite ids from the test suite registry.
    """
    test_suites = safe_load((APP_ROOT / "utils" / "test_suites.yml").read_text())
    return ("*",) + tuple(sorted(test_suites))


AnalysisCategories = Literal[(get_categories(ANALYSIS_ROOT, "analyse"))]
AppCategories = Literal[(get_categories(APP_ROOT, "app"))]
CalcCategories = Literal[(get_categories(CALCS_ROOT, "calc"))]
TestSuites = Literal[(get_test_suites())]


app = Typer(
    name="ml_peg",
    no_args_is_help=True,
    epilog="Try 'ml_peg COMMAND --help' for subcommand options",
)

register_profile_command(app)


@app.command(name="app", help="Run application")
def run_dash_app(
    models: Annotated[
        str | None,
        Option(
            help=(
                "Comma-separated models to build interactivity for. Default is all "
                "models."
            ),
            autocompletion=complete_models,
        ),
    ] = None,
    models_file: Annotated[
        Path | None,
        Option(
            help=(
                "Path to model definitions YAML file. Default is models.yml in models "
                "directory."
            ),
        ),
    ] = None,
    category: Annotated[
        AppCategories,
        Option(
            help="Category to build app for. Default is all categories.",
            case_sensitive=False,
        ),
    ] = "*",
    test: Annotated[
        str,
        Option(
            help="Test to build app for. Default is all tests.",
            case_sensitive=False,
            autocompletion=complete_test,
        ),
    ] = "*",
    port: Annotated[str, Option(help="Port to run application on.")] = 8050,
    debug: Annotated[bool, Option(help="Whether to run with Dash debugging.")] = True,
) -> None:
    """
    Run Dash application.

    Parameters
    ----------
    models
        Models to run calculations for, in comma-separated list. Default is `None`,
        corresponding to all available models.
    models_file
        Path to model definitions YAML file. Default is models.yml in models directory.
    category
        Category to build app for. Default is `*`, corresponding to all categories.
    test
        Test to build app for. Default is `*`, corresponding to all tests.
    port
        Port to run application on. Default is 8050.
    debug
        Whether to run with Dash debugging. Default is `True`.
    """
    from ml_peg import models as ml_peg_models

    # Overwrite current_models before it is imported elsewhere
    ml_peg_models.current_models = models
    if models_file:
        ml_peg_models.models_file = models_file

    from ml_peg.app.run_app import run_app

    run_app(category=category, test=test, port=port, debug=debug)


@app.command(
    name="calc",
    help="Run calculations",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def run_calcs(
    ctx: Context,
    models: Annotated[
        str | None,
        Option(
            help=(
                "Comma-separated models to run calculations on. Default is all models."
            ),
            autocompletion=complete_models,
        ),
    ] = None,
    models_file: Annotated[
        Path | None,
        Option(
            help=(
                "Path to model definitions YAML file. Default is models.yml in models "
                "directory."
            ),
        ),
    ] = None,
    d3_backend: Annotated[
        D3Backend | None,
        Option(help="Backend for added D3 corrections (default: torch-dftd)."),
    ] = None,
    backend: Annotated[
        Literal["native", "symmetrix", "symmetrix-foundation"] | None,
        Option(help="Override the model backend. Unsupported models are skipped."),
    ] = None,
    category: Annotated[
        CalcCategories,
        Option(
            help="Category to run calculations for. Default is all categories.",
            case_sensitive=False,
        ),
    ] = "*",
    test: Annotated[
        str,
        Option(
            help="Test to run calculations for. Default is all tests.",
            autocompletion=complete_test,
        ),
    ] = "*",
    test_suite: Annotated[
        TestSuites,
        Option(
            help="MLIP test suite to run calculations for. Default is all test suites.",
            case_sensitive=False,
        ),
    ] = "*",
    run_mock: Annotated[
        bool, Option(help="Whether to run with mock calculator in addition to models.")
    ] = True,
    mock_only: Annotated[
        bool, Option(help="Whether to only run mock calculator with no models.")
    ] = False,
    run_slow: Annotated[
        bool, Option(help="Whether to run calculations labelled slow.")
    ] = False,
    run_very_slow: Annotated[
        bool, Option(help="Whether to run calculations labelled very slow.")
    ] = False,
    run_multi_day: Annotated[
        bool, Option(help="Whether to run calculations labelled multi-day.")
    ] = False,
    skip_completed: Annotated[
        bool,
        Option(
            help=(
                "Whether to skip calculations already logged as completed, to "
                "resume a run rather than repeat it."
            )
        ),
    ] = False,
    verbose: Annotated[
        bool, Option(help="Whether to run pytest with verbose and stdout printed.")
    ] = True,
) -> None:
    """
    Run calculations through pytest.

    Parameters
    ----------
    ctx
        Typer Context. Automatically set.
    models
        Models to run calculations for, in comma-separated list. Default is `None`,
        corresponding to all available models.
    models_file
        Path to model definitions YAML file. Default is models.yml in models directory.
    d3_backend
        Backend for separate D3 corrections. Defaults to torch-dftd.
    backend
        Override the backend for this calculation, or use the registry setting.
    category
        Category to run calculations for. Default is `*`, corresponding to all
        categories.
    test
        Test to run calculation for. Default is `*`, corresponding to all tests in the
        category.
    test_suite
        MLIP test suite to run calculations for. Default is `*`, corresponding to all
        test suites.
    run_mock
        Whether to run mock calculations. Default is `True`.
    mock_only
        Whether to only run mock calculations, with no models. Default is `False`.
    run_slow
        Whether to run slow calculations. Default is `False`.
    run_very_slow
        Whether to run very slow calculations. Default is `False`.
    run_multi_day
        Whether to run multi-day calculations. Default is `False`.
    skip_completed
        Whether to skip calculations already logged as completed. Default is
        `False`.
    verbose
        Whether to run pytest with verbose and stdout printed. Default is `True`.
    """
    import pytest

    from ml_peg.calcs import CALCS_ROOT

    options = list(CALCS_ROOT.glob(f"{category}/{test}/calc_*.py"))
    if not options:
        raise ValueError(
            f"No tests were found matching {category}/{test}/calc_*.py in {CALCS_ROOT}"
        )

    if verbose:
        options.extend(["-s", "-vvv", "-rs"])

    if run_slow:
        options.extend(["--run-slow"])

    if run_very_slow:
        options.extend(["--run-very-slow"])

    if run_multi_day:
        options.extend(["--run-multi-day"])

    if skip_completed:
        options.extend(["--skip-completed"])

    if run_mock:
        options.extend(["--run-mock"])

    if mock_only:
        options.extend(["--mock-only"])

    if models:
        options.extend(["--models", models])

    if models_file:
        options.extend(["--models-file", models_file])

    if d3_backend:
        options.extend(["--d3-backend", d3_backend])

    if test_suite != "*":
        options.extend(["--test-suite", test_suite])

    if backend:
        options.extend(["--backend", backend])

    # Parse any custom options to pytest
    options.extend(ctx.args)

    status = pytest.main(options)
    if backend and status:
        raise Exit(code=int(status))


@app.command(name="analyse", help="Run analysis")
def run_analysis(
    models: Annotated[
        str | None,
        Option(
            help="Comma-separated models to run analysis for. Default is all models.",
            autocompletion=complete_models,
        ),
    ] = None,
    models_file: Annotated[
        Path | None,
        Option(
            help=(
                "Path to model definitions YAML file. Default is models.yml in models "
                "directory."
            ),
        ),
    ] = None,
    category: Annotated[
        AnalysisCategories,
        Option(
            help="Category to run analysis for. Default is all categories.",
            case_sensitive=False,
        ),
    ] = "*",
    test: Annotated[
        str,
        Option(
            help="Test to run analysis for. Default is all tests.",
            autocompletion=complete_test,
        ),
    ] = "*",
    test_suite: Annotated[
        TestSuites,
        Option(
            help="MLIP test suite to run analysis for. Default is all test suites.",
            case_sensitive=False,
        ),
    ] = "*",
    update: Annotated[
        bool,
        Option(
            help=(
                "Whether to update saved tables and plots, preserving results for "
                "models not being analysed, rather than overwriting them."
            ),
        ),
    ] = False,
    metadata_only: Annotated[
        bool,
        Option(
            help=(
                "Whether to only update metadata (thresholds, weights, tooltips) of "
                "saved tables from metrics.yml, recalculating scores without "
                "re-running the analysis."
            ),
        ),
    ] = False,
    verbose: Annotated[
        bool, Option(help="Whether to run pytest with verbose and stdout printed.")
    ] = True,
):
    """
    Run analysis through pytest.

    Parameters
    ----------
    models
        Models to run analysis for, in comma-separated list. Default is `None`,
        corresponding to all available models.
    models_file
        Path to model definitions YAML file. Default is models.yml in models directory.
    category
        Category to run analysis for. Default is `*`, corresponding to all categories.
    test
        Test to run analysis for. Default is `*`, corresponding to all tests in the
        category.
    test_suite
        MLIP test suite to run analysis for. Default is `*`, corresponding to all
        test suites.
    update
        Whether to update saved tables and plots, preserving results for models not
        being analysed, rather than overwriting them. Default is `False`.
    metadata_only
        Whether to only update metadata of saved tables, recalculating scores without
        re-running the analysis. Default is `False`.
    verbose
        Whether to run pytest with verbose and stdout printed. Default is `True`.
    """
    import pytest

    from ml_peg.analysis import ANALYSIS_ROOT

    if metadata_only:
        if test_suite != "*":
            raise ValueError(
                "--test-suite cannot be combined with --metadata-only. Please select "
                "benchmarks to update using --category and --test."
            )

        from ml_peg.analysis.utils.update_metadata import update_metadata

        update_metadata(category=category, test=test)
        return

    options = list(ANALYSIS_ROOT.glob(f"{category}/{test}/analyse_*.py"))
    if not options:
        raise ValueError(
            f"No tests were found matching {category}/{test}/analyse_*.py in "
            f"{ANALYSIS_ROOT}"
        )

    if verbose:
        options.extend(["-s", "-vvv", "-rs"])

    if models:
        options.extend(["--models", models])

    if models_file:
        options.extend(["--models-file", models_file])

    if test_suite != "*":
        options.extend(["--test-suite", test_suite])

    if update:
        options.extend(["--update"])

    pytest.main(options)


def format_duration(seconds: float | None) -> str:
    """
    Format a duration for display.

    Parameters
    ----------
    seconds
        Duration in seconds, or `None` if it was not recorded.

    Returns
    -------
    str
        Duration in hours, minutes and seconds, as appropriate.
    """
    if seconds is None:
        return "-"
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {seconds:02d}s"


#: States a calculation is reported in, in the order they are reported.
STATES = (
    "completed",
    "stale",
    "failed",
    "incomplete",
    "skipped",
    "unlogged",
    "not run",
)

# Choices for --state, hyphenated as spaces are awkward to type
StateChoice = Enum(
    "StateChoice",
    {state.replace(" ", "_"): state.replace(" ", "-") for state in STATES},
    type=str,
)

#: Colour used to report each state of a run. States needing no attention are left
#: uncoloured, rather than dimmed, so their counts are as readable as any other.
STATE_COLOURS = {
    "completed": "green",
    "failed": "red",
    "incomplete": "yellow",
    "stale": "yellow",
}


@app.command(
    name="status", help="Report when calculations ran, and whether they completed"
)
def run_status(
    models: Annotated[
        str | None,
        Option(
            help="Comma-separated models to report on. Default is all models.",
            autocompletion=complete_models,
        ),
    ] = None,
    models_file: Annotated[
        Path | None,
        Option(
            help=(
                "Path to model definitions YAML file. Default is models.yml in models "
                "directory."
            ),
        ),
    ] = None,
    category: Annotated[
        CalcCategories,
        Option(
            help="Category to report on. Default is all categories.",
            case_sensitive=False,
        ),
    ] = "*",
    test: Annotated[
        str,
        Option(
            help="Test to report on. Default is all tests.",
            autocompletion=complete_test,
        ),
    ] = "*",
    detail: Annotated[
        bool,
        Option(help="Whether to report every model separately, rather than totals."),
    ] = False,
    state: Annotated[
        list[StateChoice] | None,
        Option(
            help=(
                "State to report, repeated for several. Default is every state but "
                "not-run."
            )
        ),
    ] = None,
) -> None:
    """
    Report the state of logged calculations.

    Parameters
    ----------
    models
        Models to report on, in comma-separated list. Default is `None`,
        corresponding to all available models.
    models_file
        Path to model definitions YAML file. Default is models.yml in models directory.
    category
        Category to report on. Default is `*`, corresponding to all categories.
    test
        Test to report on. Default is `*`, corresponding to all tests in the category.
    detail
        Whether to report each model separately, rather than totals per benchmark.
        Default is `False`.
    state
        States to report. Implies `detail`. Default is
        `None`, reporting every state but "not run", which would otherwise be most
        of the table.
    """
    from rich.console import Console
    from rich.table import Table

    from ml_peg.calcs.utils.run_log import collect_runs

    runs = collect_runs(category, test, models, models_file)
    if not runs:
        raise ValueError(
            f"No tests were found matching {category}/{test}/calc_*.py in {CALCS_ROOT}"
        )

    wanted = (
        {choice.value.replace("-", " ") for choice in state}
        if state
        else set(STATES) - {"not run"}
    )
    console = Console()
    table = Table(title="Calculation status")

    if detail or state:
        hidden = _add_detail_rows(table, runs, wanted, models_file)
        console.print(table)
        if hidden:
            console.print(
                f"[dim]{hidden} model(s) in other states. Use --state to report "
                "them, for example --state not-run.[/]"
            )
        return

    _add_summary_rows(table, runs, models_file)
    console.print(table)


def _describe(
    benchmark: str,
    model_name: str,
    cases: dict[str, dict],
    models_file: Path | str | None,
) -> tuple[str, str]:
    """
    Describe a model's calculations for a benchmark, noting results with no log.

    Parameters
    ----------
    benchmark
        Identifier of the benchmark.
    model_name
        Name of the model.
    cases
        Most recent run of each case the model logged.
    models_file
        Path to model definitions YAML file to judge staleness against.

    Returns
    -------
    tuple[str, str]
        State to report, and a note explaining it.
    """
    from ml_peg.calcs.utils.run_log import has_outputs

    has_results = not cases and has_outputs(
        CALCS_ROOT / benchmark / "outputs", model_name
    )
    return describe_run(cases, models_file, has_results, benchmark)


def _add_detail_rows(
    table: Table,
    runs: dict[str, dict[str, dict[str, dict]]],
    wanted: set[str],
    models_file: Path | str | None = None,
) -> int:
    """
    Add one row per model to a status table.

    Parameters
    ----------
    table
        Rich table to add rows to.
    runs
        Most recent run of each case, keyed by benchmark, model then case.
    wanted
        States to report.
    models_file
        Path to model definitions YAML file to judge staleness against. Default is
        `None`, using models.yml.

    Returns
    -------
    int
        Number of models left out, as they are in a state not being reported.
    """
    table.add_column("Category")
    table.add_column("Test", overflow="fold")
    for column in ("Model", "State"):
        table.add_column(column)
    table.add_column("Cases", justify="right")
    for column in ("Finished", "Duration"):
        table.add_column(column)
    table.add_column("Warnings", justify="right")
    table.add_column("Note")

    hidden = 0
    previous = None
    for benchmark, models in runs.items():
        category, _, test = benchmark.partition("/")
        for model_name, cases in models.items():
            run_state, note = _describe(benchmark, model_name, cases, models_file)
            if run_state not in wanted:
                hidden += 1
                continue

            new_category = previous is None or category != previous[0]
            if previous is not None and new_category:
                table.add_section()

            # Only name the benchmark on its first row, so models read as a group
            colour = STATE_COLOURS.get(run_state)
            table.add_row(
                category if new_category else "",
                test if previous is None or (category, test) != previous else "",
                model_name,
                f"[{colour}]{run_state}[/]" if colour else run_state,
                str(len(cases)) if cases else "",
                format_timestamp(_last_finished(cases)),
                format_duration(_total_duration(cases)),
                str(_total_warnings(cases) or ""),
                note,
            )
            previous = (category, test)

    return hidden


def _last_finished(cases: dict[str, dict] | None) -> str | None:
    """
    Get the time the last of a model's cases finished.

    Parameters
    ----------
    cases
        Most recent run of each case, keyed by case.

    Returns
    -------
    str | None
        Latest timestamp recorded, or `None` if no case has finished.
    """
    finished = [run.get("finished") for run in (cases or {}).values()]
    return max((stamp for stamp in finished if stamp), default=None)


def _total_duration(cases: dict[str, dict] | None) -> float | None:
    """
    Get how long all of a model's cases took together.

    Parameters
    ----------
    cases
        Most recent run of each case, keyed by case.

    Returns
    -------
    float | None
        Total duration in seconds, or `None` if no case recorded one.
    """
    durations = [run.get("duration_s") for run in (cases or {}).values()]
    recorded = [seconds for seconds in durations if isinstance(seconds, int | float)]
    return sum(recorded) if recorded else None


def _total_warnings(cases: dict[str, dict] | None) -> int:
    """
    Count the warnings raised across all of a model's cases.

    Parameters
    ----------
    cases
        Most recent run of each case, keyed by case.

    Returns
    -------
    int
        Total number of warnings recorded.
    """
    return sum(
        (run.get("warnings") or {}).get("total", 0) for run in (cases or {}).values()
    )


def _count(count: int) -> str:
    """
    Format a count of models, dimming it where there are none to report.

    Parameters
    ----------
    count
        Number of models in a state.

    Returns
    -------
    str
        Count, dimmed if zero so that non-zero counts stand out.
    """
    return str(count) if count else "[dim]0[/]"


def _add_summary_rows(
    table: Table,
    runs: dict[str, dict[str, dict[str, dict]]],
    models_file: Path | str | None = None,
) -> None:
    """
    Add one row per benchmark to a status table, totalling the states of its models.

    Parameters
    ----------
    table
        Rich table to add rows to.
    runs
        Most recent run of each case, keyed by benchmark, model then case.
    models_file
        Path to model definitions YAML file to judge staleness against. Default is
        `None`, using models.yml.
    """
    from collections import Counter

    table.add_column("Category")
    table.add_column("Test", overflow="fold")
    for run_state in STATES:
        table.add_column(
            run_state.title(), justify="right", style=STATE_COLOURS.get(run_state, "")
        )

    totals: Counter[str] = Counter()
    previous = None
    for benchmark, models in runs.items():
        # Each model counts once, in the worst state any of its cases is in
        counts = Counter(
            _describe(benchmark, model_name, cases, models_file)[0]
            for model_name, cases in models.items()
        )
        totals.update(counts)

        category, _, test = benchmark.partition("/")
        if previous is not None and category != previous:
            table.add_section()
        # Only name the category on its first row, so its tests read as a group
        table.add_row(
            category if category != previous else "",
            test,
            *(_count(counts[run_state]) for run_state in STATES),
        )
        previous = category

    table.add_section()
    table.add_row(
        "Total",
        "",
        *(f"[bold]{_count(totals[run_state])}[/]" for run_state in STATES),
    )


list_app = Typer(
    name="list",
    no_args_is_help=True,
    epilog="Try 'ml_peg list COMMAND --help' for subcommand options",
)
app.add_typer(
    list_app,
    help=(
        "List available categories, tests, and models for calculations, analysis, and "
        "app."
    ),
)


@list_app.command(
    name="calcs", help="List categories and tests available for calculations"
)
def list_calcs(
    category: Annotated[
        CalcCategories,
        Option(
            help="Category to run calculations for. Default is all categories.",
            case_sensitive=False,
        ),
    ] = "*",
):
    """
    List categories and tests available for calculations.

    Parameters
    ----------
    category
        Category to list test for. Default is `*`, corresponding to all categories.
    """
    if category == "*":
        print(
            f"""Categories: {
                ", ".join(
                    category for category in get_args(CalcCategories) if category != "*"
                )
            }\n"""
        )
    print(f"Tests: {', '.join(get_tests(CALCS_ROOT, 'calc', category))}")


@list_app.command(
    name="analysis", help="List categories and tests available for analysis"
)
def list_analysis(
    category: Annotated[
        AnalysisCategories,
        Option(
            help="Category to list tests for. Default is all categories.",
            case_sensitive=False,
        ),
    ] = "*",
):
    """
    List categories and tests available for analysis.

    Parameters
    ----------
    category
        Category to list tests for. Default is `*`, corresponding to all categories.
    """
    if category == "*":
        print(
            f""""Categories: {
                ", ".join(
                    category
                    for category in get_args(AnalysisCategories)
                    if category != "*"
                )
            }\n"""
        )
    print(f"Tests: {', '.join(get_tests(ANALYSIS_ROOT, 'analyse', category))}")


@list_app.command(
    name="app", help="List categories and tests available as applications"
)
def list_apps(
    category: Annotated[
        AppCategories,
        Option(
            help="Category to list tests for. Default is all categories.",
            case_sensitive=False,
        ),
    ] = "*",
):
    """
    List categories and tests available as applications.

    Parameters
    ----------
    category
        Category to list tests for. Default is `*`, corresponding to all categories.
    """
    if category == "*":
        print(
            f"""Categories: {
                ", ".join(
                    category for category in get_args(AppCategories) if category != "*"
                )
            }\n"""
        )
    print(f"Tests: {', '.join(get_tests(ANALYSIS_ROOT, 'analyse', category))}")


@list_app.command(name="models", help="List models currently available")
def list_models(
    models_file: Annotated[
        str,
        Option(
            help=(
                "Path to model definitions YAML file. Default is models.yml in models "
                "directory."
            ),
        ),
    ] = None,
) -> None:
    """
    List currently available models.

    Parameters
    ----------
    models_file
        Path to model definitions YAML file. Default is models.yml in models directory.
    """
    from ml_peg.models.get_models import get_model_names

    if models_file is None:
        from ml_peg.models import models_file

    print(f"Available models: {', '.join(get_model_names(filepath=models_file))}")


@app.command(name="download", help="Download data from S3 bucket")
def download(
    key: Annotated[str, Option(help="File to download")],
    filename: Annotated[str, Option(help="Filename to save download as")],
    bucket: Annotated[str, Option(help="Name of S3 bucket")] = "ml-peg-data",
    endpoint: Annotated[
        str, Option(help="Endpoint URL")
    ] = "https://s3.echo.stfc.ac.uk",
    credentials: Annotated[str | None, Option(help="S3 credentials")] = None,
):
    """
    Download data from S3 bucket.

    Parameters
    ----------
    key
        Name of file in S3 bucket to download.
    filename
        Name of file to save download as locally.
    bucket
        Name of S3 bucket. Default is "ml-peg-data".
    endpoint
        Endpoint URL. Default is "https://s3.echo.stfc.ac.uk".
    credentials
        S3 credentials. Default is `None`, which will only allow downloading public
        data.
    """
    from ml_peg.data.data import download as download_data

    download_data(
        key=key,
        filename=filename,
        bucket=bucket,
        endpoint=endpoint,
        credentials=credentials,
    )
    print(f"Downloaded {filename}")


@app.command(name="upload", help="Upload data to S3 bucket")
def upload(
    key: Annotated[str, Option(help="File to upload")],
    filename: Annotated[str, Option(help="Filename to save download as")],
    credentials: Annotated[str, Option(help="S3 credentials")],
    bucket: Annotated[str, Option(help="Name of S3 bucket")] = "ml-peg-data",
    endpoint: Annotated[
        str, Option(help="Endpoint URL")
    ] = "https://s3.echo.stfc.ac.uk",
    acl: Annotated[str, Option(help="Access control list")] = "public-read",
):
    """
    Upload data from S3 bucket.

    Parameters
    ----------
    key
        Name of file to create in S3 bucket.
    filename
        File to upload.
    credentials
        S3 credentials.
    bucket
        Name of S3 bucket to upload to. Default is "ml-peg-data".
    endpoint
        Endpoint URL. Default is "https://s3.echo.stfc.ac.uk".
    acl
        Access control list. Default is "public-read".
    """
    from ml_peg.data.data import upload as upload_data

    upload_data(
        key=key,
        filename=filename,
        bucket=bucket,
        endpoint=endpoint,
        credentials=credentials,
        acl=acl,
    )
    print(f"Uploaded {filename}")


@app.callback(invoke_without_command=True, help="")
def print_version(
    version: Annotated[
        bool, Option("--version", help="Print ML-PEG version and exit.")
    ] = None,
) -> None:
    """
    Print current ML-PEG version and exit.

    Parameters
    ----------
    version
        Whether to print the current ML-PEG version.
    """
    if version:
        print(f"ML-PEG version: {__version__}")
        raise Exit()
