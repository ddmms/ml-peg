"""Test logging of when calculations ran and whether they completed."""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from warnings import catch_warnings, simplefilter, warn

import pytest
import yaml

from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.utils import run_log as calcs_run_log
from ml_peg.calcs.utils.run_log import (
    CALC_VERSION_NAME,
    DEFAULT_CASE,
    DISABLE_ENV_VAR,
    MAX_UNIQUE_WARNINGS,
    RUN_LOG_DIR,
    SCHEMA_VERSION,
    _module_version,
    _run_git,
    benchmark_id,
    calc_protocol,
    calc_script,
    case_id,
    describe_run,
    end_run,
    log_path,
    log_run,
    logging_disabled,
    model_config,
    read_cases,
    stale_reasons,
    start_run,
    summarise_cases,
    summarise_warnings,
)

#: Benchmark written into the calculations tree to exercise the pytest plugin.
TEMPORARY_BENCHMARK = CALCS_ROOT / "tmp_run_log_category" / "tmp_run_log_test"
TEMPORARY_SCRIPT = TEMPORARY_BENCHMARK / "calc_tmp_run_log_test.py"

BENCHMARK_SCRIPT = '''
"""Temporary benchmark used to test run logging."""

from __future__ import annotations

from pathlib import Path
from warnings import warn

import pytest
import yaml

OUT_PATH = Path(r"{out_path}")

CALC_VERSION = 3


@pytest.mark.parametrize("mlip", [("passes", None), ("warns", None), ("fails", None)])
def test_tmp_run_log(mlip):
    """
    Run a fake calculation.

    Parameters
    ----------
    mlip
        Name of model to use and model to get calculator.
    """
    model_name = mlip[0]
    if model_name == "warns":
        for index in range(5):
            warn(f"structure {{index % 2}} failed", stacklevel=2)
    if model_name == "fails":
        raise RuntimeError("CUDA out of memory")

    # Results are written, as by a real calculation
    write_dir = OUT_PATH / model_name
    write_dir.mkdir(parents=True, exist_ok=True)
    (write_dir / "result.xyz").write_text("result", encoding="utf8")


@pytest.mark.slow
@pytest.mark.parametrize("mlip", [("not_run", None)])
def test_tmp_run_log_slow(mlip):
    """
    Run a fake calculation that is skipped.

    Parameters
    ----------
    mlip
        Name of model to use and model to get calculator.
    """
'''


PER_CASE_SCRIPT = '''
"""Temporary benchmark writing each case's results to its own directory."""

from __future__ import annotations

from pathlib import Path

import pytest

OUT_PATH = Path(r"{out_path}")

CALC_VERSION = 1


def RESULT_PATHS(params):
    """Get the results directory of one case."""
    return [OUT_PATH / params["system"]]


@pytest.mark.parametrize("system", ["A", "B"])
@pytest.mark.parametrize("mlip", [("model", None)])
def test_tmp_per_case(mlip, system):
    """Write a fake result for one system."""
    write_dir = OUT_PATH / system / mlip[0]
    write_dir.mkdir(parents=True, exist_ok=True)
    (write_dir / "result.xyz").write_text("result", encoding="utf8")
'''


def new_temporary_benchmark() -> None:
    """Create the temporary benchmark directory, clearing any left by a crash."""
    shutil.rmtree(TEMPORARY_BENCHMARK.parent, ignore_errors=True)
    TEMPORARY_BENCHMARK.mkdir(parents=True)


def read_run(out_path: Path, model_name: str) -> dict:
    """
    Read the most recent logged run for a model.

    Parameters
    ----------
    out_path
        Output directory of the benchmark.
    model_name
        Name of the model.

    Returns
    -------
    dict
        Only logged case, which the model must have run exactly one of.
    """
    cases = read_cases_json(out_path, model_name)
    assert len(cases) == 1, f"expected one case, got {sorted(cases)}"
    return next(iter(cases.values()))


def read_cases_json(out_path: Path, model_name: str) -> dict:
    """
    Read every case logged for a model, straight from its log files.

    Parameters
    ----------
    out_path
        Output directory of the benchmark.
    model_name
        Name of the model.

    Returns
    -------
    dict
        Most recent run of each case, keyed by case.
    """
    cases = {}
    for path in log_path(out_path, model_name).glob("*.json"):
        log = json.loads(path.read_text(encoding="utf8"))
        assert log["schema_version"] == SCHEMA_VERSION
        cases[log["case"]] = log["run"]
    return cases


@pytest.fixture
def benchmark(tmp_path):
    """
    Write a temporary benchmark into the calculations tree.

    The plugin only logs scripts within the calculations tree, so the benchmark
    cannot live in a temporary directory alone.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.

    Yields
    ------
    Path
        Output directory the temporary benchmark writes its logs to.
    """
    out_path = tmp_path / "outputs"
    new_temporary_benchmark()
    TEMPORARY_SCRIPT.write_text(
        BENCHMARK_SCRIPT.format(out_path=out_path), encoding="utf8"
    )
    try:
        yield out_path
    finally:
        shutil.rmtree(TEMPORARY_BENCHMARK.parent)


def run_benchmark(script: Path, *options: str) -> subprocess.CompletedProcess:
    """
    Run the temporary benchmark through pytest.

    Calculations are named ``calc_*.py``, so are passed to pytest by path rather
    than collected from a directory.

    Parameters
    ----------
    script
        Path to the benchmark script.
    *options
        Additional options passed to pytest.

    Returns
    -------
    subprocess.CompletedProcess
        Completed pytest run.
    """
    return subprocess.run(
        [sys.executable, "-m", "pytest", str(script), "-q", *options],
        cwd=CALCS_ROOT.parents[1],
        capture_output=True,
        text=True,
        check=False,
    )


def completed_skips(result: subprocess.CompletedProcess) -> int:
    """
    Count the calculations a run skipped as already completed.

    Parameters
    ----------
    result
        Completed pytest run, run with `-rs` so skips are summarised.

    Returns
    -------
    int
        Number of calculations skipped as already completed.
    """
    for line in result.stdout.splitlines():
        if "already completed" in line:
            return int(line.partition("[")[2].partition("]")[0])
    return 0


def test_benchmark_id():
    """Test identifying benchmarks from their script or directory."""
    script = CALCS_ROOT / "supramolecular" / "S30L" / "calc_S30L.py"
    assert benchmark_id(script) == "supramolecular/S30L"
    assert benchmark_id(script.parent) == "supramolecular/S30L"
    assert benchmark_id(CALCS_ROOT / "supramolecular") is None
    assert benchmark_id(Path("/elsewhere/calc_S30L.py")) is None


def test_calc_script():
    """Test locating the script a benchmark's calculations are defined in."""
    script = CALCS_ROOT / "supramolecular" / "S30L" / "calc_S30L.py"
    assert calc_script(script) == script
    assert calc_script(script.parent) == script
    assert calc_script(CALCS_ROOT / "supramolecular") is None


def test_every_benchmark_declares_a_version():
    """Test that each benchmark declares the version of its calculation protocol."""
    missing = [
        benchmark_id(script)
        for script in sorted(CALCS_ROOT.glob("*/*/calc_*.py"))
        if calc_protocol(script)["version"] is None
    ]
    assert not missing, (
        f"Benchmarks not declaring {CALC_VERSION_NAME}: {', '.join(missing)}"
    )


def test_newer_schema_ignored(tmp_path):
    """
    Test that a log written by a newer ml_peg is not misread.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    path, case, run = start_run(tmp_path, "model")
    end_run(path, case, run, "completed")

    log = json.loads(path.read_text(encoding="utf8"))
    log["schema_version"] = SCHEMA_VERSION + 1
    path.write_text(json.dumps(log), encoding="utf8")

    with pytest.warns(UserWarning, match="newer than"):
        assert read_cases(tmp_path, "model") == {}


def test_calc_protocol_undeclared(tmp_path):
    """
    Test reading a script that declares no version.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    script = tmp_path / "calc_nothing.py"
    script.write_text('"""Nothing."""\n', encoding="utf8")

    protocol = calc_protocol(script)
    assert protocol["version"] is None
    assert protocol["script_sha256"]

    # A script that cannot be read is reported without a digest
    assert calc_protocol(tmp_path / "calc_missing.py") == {
        "version": None,
        "script_sha256": None,
    }


def test_start_and_end_run(tmp_path):
    """
    Test that a run is logged as running until it is finished.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    path, case, run = start_run(tmp_path, "model", "category/test", {"pressure_idx": 2})
    # Without an explicit case, the parameters identify it
    assert case == "pressure_idx=2"

    run = read_run(tmp_path, "model")
    assert run["status"] == "running"
    assert run["benchmark"] == "category/test"
    assert run["params"] == {"pressure_idx": 2}
    assert run["finished"] is None

    end_run(path, case, run, "completed")

    run = read_run(tmp_path, "model")
    assert run["status"] == "completed"
    assert run["finished"] is not None
    assert run["duration_s"] >= 0


def test_case_id():
    """Test the key a run is logged under."""
    assert case_id() == DEFAULT_CASE
    assert case_id("test_x") == "test_x"
    # Parameters are ordered, so the key does not depend on how they were passed
    assert case_id(params={"b": 2, "a": 1}) == "a=1,b=2"
    # Both are kept, as two tests may share parameters, and one test may be run
    # with several
    assert case_id("test_x", {"a": 1}) == "test_x[a=1]"
    # Named, so the key does not depend on the order parameters were declared in
    assert case_id("test_x", {"b": 2, "a": 1}) == case_id("test_x", {"a": 1, "b": 2})

    # An object's default repr changes every run, so could never be resumed
    with pytest.raises(ValueError, match="different key each run"):
        case_id("test_x", {"a": object()})


def test_rerun_replaces_case(tmp_path):
    """
    Test that re-running a case replaces its result, rather than appending.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    for status in ("failed", "completed"):
        path, case, run = start_run(tmp_path, "model")
        end_run(path, case, run, status)

    cases = read_cases_json(tmp_path, "model")
    assert list(cases) == [DEFAULT_CASE]
    assert cases[DEFAULT_CASE]["status"] == "completed"


def test_skipped_rerun_keeps_completed(tmp_path):
    """
    Test that a re-run skipping at runtime does not erase a completed result.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    end_run(*start_run(tmp_path, "model"), "completed")
    completed = read_run(tmp_path, "model")

    end_run(*start_run(tmp_path, "model"), "skipped")
    assert read_run(tmp_path, "model") == completed

    # Any other outcome replaces it, without keeping the earlier run
    end_run(*start_run(tmp_path, "model"), "failed")
    run = read_run(tmp_path, "model")
    assert run["status"] == "failed"
    assert "previous" not in run


def test_cases_kept_separate(tmp_path):
    """
    Test that each case keeps its own result, rather than the last one winning.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    for index, status in enumerate(("failed", "failed", "completed")):
        path, case, run = start_run(tmp_path, "model", params={"compound": index})
        end_run(path, case, run, status)

    cases = read_cases(tmp_path, "model")
    assert [run["status"] for run in cases.values()] == [
        "failed",
        "failed",
        "completed",
    ]

    # The worst case is what the model is reported as, not the one that ran last
    states, example = summarise_cases(cases)
    assert states == Counter({"failed": 2, "completed": 1})
    assert example["params"] == {"compound": 0}


def test_end_run_finalises_its_own_case(tmp_path):
    """
    Test that overlapping runs of one model do not finalise each other.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    first, case_a, run_a = start_run(tmp_path, "model", params={"case": "a"})
    second, case_b, run_b = start_run(tmp_path, "model", params={"case": "b"})

    # Finished out of order, as concurrent runs would be
    end_run(first, case_a, run_a, "failed")
    end_run(second, case_b, run_b, "completed")

    cases = read_cases(tmp_path, "model")
    assert cases[case_a]["status"] == "failed"
    assert cases[case_b]["status"] == "completed"


def test_overlapping_attempts_keep_own_records(tmp_path):
    """
    Test that overlapping attempts at one case do not blend into one record.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    path, case, first = start_run(tmp_path, "model", options={"steps": 1})
    # A second job starts the same case before the first has finished
    _, _, second = start_run(tmp_path, "model", options={"steps": 2})

    # The record is the second attempt's, so only the first notices the overlap
    end_run(path, case, second, "failed")
    with pytest.warns(UserWarning, match="run by another job at the same time"):
        end_run(path, case, first, "completed")

    # Finalised last, so its results are the ones left on disk
    logged = read_cases(tmp_path, "model")[case]
    assert logged["status"] == "completed"
    # Its own options and start, rather than the other attempt's
    assert logged["options"] == {"steps": 1}
    assert logged["attempt"] == first["attempt"]
    assert logged["started"] == first["started"]


#: Logs one case, holding it open long enough for another process to overlap.
CONCURRENT_WORKER = """
import sys
import time
from pathlib import Path

from ml_peg.calcs.utils.run_log import end_run, start_run

out_path, case = Path(sys.argv[1]), sys.argv[2]
path, case, run = start_run(out_path, "model", "category/test", case=case)

# Both start before either finishes, as two scheduler jobs would
(out_path.parent / f"started_{case}").touch()
deadline = time.monotonic() + 60
while len(list(out_path.parent.glob("started_*"))) < 2:
    if time.monotonic() > deadline:
        sys.exit("other job never started")
    time.sleep(0.05)

end_run(path, case, run, "completed")
"""


def test_concurrent_cases_kept(tmp_path):
    """
    Test that jobs logging different cases of one model at once keep both.

    Each job read the model's whole log, changed its own case, and wrote it all
    back, so whichever finished last erased the other's record.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    worker = tmp_path / "worker.py"
    worker.write_text(CONCURRENT_WORKER, encoding="utf8")
    out_path = tmp_path / "outputs"

    jobs = [
        subprocess.Popen(
            [sys.executable, str(worker), str(out_path), f"case_{index}"],
            cwd=CALCS_ROOT.parents[1],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for index in range(2)
    ]
    outputs = [job.communicate(timeout=120) for job in jobs]

    for job, (_, stderr) in zip(jobs, outputs, strict=True):
        assert job.returncode == 0, stderr
        assert "No run to finalise" not in stderr

    cases = read_cases(out_path, "model")
    assert sorted(cases) == ["case_0", "case_1"]
    assert all(run["status"] == "completed" for run in cases.values())


def test_end_run_unknown_case(tmp_path):
    """
    Test that finalising a case that was never started is reported.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    path, _, run = start_run(tmp_path, "model")
    with pytest.warns(UserWarning, match="No run to finalise for 'absent'"):
        end_run(path, "absent", run, "completed")


def test_summarise_warnings():
    """Test that warning summaries are truncated but keep their total."""
    counts = Counter(
        {("UserWarning", f"message {index}"): index + 1 for index in range(30)}
    )
    summary = summarise_warnings(counts)

    assert summary["total"] == sum(counts.values())
    assert summary["n_unique"] == 30
    assert summary["truncated"]
    assert len(summary["messages"]) == MAX_UNIQUE_WARNINGS


def test_log_run_completed(tmp_path):
    """
    Test logging a calculation that pytest does not run directly.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    with catch_warnings(record=True) as recorded:
        simplefilter("always")
        with log_run(tmp_path, "model"):
            for index in range(4):
                warn(f"structure {index % 2} failed", stacklevel=2)

    # Warnings are counted without being swallowed
    assert len(recorded) == 4

    run = read_run(tmp_path, "model")
    assert run["status"] == "completed"
    assert run["warnings"]["total"] == 4
    assert run["warnings"]["n_unique"] == 2


def test_log_run_failed(tmp_path):
    """
    Test that a failing calculation is logged and still raises.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    # Warnings are still shown, as well as logged
    with pytest.raises(ValueError, match="bad structure"):
        with pytest.warns(UserWarning, match="before failing"):
            with log_run(tmp_path, "model"):
                warn("before failing", stacklevel=2)
                raise ValueError("bad structure")

    run = read_run(tmp_path, "model")
    assert run["status"] == "failed"
    assert run["warnings"]["total"] == 1
    assert run["error"]["type"] == "ValueError"
    assert run["error"]["message"] == "bad structure"
    assert "ValueError" in run["error"]["traceback"]


def test_log_run_interrupted(tmp_path):
    """
    Test that an interrupted calculation is reported incomplete, not failed.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    with pytest.raises(KeyboardInterrupt):
        with log_run(tmp_path, "model"):
            raise KeyboardInterrupt

    cases = read_cases(tmp_path, "model")
    assert read_run(tmp_path, "model")["status"] == "running"
    assert describe_run(cases)[0] == "incomplete"


@pytest.mark.parametrize("umask", [0o022, 0o002, 0o077])
def test_log_permissions_follow_umask(tmp_path, monkeypatch, umask):
    """
    Test that logs are as readable as any other file written alongside them.

    Logs were readable by their owner alone, so anyone else sharing a group
    directory saw every calculation as never run.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    monkeypatch
        Pytest monkeypatch fixture.
    umask
        File creation mask to write under.
    """
    from ml_peg.calcs.utils import run_log

    # Read once on import, so set to match
    monkeypatch.setattr(run_log, "UMASK", umask)
    previous = os.umask(umask)
    try:
        path, case, run = start_run(tmp_path, "model")
        end_run(path, case, run, "completed")
        ordinary = tmp_path / "ordinary.txt"
        ordinary.write_text("", encoding="utf8")
    finally:
        os.umask(previous)

    assert stat.S_IMODE(path.stat().st_mode) == stat.S_IMODE(ordinary.stat().st_mode)


def test_plugin_logs_outcomes(benchmark):
    """
    Test that calculations run through pytest are logged without opting in.

    Parameters
    ----------
    benchmark
        Output directory of the temporary benchmark.
    """
    result = run_benchmark(TEMPORARY_SCRIPT)
    assert "1 failed, 2 passed" in result.stdout

    assert read_run(benchmark, "passes")["status"] == "completed"

    failed = read_run(benchmark, "fails")
    assert failed["status"] == "failed"
    assert failed["error"]["type"] == "RuntimeError"
    assert failed["error"]["message"] == "CUDA out of memory"

    # Repeated warnings are counted, as they record partial failures
    warns = read_run(benchmark, "warns")
    assert warns["status"] == "completed"
    assert warns["warnings"]["total"] == 5
    assert warns["warnings"]["n_unique"] == 2

    # A calculation that never ran has no log, rather than a logged outcome
    assert not log_path(benchmark, "not_run").exists()


#: Benchmark interrupted part way, as by Ctrl-C.
INTERRUPTED_SCRIPT = '''
"""Temporary benchmark that is interrupted."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

OUT_PATH = Path(r"{out_path}")

CALC_VERSION = 1


@pytest.mark.parametrize("model_name", ["model"])
def test_tmp_interrupted(model_name):
    """
    Run a fake calculation that is interrupted.

    Parameters
    ----------
    model_name
        Name of model to use.
    """
    raise KeyboardInterrupt
'''


def test_plugin_interrupted(tmp_path):
    """
    Test that a calculation interrupted under pytest is reported incomplete.

    No phase reports an outcome when a run is interrupted, which was taken to
    mean it failed, recording a failure with no error to explain it.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    out_path = tmp_path / "outputs"
    new_temporary_benchmark()
    TEMPORARY_SCRIPT.write_text(
        INTERRUPTED_SCRIPT.format(out_path=out_path), encoding="utf8"
    )
    try:
        run_benchmark(TEMPORARY_SCRIPT)
        cases = read_cases(out_path, "model")
    finally:
        shutil.rmtree(TEMPORARY_BENCHMARK.parent)

    assert cases["test_tmp_interrupted"]["status"] == "running"
    assert "error" not in cases["test_tmp_interrupted"]
    assert describe_run(cases)[0] == "incomplete"


TEARDOWN_SCRIPT = '''
"""Temporary benchmark that fails, then fails again in teardown."""

from __future__ import annotations

import pytest

CALC_VERSION = 1


@pytest.fixture
def cleanup():
    """Fail while tearing down."""
    yield
    raise OSError("teardown failed")


@pytest.mark.parametrize("model_name", ["model"])
def test_tmp_teardown(model_name, cleanup):
    """
    Run a fake calculation that fails.

    Parameters
    ----------
    model_name
        Name of the model.
    cleanup
        Fixture failing in teardown.
    """
    raise RuntimeError("calculation failed")
'''


def test_plugin_keeps_first_error(benchmark):
    """
    Test that a teardown error does not replace the error that caused a failure.

    Parameters
    ----------
    benchmark
        Output directory of the temporary benchmark.
    """
    TEMPORARY_SCRIPT.write_text(TEARDOWN_SCRIPT, encoding="utf8")
    run_benchmark(TEMPORARY_SCRIPT)

    run = read_run(TEMPORARY_BENCHMARK / "outputs", "model")
    assert run["status"] == "failed"
    assert run["error"]["message"] == "calculation failed"


def test_plugin_records_environment(benchmark):
    """
    Test that logs identify the code and model a calculation ran with.

    Parameters
    ----------
    benchmark
        Output directory of the temporary benchmark.
    """
    run_benchmark(TEMPORARY_SCRIPT)
    run = read_run(benchmark, "passes")

    assert run["benchmark"] == "tmp_run_log_category/tmp_run_log_test"
    assert run["model"] == "passes"
    assert run["environment"]["ml_peg_version"]
    # Records the protocol the results were produced by, to detect re-runs needed
    assert run["protocol"]["version"] == 3
    assert run["protocol"]["script_sha256"]
    assert run["environment"]["packages"]["ase"]
    # Unknown models are logged without a configuration digest
    assert run["model_config"] == {
        "name": "passes",
        "config": None,
        "config_sha256": None,
    }


def test_run_git_takes_no_locks(monkeypatch):
    """
    Test that reading the repository cannot lock it against anything else.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    """
    commands = []

    def record(args, **kwargs):
        """
        Record a command rather than running it.

        Parameters
        ----------
        args
            Command that would have been run.
        **kwargs
            Unused arguments to `subprocess.run`.

        Returns
        -------
        subprocess.CompletedProcess
            Result of a command that produced nothing.
        """
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(subprocess, "run", record)

    # `git status` writes a refreshed index unless told not to, so would take the
    # index lock of the repository the calculation is running from
    _run_git("status", "--porcelain")
    assert commands == [("git", "--no-optional-locks", "status", "--porcelain")]


def test_dirty_ignores_untracked(monkeypatch):
    """
    Test that results written into the working tree are not read as changes.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    """
    commands = []

    def record(*args):
        """
        Record a git command rather than running it.

        Parameters
        ----------
        *args
            Arguments that would have been passed to git.

        Returns
        -------
        str
            Output of a command that found nothing.
        """
        commands.append(args)
        return "commit" if args[0] == "rev-parse" else ""

    monkeypatch.setattr(calcs_run_log, "_run_git", record)
    calcs_run_log._static_environment.cache_clear()
    try:
        assert calcs_run_log._static_environment()["git_dirty"] is False
    finally:
        calcs_run_log._static_environment.cache_clear()

    # Benchmarks write their outputs into the working tree, so every run would
    # otherwise record itself as dirty
    assert ("status", "--porcelain", "--untracked-files=no") in commands


def test_module_version():
    """Test resolving versions for modules named differently to their packages."""
    from importlib.metadata import version

    # ase is imported and distributed under the same name
    assert _module_version("ase.io") == version("ase")
    # yaml is imported as yaml, but distributed as PyYAML, as mace is as mace-torch
    assert _module_version("yaml") == version("PyYAML")

    assert _module_version("not_an_installed_module") is None
    assert _module_version("") is None


#: Benchmark parametrised over more than the model, as many real ones are, where
#: the case that runs last succeeds and the earlier ones do not.
MULTI_CASE_SCRIPT = '''
"""Temporary benchmark parametrised over a compound as well as a model."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

OUT_PATH = Path(r"{out_path}")

CALC_VERSION = 3


@pytest.mark.parametrize("compound", ["c1", "c2", "c3"])
@pytest.mark.parametrize("model_name", ["model"])
def test_tmp_multi_case(model_name, compound):
    """
    Run a fake calculation that fails for every compound but the last.

    Parameters
    ----------
    model_name
        Name of model to use.
    compound
        Compound to run for.
    """
    if compound != "c3":
        raise RuntimeError(f"{{compound}} blew up")


@pytest.mark.parametrize("model_name", ["model"])
def test_tmp_other_function(model_name):
    """
    Run a second calculation for the same model, as some benchmarks do.

    Parameters
    ----------
    model_name
        Name of model to use.
    """
'''


@pytest.fixture
def multi_case_benchmark(tmp_path):
    """
    Write a temporary benchmark parametrised over more than the model.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.

    Yields
    ------
    Path
        Output directory the temporary benchmark writes its logs to.
    """
    out_path = tmp_path / "outputs"
    new_temporary_benchmark()
    TEMPORARY_SCRIPT.write_text(
        MULTI_CASE_SCRIPT.format(out_path=out_path), encoding="utf8"
    )
    try:
        yield out_path
    finally:
        shutil.rmtree(TEMPORARY_BENCHMARK.parent)


def test_plugin_logs_each_case(multi_case_benchmark):
    """
    Test that each parametrised case is logged separately.

    A benchmark parametrised over more than the model runs several cases per
    model. Logging them together would let the case that ran last decide the
    outcome, hiding the earlier ones that failed.

    Parameters
    ----------
    multi_case_benchmark
        Output directory of the temporary benchmark.
    """
    run_benchmark(TEMPORARY_SCRIPT)
    cases = read_cases(multi_case_benchmark, "model")

    # Keyed by test function, so the second is kept apart from the first, and by
    # named parameters, which do not include the model the log is already per
    assert sorted(cases) == [
        "test_tmp_multi_case[compound=c1]",
        "test_tmp_multi_case[compound=c2]",
        "test_tmp_multi_case[compound=c3]",
        "test_tmp_other_function",
    ]
    assert cases["test_tmp_multi_case[compound=c1]"]["status"] == "failed"
    assert cases["test_tmp_multi_case[compound=c3]"]["status"] == "completed"

    # The model is reported by its worst case, not the one that finished last
    states, _ = summarise_cases(cases)
    assert states == Counter({"failed": 2, "completed": 2})


#: Benchmark parametrised the way most are, over (name, model) pairs, whose ids
#: pytest numbers by position rather than naming.
POSITIONAL_SCRIPT = '''
"""Temporary benchmark parametrised over pairs, as most benchmarks are."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ml_peg.models import run_mock

OUT_PATH = Path(r"{out_path}")

MODELS = {{"model": None}}
if run_mock:
    MODELS = {{"mock": None, **MODELS}}


@pytest.mark.parametrize("mlip", MODELS.items())
def test_tmp_positional(mlip):
    """
    Run a fake calculation.

    Parameters
    ----------
    mlip
        Name of model to use and model to get calculator.
    """
'''


@pytest.fixture
def positional_benchmark(tmp_path):
    """
    Write a temporary benchmark parametrised over (name, model) pairs.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.

    Yields
    ------
    Path
        Output directory the temporary benchmark writes its logs to.
    """
    out_path = tmp_path / "outputs"
    new_temporary_benchmark()
    TEMPORARY_SCRIPT.write_text(
        POSITIONAL_SCRIPT.format(out_path=out_path), encoding="utf8"
    )
    try:
        yield out_path
    finally:
        shutil.rmtree(TEMPORARY_BENCHMARK.parent)


def test_case_survives_changing_models(positional_benchmark):
    """
    Test that a case keeps its key when the set of models run changes.

    Pytest numbers parameters it cannot name, so adding the mock model shifted
    a model from "mlip0" to "mlip1", which logged the same calculation under a
    new key and re-ran work already completed.

    Parameters
    ----------
    positional_benchmark
        Output directory of the temporary benchmark.
    """
    run_benchmark(TEMPORARY_SCRIPT)
    without_mock = sorted(read_cases(positional_benchmark, "model"))

    run_benchmark(TEMPORARY_SCRIPT, "--run-mock")
    with_mock = sorted(read_cases(positional_benchmark, "model"))

    assert without_mock == ["test_tmp_positional"]
    assert with_mock == without_mock


def test_skip_completed(benchmark):
    """
    Test resuming a run, skipping only what has already completed.

    Parameters
    ----------
    benchmark
        Output directory of the temporary benchmark.
    """
    run_benchmark(TEMPORARY_SCRIPT)

    resumed = run_benchmark(TEMPORARY_SCRIPT, "--skip-completed", "-rs")
    # The two that completed are skipped, and the one that failed is retried
    assert "SKIPPED [2] " in resumed.stdout
    assert "already completed" in resumed.stdout
    assert "1 failed" in resumed.stdout


def test_skip_completed_reruns_deleted_outputs(benchmark):
    """
    Test that a calculation whose results were all deleted is run again.

    A log records that a calculation ran, not that its results survived.
    Deleting only some results is not detected, so the run log should be
    deleted alongside any results removed by hand.

    Parameters
    ----------
    benchmark
        Output directory of the temporary benchmark.
    """
    run_benchmark(TEMPORARY_SCRIPT)
    (benchmark / "passes" / "result.xyz").unlink()

    resumed = run_benchmark(TEMPORARY_SCRIPT, "--skip-completed", "-rs")
    # Only the model whose results survived is skipped
    assert "SKIPPED [1] " in resumed.stdout
    assert "already completed" in resumed.stdout
    assert (benchmark / "passes" / "result.xyz").is_file()


def test_skip_completed_reruns_superseded_protocol(benchmark):
    """
    Test that a protocol bump re-runs calculations that had completed.

    Parameters
    ----------
    benchmark
        Output directory of the temporary benchmark.
    """
    run_benchmark(TEMPORARY_SCRIPT)

    TEMPORARY_SCRIPT.write_text(
        BENCHMARK_SCRIPT.format(out_path=benchmark).replace(
            "CALC_VERSION = 3", "CALC_VERSION = 4"
        ),
        encoding="utf8",
    )
    resumed = run_benchmark(TEMPORARY_SCRIPT, "--skip-completed", "-rs")

    # Results from a superseded protocol are not worth keeping, so none are skipped
    assert "already completed" not in resumed.stdout
    assert "1 failed, 2 passed" in resumed.stdout


def test_skip_completed_follows_models_file(benchmark, tmp_path):
    """
    Test that resuming judges results by the models file it is given.

    Parameters
    ----------
    benchmark
        Output directory of the temporary benchmark.
    tmp_path
        Pytest temporary directory fixture.
    """

    def define(name: str, checkpoint: str) -> Path:
        """
        Write a models file defining the benchmark's model.

        Parameters
        ----------
        name
            Name of the file, as files are cached once read.
        checkpoint
            Checkpoint the model is defined to load.

        Returns
        -------
        Path
            Path to the models file.
        """
        path = tmp_path / f"{name}.yml"
        path.write_text(
            yaml.safe_dump(
                {"passes": {"module": "fake", "kwargs": {"model": checkpoint}}}
            ),
            encoding="utf8",
        )
        return path

    original = define("original", "medium")
    run_benchmark(TEMPORARY_SCRIPT, "--models-file", str(original))

    # Only `passes` and `warns` complete, and only `passes` is defined in the
    # models file, so it is the one a changed definition re-runs
    same = define("same", "medium")
    resumed = run_benchmark(
        TEMPORARY_SCRIPT, "--models-file", str(same), "--skip-completed", "-rs"
    )
    assert completed_skips(resumed) == 2

    # A different checkpoint under the same name is a different calculation, even
    # though the file the results were logged against still exists
    changed = define("changed", "large")
    rerun = run_benchmark(
        TEMPORARY_SCRIPT, "--models-file", str(changed), "--skip-completed", "-rs"
    )
    assert completed_skips(rerun) == 1


def test_plugin_disabled(benchmark):
    """
    Test that logging can be turned off.

    Parameters
    ----------
    benchmark
        Output directory of the temporary benchmark.
    """
    run_benchmark(TEMPORARY_SCRIPT, "--no-run-log")
    # Results are still written, but nothing is logged
    assert (benchmark / "passes" / "result.xyz").is_file()
    assert not list(benchmark.rglob(RUN_LOG_DIR))


#: Benchmark logging itself via log_run, as mlipx benchmarks do from a dvc subprocess.
LOG_RUN_SCRIPT = '''
"""Temporary benchmark logging itself, rather than through the plugin."""

from __future__ import annotations

from pathlib import Path

from ml_peg.calcs.utils.run_log import log_run

OUT_PATH = Path(r"{out_path}")

CALC_VERSION = 3


def test_tmp_log_run():
    """Run a fake calculation that logs itself."""
    with log_run(OUT_PATH, "node", "tmp_run_log_category/tmp_run_log_test"):
        pass
'''


@pytest.fixture
def log_run_benchmark(tmp_path):
    """
    Write a temporary benchmark that logs itself, rather than through the plugin.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.

    Yields
    ------
    Path
        Output directory the temporary benchmark writes its logs to.
    """
    out_path = tmp_path / "outputs"
    new_temporary_benchmark()
    TEMPORARY_SCRIPT.write_text(
        LOG_RUN_SCRIPT.format(out_path=out_path), encoding="utf8"
    )
    try:
        yield out_path
    finally:
        shutil.rmtree(TEMPORARY_BENCHMARK.parent)


def test_log_run_disabled_by_option(log_run_benchmark):
    """
    Test that --no-run-log turns off logging that benchmarks do themselves.

    The plugin is not loaded into the subprocess dvc runs mlipx benchmarks in, so
    the option has to reach `log_run` rather than only the plugin.

    Parameters
    ----------
    log_run_benchmark
        Output directory of the temporary benchmark.
    """
    assert run_benchmark(TEMPORARY_SCRIPT).returncode == 0
    assert log_path(log_run_benchmark, "node").exists()

    shutil.rmtree(log_run_benchmark)
    assert run_benchmark(TEMPORARY_SCRIPT, "--no-run-log").returncode == 0
    assert not log_run_benchmark.exists()


def test_log_run_disabled_by_environment(tmp_path, monkeypatch):
    """
    Test that logging can be turned off for a process that pytest does not run.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    monkeypatch
        Pytest monkeypatch fixture.
    """
    monkeypatch.setenv(DISABLE_ENV_VAR, "1")
    assert logging_disabled()
    with log_run(tmp_path, "model", "category/test"):
        pass
    assert not log_path(tmp_path, "model").exists()

    # Warnings and exceptions are still left to propagate untouched
    with pytest.warns(UserWarning, match="still warned"):
        with log_run(tmp_path, "model", "category/test"):
            warn("still warned", stacklevel=2)
    with pytest.raises(RuntimeError, match="still raised"):
        with log_run(tmp_path, "model", "category/test"):
            raise RuntimeError("still raised")
    assert not log_path(tmp_path, "model").exists()

    monkeypatch.setenv(DISABLE_ENV_VAR, "0")
    assert not logging_disabled()


def test_skip_completed_result_paths(benchmark):
    """
    Test resuming a benchmark that groups results outside ``OUT_PATH/<model>``.

    Parameters
    ----------
    benchmark
        Output directory of the temporary benchmark.
    """
    TEMPORARY_SCRIPT.write_text(
        BENCHMARK_SCRIPT.format(out_path=benchmark)
        .replace(
            "CALC_VERSION = 3",
            'CALC_VERSION = 3\nRESULT_PATHS = [OUT_PATH / "group"]',
        )
        .replace(
            "write_dir = OUT_PATH / model_name",
            'write_dir = OUT_PATH / "group" / model_name',
        ),
        encoding="utf8",
    )
    run_benchmark(TEMPORARY_SCRIPT)
    assert (benchmark / "group" / "passes" / "result.xyz").is_file()

    resumed = run_benchmark(TEMPORARY_SCRIPT, "--skip-completed", "-rs")
    assert "SKIPPED [2] " in resumed.stdout

    (benchmark / "group" / "passes" / "result.xyz").unlink()
    resumed = run_benchmark(TEMPORARY_SCRIPT, "--skip-completed", "-rs")
    assert "SKIPPED [1] " in resumed.stdout


#: Benchmark logging itself from a subprocess, as dvc runs mlipx benchmarks.
SUBPROCESS_SCRIPT = '''
"""Temporary benchmark logging itself from a subprocess."""

from __future__ import annotations

import subprocess
import sys

CALC_VERSION = 3

CODE = """
from ml_peg.calcs.utils.run_log import log_run
with log_run(r"{out_path}", "node", "tmp_run_log_category/tmp_run_log_test"):
    pass
"""


def test_tmp_subprocess(tmp_path):
    """
    Run a fake calculation that logs itself from another directory.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    subprocess.run([sys.executable, "-c", CODE], check=True, cwd=tmp_path)
'''


def test_models_file_reaches_subprocess(tmp_path):
    """
    Test that a subprocess judges its model against the file passed in.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    out_path = tmp_path / "outputs"
    models_file = tmp_path / "custom.yml"
    models_file.write_text("node:\n  module: custom\n", encoding="utf8")
    new_temporary_benchmark()
    TEMPORARY_SCRIPT.write_text(
        SUBPROCESS_SCRIPT.format(out_path=out_path), encoding="utf8"
    )
    try:
        # Relative, so it only resolves from where pytest runs
        relative = os.path.relpath(models_file, CALCS_ROOT.parents[1])
        result = run_benchmark(TEMPORARY_SCRIPT, "--models-file", relative)
        assert result.returncode == 0, result.stdout
    finally:
        shutil.rmtree(TEMPORARY_BENCHMARK.parent)

    model = read_run(out_path, "node")["model_config"]
    assert model["models_file"] == str(models_file.resolve())
    assert model["module"] == "custom"


def test_model_config_ignores_metadata(tmp_path):
    """
    Test that only fields affecting results mark a model's results stale.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """

    def define(name: str, **fields) -> Path:
        """
        Write a models file defining one model.

        Parameters
        ----------
        name
            Name of the file, as files are cached once read.
        **fields
            Fields to define the model with.

        Returns
        -------
        Path
            Path to the models file.
        """
        path = tmp_path / f"{name}.yml"
        path.write_text(yaml.safe_dump({"model": fields}), encoding="utf8")
        return path

    original = define("original", module="mace", kwargs={"a": 1}, device="cpu")
    run = {"model": "model", "model_config": model_config("model", original)}

    metadata = define(
        "metadata", module="mace", kwargs={"a": 1}, device="cuda", datasets=["x"]
    )
    assert stale_reasons(run, metadata) == []

    changed = define("changed", module="mace", kwargs={"a": 2}, device="cpu")
    # The field responsible is named, so it can be checked without re-running
    assert stale_reasons(run, changed) == [
        "model definition changed (kwargs.a: 1 -> 2)"
    ]

    removed = tmp_path / "removed.yml"
    removed.write_text(yaml.safe_dump({"other": {"module": "mace"}}), encoding="utf8")
    assert stale_reasons(run, removed) == ["model no longer defined"]


def test_symmetrix_backend_is_performance_only(monkeypatch):
    """Switching inference backend preserves results and records the override."""
    from ml_peg.models import BACKEND_ENV_VAR

    name = "mace-mp-0b3"
    monkeypatch.setenv(BACKEND_ENV_VAR, "native")
    native = model_config(name)
    monkeypatch.setenv(BACKEND_ENV_VAR, "symmetrix")
    accelerated = model_config(name)
    assert accelerated["config"]["backend"] == "symmetrix"
    assert accelerated["config_sha256"] == native["config_sha256"]
    assert stale_reasons({"model": name, "model_config": native}) == []


def test_model_config_records_settings(tmp_path):
    """
    Test that settings which do not change results are recorded, not hashed.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """

    def define(name: str, **fields) -> Path:
        """
        Write a models file defining one model.

        Parameters
        ----------
        name
            Name of the file, as files are cached once read.
        **fields
            Fields to define the model with.

        Returns
        -------
        Path
            Path to the models file.
        """
        path = tmp_path / f"{name}.yml"
        path.write_text(yaml.safe_dump({"model": fields}), encoding="utf8")
        return path

    original = define(
        "original",
        module="mace",
        device="cpu",
        kwargs={"model": "medium", "enable_cueq": False},
        performance_kwargs=["enable_cueq"],
    )
    logged = model_config("model", original)
    run = {"model": "model", "model_config": logged}

    # Recorded whole, so what a run was configured with can still be checked
    assert logged["config"]["device"] == "cpu"
    assert logged["config"]["kwargs"]["enable_cueq"] is False

    faster = define(
        "faster",
        module="mace",
        device="cuda",
        kwargs={"model": "medium", "enable_cueq": True},
        performance_kwargs=["enable_cueq"],
    )
    assert stale_reasons(run, faster) == []

    # The same kwarg does invalidate results while it is not declared
    undeclared = define(
        "undeclared",
        module="mace",
        device="cpu",
        kwargs={"model": "medium", "enable_cueq": True},
    )
    assert stale_reasons(run, undeclared) == [
        "model definition changed (kwargs.enable_cueq: false -> true)"
    ]


def test_explicit_null_is_a_change(tmp_path):
    """
    Test that setting a field to null counts, though no value is replaced.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    before = tmp_path / "unset.yml"
    before.write_text(
        yaml.safe_dump({"model": {"module": "fair", "kwargs": {"model": "uma"}}}),
        encoding="utf8",
    )
    run = {"model": "model", "model_config": model_config("model", before)}

    # A default a calculation pops is not the same as it being set to null
    after = tmp_path / "null.yml"
    after.write_text(
        yaml.safe_dump(
            {"model": {"module": "fair", "kwargs": {"model": "uma", "settings": None}}}
        ),
        encoding="utf8",
    )
    assert stale_reasons(run, after) == ["model definition changed"]


def test_environment_not_shared_between_runs(tmp_path, monkeypatch):
    """
    Test that finalising a run does not alter what later runs record.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    monkeypatch
        Pytest monkeypatch fixture.
    """
    monkeypatch.setattr(calcs_run_log, "_device", lambda: "cuda:0")
    path, case, run = start_run(tmp_path, "model", params={"index": 0})
    end_run(path, case, run, "completed")

    # The device is only known once a calculation has run, so a run that has
    # merely started must not claim one, let alone another run's
    monkeypatch.setattr(calcs_run_log, "_device", lambda: None)
    _, _, started = start_run(tmp_path, "model", params={"index": 1})
    assert "device" not in started["environment"]


def test_performance_kwargs_apply_to_past_runs(tmp_path):
    """
    Test that declaring a kwarg as performance-only clears results logged before.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    before = tmp_path / "before.yml"
    before.write_text(
        yaml.safe_dump({"model": {"module": "mace", "kwargs": {"enable_cueq": False}}}),
        encoding="utf8",
    )
    run = {"model": "model", "model_config": model_config("model", before)}

    after = tmp_path / "after.yml"
    after.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "module": "mace",
                    "kwargs": {"enable_cueq": True},
                    "performance_kwargs": ["enable_cueq"],
                }
            }
        ),
        encoding="utf8",
    )
    # Judged by the current declaration, so the run logged before it is not stale
    assert stale_reasons(run, after) == []


def test_default_models_file_change_seen(tmp_path, monkeypatch):
    """
    Test that changing the default models file is not hidden by the cache.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    monkeypatch
        Pytest monkeypatch fixture.
    """
    from ml_peg import models
    from ml_peg.models.get_models import _load_models_yaml

    first, second = tmp_path / "first.yml", tmp_path / "second.yml"
    first.write_text(yaml.safe_dump({"a": {}}), encoding="utf8")
    second.write_text(yaml.safe_dump({"b": {}}), encoding="utf8")

    monkeypatch.setattr(models, "models_file", first)
    assert list(_load_models_yaml()) == ["a"]
    monkeypatch.setattr(models, "models_file", second)
    assert list(_load_models_yaml()) == ["b"]


def test_unwritable_log_warns(tmp_path):
    """
    Test that failing to write a log warns rather than stopping the calculation.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    # A file where the log directory should be, so it cannot be created
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / RUN_LOG_DIR).write_text("", encoding="utf8")

    with pytest.warns(UserWarning, match="Could not write run log"):
        with log_run(tmp_path, "model"):
            pass


#: Option a benchmark records rather than parametrising.
OPTION_CONFTEST = """
def pytest_addoption(parser):
    parser.addoption("--tmp-factor", action="store", default=1.0, type=float)
"""


def test_d3_backend_does_not_invalidate_results(benchmark):
    """Record the selected backend while allowing a different one on resume."""
    run_benchmark(TEMPORARY_SCRIPT, "--d3-backend", "nvalchemi")
    run = read_run(benchmark, "passes")
    assert run["environment"]["d3_backend"] == "nvalchemi"
    resumed = run_benchmark(
        TEMPORARY_SCRIPT, "--d3-backend", "torch-dftd", "--skip-completed", "-rs"
    )
    assert completed_skips(resumed) == 2, resumed.stdout


def test_logged_options(benchmark):
    """
    Test that options named in ``LOGGED_OPTIONS`` are recorded and resumed by.

    Parameters
    ----------
    benchmark
        Output directory of the temporary benchmark.
    """
    (TEMPORARY_BENCHMARK / "conftest.py").write_text(OPTION_CONFTEST, encoding="utf8")
    TEMPORARY_SCRIPT.write_text(
        BENCHMARK_SCRIPT.format(out_path=benchmark).replace(
            "CALC_VERSION = 3", 'CALC_VERSION = 3\nLOGGED_OPTIONS = ("--tmp-factor",)'
        ),
        encoding="utf8",
    )
    run_benchmark(TEMPORARY_SCRIPT, "--tmp-factor", "0.5")
    assert read_run(benchmark, "passes")["options"] == {"--tmp-factor": 0.5}

    same = run_benchmark(
        TEMPORARY_SCRIPT, "--tmp-factor", "0.5", "--skip-completed", "-rs"
    )
    assert "SKIPPED [2] " in same.stdout
    assert "already completed" in same.stdout

    # A run made with another value is not what is being asked for
    default = run_benchmark(TEMPORARY_SCRIPT, "--skip-completed", "-rs")
    assert "already completed" not in default.stdout


def test_skip_completed_reruns_only_the_case_with_deleted_outputs(tmp_path):
    """
    Test that per-case result paths rerun only the case whose results went.

    With one results directory per system, deleting one system's results must not
    rerun the others.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    out_path = tmp_path / "outputs"
    new_temporary_benchmark()
    TEMPORARY_SCRIPT.write_text(
        PER_CASE_SCRIPT.format(out_path=out_path), encoding="utf8"
    )
    try:
        run_benchmark(TEMPORARY_SCRIPT)
        shutil.rmtree(out_path / "B")
        resumed = run_benchmark(TEMPORARY_SCRIPT, "--skip-completed", "-rs")
        assert "SKIPPED [1] " in resumed.stdout
        assert "1 passed" in resumed.stdout
        assert (out_path / "B" / "model" / "result.xyz").is_file()
    finally:
        shutil.rmtree(TEMPORARY_BENCHMARK.parent)
