"""Test reporting the state of logged calculations."""

from __future__ import annotations

from collections import Counter
import json
from re import search, sub
import shutil

import pytest
from typer.testing import CliRunner
import yaml

from ml_peg.analysis.utils.run_log import model_run_states
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.utils.run_log import (
    DEFAULT_CASE,
    calc_protocol,
    case_path,
    collect_runs,
    end_run,
    format_error,
    is_stale,
    model_config,
    read_cases,
    stale_reasons,
    start_run,
)
from ml_peg.cli.cli import app, describe_run, format_duration, format_timestamp
from ml_peg.models import get_models

#: Benchmark written into the calculations tree, as only those are reported.
TEMPORARY_BENCHMARK = CALCS_ROOT / "tmp_status_category" / "tmp_status_test"
BENCHMARK_ID = "tmp_status_category/tmp_status_test"
SCRIPT = TEMPORARY_BENCHMARK / "calc_tmp_status_test.py"

runner = CliRunner()


@pytest.fixture
def fake_model_names(monkeypatch):
    """
    Replace the defined models with three fake models, one of which is never run.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    """

    def get_model_names(models=None, filepath=None):
        """
        Get fake model names.

        Parameters
        ----------
        models
            Models to select, as a comma-separated list. Default is `None`,
            corresponding to all models.
        filepath
            Unused path to model definitions.

        Returns
        -------
        list[str]
            Selected model names, in the order they are defined.
        """
        all_models = ["model_1", "model_2", "model_3"]
        if models is None:
            return all_models
        selected = set(models.split(","))
        return [model for model in all_models if model in selected]

    monkeypatch.setattr(get_models, "get_model_names", get_model_names)


@pytest.fixture
def logged_runs(fake_model_names):
    """
    Log one run in each state for a temporary benchmark.

    Parameters
    ----------
    fake_model_names
        Fixture replacing the defined models with three fake models.

    Yields
    ------
    Path
        Output directory the temporary benchmark logged its runs to.
    """
    # Cleared first, in case a crashed run left it behind
    shutil.rmtree(TEMPORARY_BENCHMARK.parent, ignore_errors=True)
    TEMPORARY_BENCHMARK.mkdir(parents=True)
    write_script(version=1)
    out_path = TEMPORARY_BENCHMARK / "outputs"

    end_run(
        *start_run(out_path, "model_1", BENCHMARK_ID),
        "completed",
        warning_counts=Counter({("UserWarning", "system 3 failed"): 7}),
    )
    end_run(
        *start_run(out_path, "model_2", BENCHMARK_ID),
        "failed",
        format_error("RuntimeError", "CUDA out of memory"),
    )
    # Left as running, as a calculation killed by its scheduler would be
    start_run(out_path, "removed_model", BENCHMARK_ID)

    try:
        yield out_path
    finally:
        shutil.rmtree(TEMPORARY_BENCHMARK.parent)
        calc_protocol.cache_clear()


def write_script(version: int) -> None:
    """
    Write the temporary benchmark, declaring a protocol version.

    Parameters
    ----------
    version
        Protocol version to declare.
    """
    SCRIPT.write_text(
        '"""Temporary benchmark used to test status reporting."""\n\n'
        f"CALC_VERSION = {version}\n",
        encoding="utf8",
    )
    # Protocols are cached by path, which each test writes afresh
    calc_protocol.cache_clear()


def status(*options: str) -> str:
    """
    Run the status command.

    Parameters
    ----------
    *options
        Options passed to the command.

    Returns
    -------
    str
        Output of the command, with the table's borders and layout removed.
    """
    result = runner.invoke(app, ["status", *options], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    # Strip box drawing characters, so rows can be matched as plain text
    return " ".join(sub(r"[─-╿]", " ", result.output).split())


def test_read_cases(tmp_path):
    """
    Test reading back logged cases.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    assert read_cases(tmp_path, "model") == {}

    end_run(*start_run(tmp_path, "model", params={"index": 0}), "failed")
    end_run(*start_run(tmp_path, "model", params={"index": 1}), "completed")

    cases = read_cases(tmp_path, "model")
    assert list(cases) == ["index=0", "index=1"]
    assert cases["index=0"]["status"] == "failed"


def test_collect_runs(logged_runs):
    """
    Test collecting the most recent run of each model.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    runs = collect_runs(test="tmp_status_test")
    assert list(runs) == [BENCHMARK_ID]

    models = runs[BENCHMARK_ID]
    # Defined models are listed first, then any that have been run since removed
    assert list(models) == ["model_1", "model_2", "model_3", "removed_model"]
    assert models["model_1"][DEFAULT_CASE]["status"] == "completed"
    assert models["model_2"][DEFAULT_CASE]["status"] == "failed"
    assert models["removed_model"][DEFAULT_CASE]["status"] == "running"
    # A model that has never been run has no cases at all
    assert models["model_3"] == {}


def test_collect_runs_selects_models(logged_runs):
    """
    Test that collection is restricted to the requested models.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    runs = collect_runs(test="tmp_status_test", models="model_2")
    assert list(runs[BENCHMARK_ID]) == ["model_2"]


def test_collect_runs_selects_removed_model(logged_runs):
    """
    Test that a model that has been run, but since removed, can still be selected.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    runs = collect_runs(test="tmp_status_test", models="removed_model")
    assert list(runs[BENCHMARK_ID]) == ["removed_model"]


def test_collect_runs_strips_model_names(logged_runs):
    """
    Test that spaces after the commas separating model names are ignored.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    runs = collect_runs(test="tmp_status_test", models="model_2, removed_model")
    assert list(runs[BENCHMARK_ID]) == ["model_2", "removed_model"]


def test_collect_runs_warns_unknown_model(logged_runs):
    """
    Test that a model that is neither defined nor logged is reported as a mistake.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    with pytest.warns(UserWarning, match="never run: not_a_model"):
        runs = collect_runs(test="tmp_status_test", models="model_2,not_a_model")
    assert list(runs[BENCHMARK_ID]) == ["model_2"]


def test_is_stale(logged_runs):
    """
    Test detecting results produced by a since-changed model definition.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    run = read_cases(logged_runs, "model_1")[DEFAULT_CASE]
    # Fake models have no configuration to compare against
    assert not is_stale(run)

    run["model_config"]["config_sha256"] = "0" * 64
    assert is_stale(run)


def test_is_stale_models_file(tmp_path):
    """
    Test that staleness is judged against the models file passed, not the default.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    config = {
        "module": "mace.calculators",
        "class_name": "MACECalculator",
        "trained_on_dispersion": False,
    }
    unchanged = tmp_path / "unchanged.yml"
    unchanged.write_text(yaml.safe_dump({"model_1": config}), encoding="utf8")
    changed = tmp_path / "changed.yml"
    changed.write_text(
        yaml.safe_dump({"model_1": {**config, "kwargs": {"model": "other"}}}),
        encoding="utf8",
    )

    run = {"model": "model_1", "model_config": model_config("model_1", unchanged)}
    assert not is_stale(run, unchanged)
    assert is_stale(run, changed)
    # Judged against the file it was logged from, if none is passed
    assert not is_stale(run)
    # Falling back to models.yml once that file is gone, which does not define it
    unchanged.unlink()
    assert is_stale(run)


def test_describe_run(logged_runs):
    """
    Test the state reported for each kind of run.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    assert describe_run(None) == ("not run", "")
    assert describe_run({}) == ("not run", "")
    assert describe_run(read_cases(logged_runs, "model_1")) == ("completed", "")

    state, note = describe_run(read_cases(logged_runs, "model_2"))
    assert state == "failed"
    assert note == "RuntimeError: CUDA out of memory"

    state, note = describe_run(read_cases(logged_runs, "removed_model"))
    assert state == "incomplete"
    assert note.startswith("started ")


def test_describe_run_many_cases(tmp_path):
    """
    Test that a model is reported by the worst of its cases, not the last.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    for index, status in enumerate(("failed", "completed", "completed")):
        path, case, run = start_run(tmp_path, "model", params={"compound": index})
        error = format_error("RuntimeError", "boom") if status == "failed" else None
        end_run(path, case, run, status, error)

    state, note = describe_run(read_cases(tmp_path, "model"))
    assert state == "failed"
    # The count says how much of the benchmark is in that state
    assert note == "1/3 cases, RuntimeError: boom"


def test_describe_run_all_cases_agree(tmp_path):
    """
    Test that a count is left off when every case is in the same state.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    for index in range(3):
        end_run(*start_run(tmp_path, "model", params={"n": index}), "completed")

    assert describe_run(read_cases(tmp_path, "model")) == ("completed", "")


def test_format_duration():
    """Test formatting run durations."""
    assert format_duration(None) == "-"
    assert format_duration(7.4) == "7s"
    assert format_duration(464.8) == "7m 44s"
    assert format_duration(7200) == "2h 00m"


def test_format_timestamp():
    """Test formatting logged timestamps."""
    assert format_timestamp(None) == "-"
    assert format_timestamp("2026-10-22T09:21:48+00:00") == "2026-10-22 09:21"
    assert format_timestamp("not a timestamp") == "not a timestamp"


def test_status_summary(logged_runs):
    """
    Test totalling the state of each model per benchmark.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    output = status("--test", "tmp_status_test")
    assert (
        "Category Test Completed Stale Failed Incomplete Skipped Unlogged Not Run"
        in output
    )
    # One completed, failed, incomplete and not run, none in any other state
    assert "tmp_status_category tmp_status_test 1 0 1 1 0 0 1" in output


def test_status_unlogged(logged_runs):
    """
    Test that results from before logging are not reported as never run.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    (logged_runs / "model_3").mkdir()
    (logged_runs / "model_3" / "struct.xyz").touch()

    output = status("--test", "tmp_status_test", "--state", "unlogged")
    assert "model_3 unlogged" in output
    assert "results predate logging" in output

    # Assumed to be from the first protocol, so a later one supersedes them
    write_script(version=2)
    output = status("--test", "tmp_status_test", "--state", "stale")
    assert "model_3 stale" in output
    assert "results predate logging, protocol v1 -> v2" in output
    # Analysis finds the benchmark from its outputs, so agrees
    assert model_run_states(logged_runs, ["model_3"])["model_3"]["state"] == "stale"


def test_status_detail(logged_runs):
    """
    Test reporting each model separately.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    output = status("--test", "tmp_status_test", "--detail")
    assert "model_2 failed" in output
    assert "RuntimeError: CUDA out of memory" in output
    # Cases, then time and duration, then the warnings recording partial failures
    assert search(r"model_1 completed 1 \S+ \S+ \S+ 7\b", output)

    # Models that were never run are left out, as they would be most of the table
    assert "model_3" not in output
    assert "1 model(s) in other states" in output

    # The benchmark is named once, rather than repeated for each of its models
    assert output.count("tmp_status_category") == 1
    assert output.count("tmp_status_test") == 1


def test_status_reports_not_run(logged_runs):
    """
    Test reporting models that have never been run, when asked for.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    output = status("--test", "tmp_status_test", "--state", "not-run")
    assert "model_3 not run" in output
    assert "model_1" not in output


def test_status_filters_state(logged_runs):
    """
    Test reporting only the states asked for.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    output = status("--state", "failed")
    assert "model_2 failed" in output
    assert "model_1" not in output
    assert "removed_model" not in output

    both = status(
        "--test", "tmp_status_test", "--state", "failed", "--state", "completed"
    )
    assert "model_2 failed" in both
    assert "model_1 completed" in both

    # A misspelt state is rejected, rather than silently matching nothing
    result = runner.invoke(app, ["status", "--state", "faild"])
    assert result.exit_code != 0


def test_status_stale(logged_runs):
    """
    Test reporting results from a model no longer in the models file.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    path = case_path(logged_runs, "model_1", DEFAULT_CASE)
    log = json.loads(path.read_text(encoding="utf8"))
    log["run"]["model_config"]["config_sha256"] = "0" * 64
    path.write_text(json.dumps(log), encoding="utf8")

    output = status("--test", "tmp_status_test", "--detail")
    assert "model_1 stale" in output
    # The fake models are not in models.yml
    assert "model no longer defined" in output


def test_stale_protocol(logged_runs):
    """
    Test detecting results produced by a since-changed calculation protocol.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    run = read_cases(logged_runs, "model_1")[DEFAULT_CASE]
    assert run["protocol"]["version"] == 1
    assert not stale_reasons(run)

    write_script(version=2)
    assert stale_reasons(run) == ["protocol v1 -> v2"]


def test_stale_protocol_undeclared(logged_runs):
    """
    Test that runs logged before a protocol was declared are not reported stale.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    run = read_cases(logged_runs, "model_1")[DEFAULT_CASE]
    run["protocol"] = {"version": None}

    write_script(version=2)
    # Nothing can be concluded from a version that was never recorded
    assert not stale_reasons(run)


def test_status_reports_protocol_bump(logged_runs):
    """
    Test reporting results produced by a superseded calculation protocol.

    Parameters
    ----------
    logged_runs
        Output directory of the temporary benchmark.
    """
    write_script(version=2)

    output = status("--test", "tmp_status_test", "--detail")
    assert "model_1 stale" in output
    assert "protocol v1 -> v2" in output


def test_status_no_tests():
    """Test that an unknown benchmark is reported as such."""
    result = runner.invoke(app, ["status", "--test", "not_a_test"])
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError)
