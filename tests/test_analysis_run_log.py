"""Test reporting how each model's calculations went in analysis and the app."""

from __future__ import annotations

from collections import Counter
import json

from _pytest.outcomes import Skipped
import pytest

from ml_peg.analysis.utils.decorators import build_table
from ml_peg.analysis.utils.run_log import (
    completed_models,
    has_outputs,
    logged_configs,
    model_run_states,
    models_without_references,
    reference_path,
    result_dirs,
)
from ml_peg.app.utils.load import rebuild_table
from ml_peg.app.utils.register_callbacks import apply_level_of_theory_warnings
from ml_peg.app.utils.utils import (
    build_run_state_warnings,
    drop_empty_model_rows,
    merge_tooltip_rows,
)
from ml_peg.calcs.utils import run_log as calcs_run_log
from ml_peg.calcs.utils.run_log import end_run, format_error, start_run
from ml_peg.models import get_models

pytestmark = pytest.mark.usefixtures("fake_models")

THRESHOLDS = {"MAE": {"good": 0.0, "bad": 10.0, "unit": "eV", "level_of_theory": "PBE"}}


@pytest.fixture
def calc_path(tmp_path):
    """
    Log one model completing, one failing, and one killed part way.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.

    Returns
    -------
    Path
        Output directory the calculations logged to.
    """
    out_path = tmp_path / "outputs"
    end_run(
        *start_run(out_path, "model_1", "category/test"),
        "completed",
        warning_counts=Counter(),
    )
    end_run(
        *start_run(out_path, "model_2", "category/test"),
        "failed",
        format_error("RuntimeError", "CUDA out of memory"),
    )
    # Left as running, as a calculation killed by its scheduler would be
    start_run(out_path, "model_3", "category/test")
    return out_path


def test_model_run_states(calc_path):
    """
    Test describing how each model's calculations went.

    Parameters
    ----------
    calc_path
        Output directory the calculations logged to.
    """
    states = model_run_states(calc_path, ["model_1", "model_2", "model_3", "never_run"])

    assert states["model_1"]["state"] == "completed"
    assert states["model_2"]["state"] == "failed"
    assert states["model_2"]["note"] == "RuntimeError: CUDA out of memory"
    assert states["model_3"]["state"] == "incomplete"
    # A model with no log is reported as never run, rather than as having failed
    assert states["never_run"] == {"state": "not run", "note": ""}

    # Results with no log predate logging
    (calc_path / "legacy").mkdir()
    (calc_path / "legacy" / "struct.xyz").touch()
    legacy = model_run_states(calc_path, ["legacy"])["legacy"]
    assert legacy == {"state": "unlogged", "note": "results predate logging"}


def test_has_outputs_without_log(tmp_path):
    """
    Test that results predating the run log are still read.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    out_path = tmp_path / "outputs"
    (out_path / "old_model").mkdir(parents=True)
    (out_path / "old_model" / "struct.xyz").touch()
    (out_path / "empty_model").mkdir()

    assert has_outputs(out_path, "old_model")
    assert not has_outputs(out_path, "empty_model")
    assert not has_outputs(out_path, "never_run")

    # Nested results count, hidden files do not
    (out_path / "nested_model" / "system").mkdir(parents=True)
    (out_path / "nested_model" / "system" / "struct.xyz").touch()
    (out_path / "hidden_model").mkdir()
    (out_path / "hidden_model" / ".DS_Store").touch()
    assert has_outputs(out_path, "nested_model")
    assert not has_outputs(out_path, "hidden_model")


def test_completed_models(calc_path):
    """
    Test that only models with a valid score to read are analysed.

    Parameters
    ----------
    calc_path
        Output directory the calculations logged to.
    """
    models = ["model_1", "model_2", "model_3", "legacy", "empty", "never_run"]
    # Partial results are written by runs that failed or were interrupted too
    for model in models[:-1]:
        (calc_path / model).mkdir(parents=True, exist_ok=True)
    for model in ("model_1", "model_2", "model_3", "legacy"):
        (calc_path / model / "struct.xyz").touch()

    # model_2 failed and model_3 was interrupted, so neither can be scored.
    # "legacy" predates logging, and "empty" wrote nothing to read
    assert completed_models(calc_path, models) == ["model_1", "legacy"]


def test_completed_models_log_path(calc_path):
    """
    Test reading results grouped apart from the run logs.

    Parameters
    ----------
    calc_path
        Output directory the calculations logged to.
    """
    group = calc_path / "group"
    for model in ("model_1", "model_2"):
        (group / model).mkdir(parents=True)
        (group / model / "struct.xyz").touch()

    assert completed_models(group, ["model_1", "model_2"]) == ["model_1", "model_2"]
    assert completed_models(group, ["model_1", "model_2"], log_path=calc_path) == [
        "model_1"
    ]


def test_reference_path(tmp_path):
    """
    Test reading references from the calculation that holds them.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    out_path = tmp_path / "outputs"
    end_run(
        *start_run(out_path, "mock", "category/test"),
        "completed",
        warning_counts=Counter(),
    )
    # A log alone is not a result, as the logging writes it either way
    with pytest.raises(Skipped, match="Please run mock calculation"):
        reference_path(out_path)

    write_results(out_path, "mock", ["sys00"])
    assert reference_path(out_path) == out_path / "mock"


def test_reference_path_not_run(tmp_path):
    """
    Test that a missing reference calculation skips, as missing structures do.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    with pytest.raises(Skipped, match="Please run mock calculation"):
        reference_path(tmp_path / "outputs")


def test_reference_path_incomplete(calc_path):
    """
    Test skipping when the references come from calculations that did not finish.

    Parameters
    ----------
    calc_path
        Output directory the calculations logged to.
    """
    write_results(calc_path, "model_2", ["sys00"])
    # Every model would be scored over only the structure it wrote, which no
    # comparison between models can detect
    with pytest.raises(Skipped, match="calculations are failed"):
        reference_path(calc_path, model="model_2")


@pytest.fixture
def fake_registry(monkeypatch):
    """
    Define the fake models in the registry that reference checks read.

    `fake_models` patches the name the decorators import, but the reference
    check reads the registry module itself, to tell model directories from any a
    benchmark keeps alongside them.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    """
    monkeypatch.setattr(
        get_models,
        "get_model_names",
        lambda models=None, filepath=None: ["mock", "model_1", "model_2", "model_3"],
    )


def write_results(calc_path, model, names):
    """
    Write a result file per structure for a model.

    Parameters
    ----------
    calc_path
        Output directory of the benchmark's calculations.
    model
        Name of the model.
    names
        Names of the structures to write results for.
    """
    (calc_path / model).mkdir(parents=True, exist_ok=True)
    for name in names:
        path = calc_path / model / f"{name}.xyz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf8")


def test_reference_path_partial_references(tmp_path, fake_registry):
    """
    Test that references covering less than a model produced are not scored.

    Metrics are computed over whichever structures the references cover, so a
    reference calculation that wrote only some of them would score every model
    over that subset, reporting a plausible value rather than a missing one.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    fake_registry
        Fixture defining the fake models in the registry.
    """
    out_path = tmp_path / "outputs"
    end_run(
        *start_run(out_path, "mock", "category/test"),
        "completed",
        warning_counts=Counter(),
    )
    # The reference calculation wrote one of the structures, the model all of them
    write_results(out_path, "mock", ["sys00"])
    write_results(out_path, "model_1", [f"sys{index:02d}" for index in range(23)])

    with pytest.raises(Skipped, match="missing results that model_1 produced"):
        reference_path(out_path)


def test_reference_path_ignores_unusable_models(tmp_path, fake_registry):
    """
    Test that results which will not be scored cannot fail the reference check.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    fake_registry
        Fixture defining the fake models in the registry.
    """
    out_path = tmp_path / "outputs"
    end_run(
        *start_run(out_path, "mock", "category/test"),
        "completed",
        warning_counts=Counter(),
    )
    write_results(out_path, "mock", ["sys00"])
    end_run(*start_run(out_path, "model_1", "category/test"), "failed")
    write_results(out_path, "model_1", ["sys00", "sys01"])

    assert models_without_references(out_path, "mock") == []


def test_reference_path_complete_references(tmp_path, fake_registry):
    """
    Test that references covering everything a model produced are scored.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    fake_registry
        Fixture defining the fake models in the registry.
    """
    out_path = tmp_path / "outputs"
    end_run(
        *start_run(out_path, "mock", "category/test"),
        "completed",
        warning_counts=Counter(),
    )
    names = [f"sys{index:02d}" for index in range(23)]
    write_results(out_path, "mock", names)
    # A model that ran only some structures is not a reason to skip, as its own
    # missing results score as NaN rather than shrinking the benchmark
    write_results(out_path, "model_1", names[:5])

    assert reference_path(out_path) == out_path / "mock"


def test_reference_path_partial_without_log(tmp_path, fake_registry):
    """
    Test that references are checked against the files, not only the run log.

    Results predating logging have no state to judge, and results deleted since
    they were logged leave a log that agrees with nothing on disk.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    fake_registry
        Fixture defining the fake models in the registry.
    """
    out_path = tmp_path / "outputs"
    write_results(out_path, "mock", ["sys00"])
    write_results(out_path, "model_1", ["sys00", "sys01"])

    with pytest.raises(Skipped, match="missing results that model_1 produced"):
        reference_path(out_path)


def test_reference_path_partial_nested(tmp_path, fake_registry):
    """
    Test that missing references are found in benchmarks that nest their results.

    Only the top level of each model's directory was compared, so a benchmark
    writing one directory per system compared nothing, and always passed.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    fake_registry
        Fixture defining the fake models in the registry.
    """
    out_path = tmp_path / "outputs"
    for model, names in (
        ("mock", ["a/crystal1"]),
        ("model_1", ["a/crystal1", "a/crystal2"]),
    ):
        write_results(out_path, model, names)

    with pytest.raises(Skipped, match="missing results that model_1 produced"):
        reference_path(out_path)


def test_reference_path_ignores_hidden_files(tmp_path, fake_registry):
    """
    Test that files an operating system leaves behind are not results.

    A stray file such as ``.DS_Store`` in one model's directory was taken as a
    result the references lacked, skipping the analysis for every model.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    fake_registry
        Fixture defining the fake models in the registry.
    """
    out_path = tmp_path / "outputs"
    write_results(out_path, "mock", ["sys00"])
    write_results(out_path, "model_1", ["sys00"])
    (out_path / "model_1" / ".DS_Store").write_text("", encoding="utf8")

    # reference_path skips rather than fails, so check directly
    assert models_without_references(out_path, "mock") == []
    assert reference_path(out_path) == out_path / "mock"


@pytest.fixture
def recorded_config(monkeypatch):
    """
    Record a model definition with every run, as a real models file would.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    """

    def model_config(model_name: str, models_file=None) -> dict:
        """
        Describe a fake model's definition.

        Parameters
        ----------
        model_name
            Name of the model.
        models_file
            Unused path to model definitions.

        Returns
        -------
        dict
            Definition recorded for the model.
        """
        return {
            "name": model_name,
            "config": {"module": "fake", "kwargs": {"model": model_name}},
            "config_sha256": "digest",
        }

    monkeypatch.setattr(calcs_run_log, "model_config", model_config)


def test_logged_configs(tmp_path, recorded_config):
    """
    Test reading the definition each model's results were produced with.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    recorded_config
        Fixture recording a definition with every run.
    """
    out_path = tmp_path / "outputs"
    end_run(*start_run(out_path, "model_1", "category/test"), "completed")
    # Logged whatever the outcome, as the settings describe the attempt
    start_run(out_path, "model_2", "category/test")

    # A model that never ran has nothing recorded, rather than an empty definition
    assert logged_configs(out_path, ["model_1", "model_2", "model_3"]) == {
        "model_1": {"module": "fake", "kwargs": {"model": "model_1"}},
        "model_2": {"module": "fake", "kwargs": {"model": "model_2"}},
    }


def test_build_table_reports_logged_config(tmp_path, monkeypatch, recorded_config):
    """
    Test that a table reports the definition a model ran with, not the current one.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    monkeypatch
        Pytest monkeypatch fixture.
    recorded_config
        Fixture recording a definition with every run.
    """
    out_path = tmp_path / "outputs"
    end_run(*start_run(out_path, "model_1", "category/test"), "completed")

    filename = tmp_path / "table.json"

    @build_table(thresholds=THRESHOLDS, filename=filename)
    def metrics():
        """
        Get metrics.

        Returns
        -------
        dict
            Metric values for each model.
        """
        return {"MAE": {"model_1": 1.0}}

    monkeypatch.setitem(metrics.__wrapped__.__globals__, "CALC_PATH", out_path)
    metrics()

    configs = json.loads(filename.read_text())["model_configs"]
    assert configs["model_1"] == {"module": "fake", "kwargs": {"model": "model_1"}}
    # Never run, so the current definition is all there is to report
    assert configs["model_2"] == {}


def test_build_table_records_states(tmp_path, calc_path, monkeypatch):
    """
    Test that a built table records how each model's calculations went.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    calc_path
        Output directory the calculations logged to.
    monkeypatch
        Pytest monkeypatch fixture.
    """
    filename = tmp_path / "table.json"

    @build_table(thresholds=THRESHOLDS, filename=filename)
    def metrics():
        """
        Get metrics.

        Returns
        -------
        dict
            Metric values for each model.
        """
        return {"MAE": {"model_1": 1.0}}

    # Read from the analysis module, as a real benchmark defines it at module level
    monkeypatch.setitem(metrics.__wrapped__.__globals__, "CALC_PATH", calc_path)
    metrics()

    states = json.loads(filename.read_text())["model_run_states"]
    assert states["model_1"]["state"] == "completed"
    assert states["model_2"]["state"] == "failed"


def test_build_table_explicit_calc_path(tmp_path, calc_path):
    """
    Test passing the calculation path, as a table built in a shared helper must.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    calc_path
        Output directory the calculations logged to.
    """
    filename = tmp_path / "table.json"

    @build_table(thresholds=THRESHOLDS, filename=filename, calc_path=calc_path)
    def metrics():
        """
        Get metrics.

        Returns
        -------
        dict
            Metric values for each model.
        """
        return {"MAE": {"model_1": 1.0}}

    metrics()
    states = json.loads(filename.read_text())["model_run_states"]
    assert states["model_2"]["state"] == "failed"


def test_build_table_without_calc_path(tmp_path):
    """
    Test that a benchmark not naming its calculations still builds a table.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    filename = tmp_path / "table.json"

    @build_table(thresholds=THRESHOLDS, filename=filename)
    def metrics():
        """
        Get metrics.

        Returns
        -------
        dict
            Metric values for each model.
        """
        return {"MAE": {"model_1": 1.0}}

    metrics()
    assert json.loads(filename.read_text())["model_run_states"] == {}


@pytest.mark.parametrize("values", [{}, {"model_1": float("nan")}])
def test_warns_when_completed_results_unused(tmp_path, calc_path, monkeypatch, values):
    """
    Test warning when a model completed but contributed nothing to a table.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    calc_path
        Output directory the calculations logged to.
    monkeypatch
        Pytest monkeypatch fixture.
    values
        Metric values, either missing or NaN.
    """
    filename = tmp_path / "table.json"

    @build_table(thresholds=THRESHOLDS, filename=filename)
    def metrics():
        """
        Get metrics, with nothing for the model that completed.

        Returns
        -------
        dict
            Metric values for each model.
        """
        return {"MAE": values}

    monkeypatch.setitem(metrics.__wrapped__.__globals__, "CALC_PATH", calc_path)

    # model_2 failed and model_3 was interrupted, so only model_1 is unexpected
    with pytest.warns(UserWarning, match="Calculations completed for model_1"):
        metrics()


def test_failed_models_kept():
    """Test that a model is only hidden when there is nothing to report."""
    rows = [
        {"MLIP": "model_1", "id": "model_1", "MAE": 1.0},
        {"MLIP": "model_2", "id": "model_2", "MAE": None},
        {"MLIP": "model_3", "id": "model_3", "MAE": None},
    ]
    states = {
        "model_2": {"state": "failed", "note": "RuntimeError: boom"},
        "model_3": {"state": "not run", "note": ""},
    }

    # Without states, an empty row is hidden however it came to be empty
    assert [row["id"] for row in drop_empty_model_rows(rows)] == ["model_1"]

    kept = [row["id"] for row in drop_empty_model_rows(rows, run_states=states)]
    assert kept == ["model_1", "model_2"]


def test_build_run_state_warnings():
    """Test the tooltips and styles reporting a model's calculations."""
    rows = [
        {"MLIP": "model_1", "id": "model_1"},
        {"MLIP": "model_2", "id": "model_2"},
    ]
    states = {
        "model_1": {"state": "completed", "note": ""},
        "model_2": {"state": "failed", "note": "RuntimeError: boom"},
    }

    styles, tooltips = build_run_state_warnings(rows, states)

    # A model that completed needs no explaining
    assert tooltips[0] == {}
    assert "Calculations failed" in tooltips[1]["MLIP"]["value"]
    assert "RuntimeError: boom" in tooltips[1]["MLIP"]["value"]
    assert len(styles) == 1
    assert styles[0]["if"]["filter_query"] == '{id} = "model_2"'


def test_merge_tooltip_rows():
    """Test that tooltips for the same cell are joined rather than replaced."""
    first = [{"MLIP": {"type": "markdown", "value": "**Overview**"}}, {}]
    second = [{"MLIP": {"type": "markdown", "value": "**Calculations failed**"}}, {}]

    merged = merge_tooltip_rows(first, second)

    assert merged[0]["MLIP"]["value"] == "**Overview**\n\n**Calculations failed**"
    assert merged[1] == {}


def test_rebuild_table_reports_states(tmp_path):
    """
    Test that the app reports failed calculations rather than hiding them.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory fixture.
    """
    filename = tmp_path / "table.json"
    filename.write_text(
        json.dumps(
            {
                "data": [
                    {"MLIP": "model_1", "id": "model_1", "MAE": 1.2},
                    {"MLIP": "model_2", "id": "model_2", "MAE": None},
                    {"MLIP": "model_3", "id": "model_3", "MAE": None},
                ],
                "columns": [
                    {"name": "MLIP", "id": "MLIP"},
                    {"name": "MAE", "id": "MAE"},
                ],
                "tooltip_header": {"MLIP": "Model"},
                "thresholds": THRESHOLDS,
                "weights": {"MAE": 1.0},
                "model_run_states": {
                    "model_1": {"state": "completed", "note": ""},
                    "model_2": {"state": "failed", "note": "RuntimeError: boom"},
                    "model_3": {"state": "not run", "note": ""},
                },
            }
        ),
        encoding="utf8",
    )

    table = rebuild_table(filename, id="table")

    # The model that failed is reported; the one never run stays hidden
    shown = [row["id"] for row in table.data]
    assert "model_2" in shown
    assert "model_3" not in shown

    failed = table.tooltip_data[shown.index("model_2")]["MLIP"]["value"]
    assert "Calculations failed" in failed
    assert "RuntimeError: boom" in failed


def test_run_state_tooltips_survive_rewrite():
    """
    Test that why a model has no results outlives the table being rewritten.

    Changing weights or the model filter replaces a table's tooltips wholesale,
    which dropped the explanation from a failed model's row.
    """
    rows = [
        {"MLIP": "model_1", "id": "model_1", "MAE": 1.2},
        {"MLIP": "model_2", "id": "model_2", "MAE": None},
    ]
    run_states = {
        "model_1": {"state": "completed", "note": ""},
        "model_2": {"state": "failed", "note": "RuntimeError: boom"},
    }

    style, tooltips = apply_level_of_theory_warnings(
        rows, [], run_states=run_states, selected_models=["model_1", "model_2"]
    )

    failed = tooltips[1]["MLIP"]["value"]
    assert "Calculations failed" in failed
    assert "RuntimeError: boom" in failed
    # The completed model keeps its overview, with nothing to explain added
    assert "Calculations" not in tooltips[0]["MLIP"]["value"]
    # Its row is marked, so the tooltip is discoverable
    assert any(
        rule.get("if", {}).get("column_id") == "MLIP" and "model_2" in str(rule)
        for rule in style
    )


def test_run_state_tooltips_merge_with_level_of_theory():
    """Test that a run-state tooltip joins rather than replaces an existing one."""
    rows = [{"MLIP": "model_2", "id": "model_2", "MAE": None}]
    run_states = {"model_2": {"state": "failed", "note": "RuntimeError: boom"}}

    _, tooltips = apply_level_of_theory_warnings(
        rows,
        [],
        model_levels={"model_2": "GGA"},
        metric_levels={"MAE": "hybrid"},
        run_states=run_states,
    )

    value = tooltips[0]["MLIP"]["value"]
    assert "Calculations failed" in value
    # The level-of-theory warning it was merged with is still there
    assert "GGA" in value


def test_result_dirs(tmp_path):
    """
    Test the run log and hidden directories are not mistaken for results.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    """
    model_path = tmp_path / "model_1"
    for name in ("case_0.1", "case_0.2", "run_log", ".ipynb_checkpoints"):
        (model_path / name).mkdir(parents=True)
    (model_path / "summary.txt").touch()

    assert result_dirs(model_path) == [
        model_path / "case_0.1",
        model_path / "case_0.2",
    ]
    assert result_dirs(tmp_path / "missing") == []
