"""Test updating saved table metadata without re-running the analysis."""

from __future__ import annotations

import json

import pytest

from ml_peg.analysis import ANALYSIS_ROOT
from ml_peg.analysis.utils import update_metadata as update_metadata_module
from ml_peg.analysis.utils.decorators import build_table
from ml_peg.analysis.utils.update_metadata import (
    find_tables,
    supports_metadata_only,
    update_metadata,
    update_table_metadata,
)
from ml_peg.cli.cli import run_analysis

pytestmark = pytest.mark.usefixtures("fake_models")

METRICS_YML = """
metrics:
  MAE:
    good: 0.0
    bad: 10.0
    unit: eV
    weight: 3.0
    tooltip: Mean absolute error
    level_of_theory: DFT
  RMSE:
    good: 0.0
    bad: 10.0
    unit: eV
    tooltip: Root mean squared error
    level_of_theory: null
"""

RESULTS = {
    "MAE": {"model_1": 1.0, "model_2": 5.0},
    "RMSE": {"model_1": 9.0, "model_2": 5.0},
}

THRESHOLDS = {
    "MAE": {"good": 0.0, "bad": 20.0, "unit": "eV", "level_of_theory": None},
    "RMSE": {"good": 0.0, "bad": 20.0, "unit": "eV", "level_of_theory": None},
}


def build(filename):
    """
    Build a table from pre-computed results.

    Parameters
    ----------
    filename
        Filename to save table.
    """

    @build_table(thresholds=THRESHOLDS, filename=filename)
    def metrics():
        """
        Get metrics.

        Returns
        -------
        dict
            Metric values for each model.
        """
        return RESULTS

    metrics()


def test_update_table_metadata(tmp_path):
    """
    Test metadata and scores are updated, and metric values are preserved.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    """
    table_path = tmp_path / "table.json"
    metrics_path = tmp_path / "metrics.yml"
    metrics_path.write_text(METRICS_YML)

    build(table_path)

    with table_path.open() as fp:
        original = json.load(fp)

    # (1 - 1/20) and (1 - 9/20), equally weighted
    assert original["data"][0]["Score"] == pytest.approx(0.75)

    update_table_metadata(table_path, metrics_path)

    with table_path.open() as fp:
        updated = json.load(fp)

    assert updated["thresholds"]["MAE"]["bad"] == 10.0
    assert updated["weights"] == {"MAE": 3.0, "RMSE": 1.0}
    assert updated["metric_levels_of_theory"] == {"MAE": "DFT", "RMSE": None}
    assert "Mean absolute error" in updated["tooltip_header"]["MAE"]["value"]
    # Tooltips of non-metric columns are preserved
    assert updated["tooltip_header"]["MLIP"] == original["tooltip_header"]["MLIP"]

    # Metric values are unchanged
    for updated_row, original_row in zip(
        updated["data"], original["data"], strict=True
    ):
        assert updated_row["MLIP"] == original_row["MLIP"]
        assert updated_row["MAE"] == original_row["MAE"]
        assert updated_row["RMSE"] == original_row["RMSE"]

    # (3 * (1 - 1/10) + 1 * (1 - 9/10)) / 4
    assert updated["data"][0]["Score"] == pytest.approx(0.7)
    # (3 * (1 - 5/10) + 1 * (1 - 5/10)) / 4
    assert updated["data"][1]["Score"] == pytest.approx(0.5)


def test_undefined_metric_preserved(tmp_path):
    """
    Test metrics missing from the metrics file keep their saved metadata.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    """
    table_path = tmp_path / "table.json"
    metrics_path = tmp_path / "metrics.yml"
    metrics_path.write_text(METRICS_YML.split("  RMSE:")[0])

    build(table_path)

    with pytest.warns(UserWarning, match="RMSE"):
        update_table_metadata(table_path, metrics_path)

    with table_path.open() as fp:
        updated = json.load(fp)

    assert updated["thresholds"]["MAE"]["bad"] == 10.0
    assert updated["thresholds"]["RMSE"] == THRESHOLDS["RMSE"]
    assert updated["weights"] == {"MAE": 3.0, "RMSE": 1.0}


def test_find_tables(tmp_path):
    """
    Test only saved tables are found.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    """
    build(tmp_path / "table.json")
    (tmp_path / "figure.json").write_text(json.dumps({"data": [], "layout": {}}))
    (tmp_path / "invalid.json").write_text("not json")

    assert find_tables(tmp_path) == [tmp_path / "table.json"]
    assert find_tables(tmp_path / "missing") == []


def test_update_metadata(tmp_path, monkeypatch):
    """
    Test tables are matched to their benchmark's metrics file.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    monkeypatch
        Pytest monkeypatch fixture.
    """
    analysis_root = tmp_path / "analysis"
    data_root = tmp_path / "data"

    test_dir = analysis_root / "category_1" / "test_1"
    test_dir.mkdir(parents=True)
    (test_dir / "analyse_test_1.py").touch()
    (test_dir / "metrics.yml").write_text(METRICS_YML)

    # Benchmark that has not been analysed yet
    other_dir = analysis_root / "category_1" / "test_2"
    other_dir.mkdir(parents=True)
    (other_dir / "analyse_test_2.py").touch()
    (other_dir / "metrics.yml").write_text(METRICS_YML)

    data_dir = data_root / "category_1" / "test_1"
    data_dir.mkdir(parents=True)
    build(data_dir / "table.json")

    monkeypatch.setattr(update_metadata_module, "ANALYSIS_ROOT", analysis_root)
    monkeypatch.setattr(update_metadata_module, "DATA_ROOT", data_root)

    update_metadata()

    with (data_dir / "table.json").open() as fp:
        updated = json.load(fp)

    assert updated["weights"] == {"MAE": 3.0, "RMSE": 1.0}

    with pytest.raises(ValueError, match="No tests were found"):
        update_metadata(category="missing")


def test_opted_out_benchmark_skipped(tmp_path, monkeypatch):
    """
    Test a benchmark with a threshold-dependent metric is left untouched.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    monkeypatch
        Pytest monkeypatch fixture.
    """
    analysis_root = tmp_path / "analysis"
    data_root = tmp_path / "data"

    test_dir = analysis_root / "category_1" / "test_1"
    test_dir.mkdir(parents=True)
    (test_dir / "analyse_test_1.py").touch()
    # Only the second metric is calculated from its thresholds
    (test_dir / "metrics.yml").write_text(
        METRICS_YML.replace(
            "    tooltip: Root mean squared error",
            "    tooltip: Root mean squared error\n    threshold_dependent: true",
        )
    )

    data_dir = data_root / "category_1" / "test_1"
    data_dir.mkdir(parents=True)
    build(data_dir / "table.json")

    with (data_dir / "table.json").open() as fp:
        original = json.load(fp)

    monkeypatch.setattr(update_metadata_module, "ANALYSIS_ROOT", analysis_root)
    monkeypatch.setattr(update_metadata_module, "DATA_ROOT", data_root)

    with pytest.warns(UserWarning, match="rerun its analysis in full"):
        update_metadata()

    with (data_dir / "table.json").open() as fp:
        assert json.load(fp) == original


def test_brittle_crack_opts_out():
    """Test the benchmark padding its values by its thresholds declares it."""
    metrics_path = (
        ANALYSIS_ROOT
        / "fracture"
        / "brittle_crack"
        / update_metadata_module.METRICS_FILENAME
    )

    assert not supports_metadata_only(metrics_path)


def test_cli_metadata_only(monkeypatch):
    """
    Test the CLI updates metadata without running pytest.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    """
    import pytest as pytest_module

    called: dict = {}
    monkeypatch.setattr(
        update_metadata_module,
        "update_metadata",
        lambda category, test: called.update(category=category, test=test),
    )
    monkeypatch.setattr(
        pytest_module,
        "main",
        lambda *args, **kwargs: pytest.fail("pytest should not be run"),
    )

    run_analysis(category="surfaces", test="OC157", metadata_only=True)

    assert called == {"category": "surfaces", "test": "OC157"}

    with pytest.raises(ValueError, match="--test-suite cannot be combined"):
        run_analysis(test_suite="mace-mp", metadata_only=True)
