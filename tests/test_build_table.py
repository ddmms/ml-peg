"""Test building and updating tables."""

from __future__ import annotations

import json

import pytest

from ml_peg import models
from ml_peg.analysis.utils.decorators import build_table
from ml_peg.analysis.utils.timeseries import MetricEstimate

pytestmark = pytest.mark.usefixtures("fake_models")

THRESHOLDS = {
    "MAE": {
        "good": 0.0,
        "bad": 10.0,
        "unit": "eV",
        "level_of_theory": "PBE",
        "level_of_theory_category": "GGA",
    }
}


def build(filename, results, mlip_name_map=None):
    """
    Build a table from pre-computed results.

    Parameters
    ----------
    filename
        Filename to save table.
    results
        Metric values for each model.
    mlip_name_map
        Optional mapping of model identifier to display name.
    """

    @build_table(thresholds=THRESHOLDS, filename=filename, mlip_name_map=mlip_name_map)
    def metrics():
        """
        Get metrics.

        Returns
        -------
        dict
            Metric values for each model.
        """
        return results

    metrics()


def get_values(filename):
    """
    Get saved metric values, keyed by model.

    Parameters
    ----------
    filename
        Filename of the saved table.

    Returns
    -------
    dict[str, float | None]
        Saved MAE for each model.
    """
    with open(filename) as fp:
        return {row["id"]: row["MAE"] for row in json.load(fp)["data"]}


def test_build_table(tmp_path):
    """
    Test all models are written to a new table.

    Parameters
    ----------
    tmp_path
        Temporary directory for the saved table.
    """
    filename = tmp_path / "table.json"
    build(filename, {"MAE": {"model_1": 1.0, "model_2": 2.0}})

    assert get_values(filename) == {"model_1": 1.0, "model_2": 2.0}


def test_overwrite_table(tmp_path, monkeypatch):
    """
    Test rerunning a subset of models without `--update` clears other models.

    Parameters
    ----------
    tmp_path
        Temporary directory for the saved table.
    monkeypatch
        Pytest monkeypatch fixture.
    """
    filename = tmp_path / "table.json"
    build(filename, {"MAE": {"model_1": 1.0, "model_2": 2.0}})

    monkeypatch.setattr(models, "current_models", "model_2")
    build(filename, {"MAE": {"model_2": 5.0}})

    assert get_values(filename) == {"model_1": None, "model_2": 5.0}


def test_update_table(tmp_path, update_model_2):
    """
    Test updating a table preserves values for models not being analysed.

    Parameters
    ----------
    tmp_path
        Temporary directory for the saved table.
    update_model_2
        Fixture setting up an update run, analysing only `model_2`.
    """
    filename = tmp_path / "table.json"
    build(filename, {"MAE": {"model_1": 1.0, "model_2": 2.0}})

    assert get_values(filename) == {"model_1": 1.0, "model_2": 2.0}

    build(filename, {"MAE": {"model_2": 5.0}})

    assert get_values(filename) == {"model_1": 1.0, "model_2": 5.0}


def test_update_table_display_names(tmp_path, update_model_2):
    """
    Test display names of preserved models are set by the current run.

    Parameters
    ----------
    tmp_path
        Temporary directory for the saved table.
    update_model_2
        Fixture setting up an update run, analysing only `model_2`.
    """
    filename = tmp_path / "table.json"
    name_map = {"model_1": "model_1-D3", "model_2": "model_2-D3"}

    build(filename, {"MAE": {"model_1": 1.0, "model_2": 2.0}}, name_map)
    build(filename, {"MAE": {"model_2": 5.0}}, name_map)

    with open(filename) as fp:
        rows = json.load(fp)["data"]

    # Display names must be applied to all models, not only those being analysed
    assert {row["id"]: row["MLIP"] for row in rows} == name_map
    assert get_values(filename) == {"model_1": 1.0, "model_2": 5.0}


def test_update_table_dropped_models_warn(tmp_path, update_missing_model_1):
    """
    Test a warning is raised for saved rows of models outside the models file.

    Parameters
    ----------
    tmp_path
        Temporary directory for the saved table.
    update_missing_model_1
        Fixture setting up an update run with a models file without `model_1`.
    """
    filename = tmp_path / "table.json"
    saved_rows = [
        {"id": "model_1", "MLIP": "model_1", "MAE": 1.0},
        {"id": "model_2", "MLIP": "model_2", "MAE": 2.0},
    ]
    with open(filename, "w") as fp:
        json.dump({"data": saved_rows}, fp)

    with pytest.warns(UserWarning, match="Saved results for model_1 will be removed"):
        build(filename, {"MAE": {"model_2": 5.0}})

    assert get_values(filename) == {"model_2": 5.0}


def test_update_new_table(tmp_path, update_model_2):
    """
    Test updating a table that has not previously been saved.

    Parameters
    ----------
    tmp_path
        Temporary directory for the saved table.
    update_model_2
        Fixture setting up an update run, analysing only `model_2`.
    """
    filename = tmp_path / "table.json"

    build(filename, {"MAE": {"model_2": 5.0}})

    assert get_values(filename) == {"model_1": None, "model_2": 5.0}


def get_uncertainties(filename):
    """
    Get saved metric uncertainties, keyed by model.

    Parameters
    ----------
    filename
        Filename of the saved table.

    Returns
    -------
    dict[str, dict]
        Saved uncertainties for each model.
    """
    with open(filename) as fp:
        return json.load(fp)["uncertainties"]


def test_build_table_uncertainties(tmp_path):
    """
    Test metric estimates are split into values and uncertainties.

    Parameters
    ----------
    tmp_path
        Temporary directory for the saved tables.
    """
    filename = tmp_path / "table.json"
    estimate = MetricEstimate(
        value=1.0,
        ci_low=0.8,
        ci_high=1.3,
        method="autocorrelation (Chodera)",
    )
    build(filename, {"MAE": {"model_1": estimate, "model_2": 2.0}})

    assert get_values(filename) == {"model_1": 1.0, "model_2": 2.0}
    # None fields are omitted
    assert get_uncertainties(filename) == {
        "model_1": {
            "MAE": {
                "ci_low": 0.8,
                "ci_high": 1.3,
                "method": "autocorrelation (Chodera)",
            }
        }
    }

    # Scores are unchanged by uncertainties
    plain_filename = tmp_path / "plain.json"
    build(plain_filename, {"MAE": {"model_1": 1.0, "model_2": 2.0}})
    with open(filename) as fp, open(plain_filename) as plain_fp:
        scores = [row["Score"] for row in json.load(fp)["data"]]
        plain_scores = [row["Score"] for row in json.load(plain_fp)["data"]]
    assert scores == plain_scores


def test_update_table_uncertainties(tmp_path, update_model_2):
    """
    Test updating a table preserves uncertainties for models not being analysed.

    Parameters
    ----------
    tmp_path
        Temporary directory for the saved table.
    update_model_2
        Fixture setting up an update run, analysing only `model_2`.
    """
    filename = tmp_path / "table.json"
    build(
        filename,
        {
            "MAE": {
                "model_1": MetricEstimate(value=1.0, ci_low=0.9, ci_high=1.1),
                "model_2": MetricEstimate(value=2.0, ci_low=1.9, ci_high=2.1),
            }
        },
    )
    build(filename, {"MAE": {"model_2": 5.0}})

    assert get_values(filename) == {"model_1": 1.0, "model_2": 5.0}
    assert get_uncertainties(filename) == {
        "model_1": {"MAE": {"ci_low": 0.9, "ci_high": 1.1}}
    }
