"""Test analysis utility functions."""

from __future__ import annotations

import json
from pathlib import Path

from ase import Atoms
from ase.io import Trajectory, write
import numpy as np
import pytest

from ml_peg.analysis.utils import utils
from ml_peg.analysis.utils.utils import (
    THRESHOLD_DEPENDENT_KEY,
    build_dispersion_name_map,
    check_frame_count,
    dump_json,
    load_metrics_config,
    mae,
    mape,
    rmse,
)
from ml_peg.models.get_models import get_model_names


def test_dispersion_name_map_all_models():
    """Test display names are built for all models, not just those being analysed."""
    all_models = get_model_names()
    name_map = build_dispersion_name_map()

    # Display names must be available for models outside the current analysis run
    assert name_map == build_dispersion_name_map(all_models)
    assert set(name_map) <= set(all_models)
    assert name_map

    subset = build_dispersion_name_map(all_models[:1])
    assert set(subset) <= set(name_map)
    assert all(name_map[model].startswith(model) for model in name_map)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_mape_non_finite_is_nan(bad):
    """Test a non-finite reference or prediction gives NaN rather than raising."""
    assert np.isnan(mape([1.0, 2.0], [1.0, bad]))
    assert np.isnan(mape([1.0, bad], [1.0, 2.0]))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, None])
@pytest.mark.parametrize("metric", [mae, rmse])
def test_mae_rmse_non_finite_prediction_is_nan(metric, bad):
    """Test non-finite or None predictions give NaN rather than raising."""
    assert np.isnan(metric([1.0, 2.0], [1.0, bad]))


@pytest.mark.parametrize("metric", [mae, rmse])
def test_mae_rmse_edge_cases(metric):
    """Test empty, mismatched-length, large finite, and invalid reference inputs."""
    assert np.isnan(metric([], []))
    assert np.isnan(metric([1.0, 2.0], [1.0]))
    assert np.isnan(metric([1.0, 2.0], [np.inf, -np.inf]))
    assert metric([1e308, 1e308], [1e308, 1e308]) == 0.0
    expected = 1.5 if metric is mae else np.sqrt(2.5)
    assert np.isclose(metric([1.0, 3.0], [2.0, 1.0]), expected)
    with pytest.raises(ValueError, match="Input contains"):
        metric([1.0, np.nan], [1.0, 2.0])
    with pytest.raises(ValueError, match="Input contains"):
        metric([1.0, np.inf], [1.0, 2.0])


def test_threshold_dependent_metrics(tmp_path):
    """
    Test only metrics declaring it are loaded as threshold-dependent.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    """
    config_path = tmp_path / "metrics.yml"
    config_path.write_text(
        """
metrics:
  MAE:
    good: 0.0
    bad: 10.0
    unit: eV
    level_of_theory: PBE
    tooltip: Mean absolute error
  Padded MAE:
    good: 0.0
    bad: 10.0
    unit: eV
    level_of_theory: PBE
    tooltip: Mean absolute error, padded by coverage
    threshold_dependent: true
"""
    )

    thresholds, _, _ = load_metrics_config(config_path)

    assert THRESHOLD_DEPENDENT_KEY not in thresholds["MAE"]
    assert thresholds["Padded MAE"][THRESHOLD_DEPENDENT_KEY] is True


def test_dump_json(tmp_path):
    """
    Test data is saved, creating the directory if required.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    """
    path = tmp_path / "new_dir" / "data.json"
    dump_json({"a": 1}, path)

    assert json.loads(path.read_text()) == {"a": 1}

    dump_json({"a": 2}, path)

    assert json.loads(path.read_text()) == {"a": 2}
    assert list(path.parent.iterdir()) == [path]


def test_dump_json_failure(tmp_path, monkeypatch):
    """
    Test a failed write preserves the saved file, leaving no temporary file.

    Parameters
    ----------
    tmp_path
        Pytest temporary directory.
    monkeypatch
        Pytest monkeypatch fixture.
    """
    path = tmp_path / "data.json"
    dump_json({"a": 1}, path)

    def failing_dump(*args, **kwargs):
        """
        Fail to write data.

        Parameters
        ----------
        *args
            Arguments passed to `json.dump`.
        **kwargs
            Keyword arguments passed to `json.dump`.
        """
        raise OSError("No space left on device")

    monkeypatch.setattr(utils.json, "dump", failing_dump)

    with pytest.raises(OSError, match="No space left on device"):
        dump_json({"a": 2}, path)

    assert json.loads(path.read_text()) == {"a": 1}
    assert list(path.parent.iterdir()) == [path]


def test_check_frame_count(tmp_path: Path):
    """Test trajectories shorter than a finished run are rejected."""
    path = tmp_path / "run.traj"
    write(path, [Atoms("H")] * 3)
    with Trajectory(path) as traj:
        check_frame_count(traj, 3)  # A finished run should not raise
        with pytest.raises(ValueError, match="incomplete run: 3 of 4 frames"):
            check_frame_count(traj, 4)
