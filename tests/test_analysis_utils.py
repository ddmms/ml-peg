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
    block_estimate,
    build_dispersion_name_map,
    check_frame_count,
    correlator,
    dump_json,
    load_metrics_config,
    mape,
    maze,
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


def test_correlator():
    """Test correlator helper function."""
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, 4.0, 6.0])
    expected = np.mean(x * y) - np.mean(x) * np.mean(y)
    assert correlator(x, y) == pytest.approx(expected)


def test_block_estimate_mean():
    """Test block error and mean estimate."""
    values = np.arange(8.0)

    mean, stderr = block_estimate(values, block_size=2)
    block_means = np.array([0.5, 2.5, 4.5, 6.5])

    assert mean == pytest.approx(np.mean(block_means))
    assert stderr == pytest.approx(
        np.std(block_means, ddof=1) / np.sqrt(len(block_means))
    )


def test_block_estimate_custom_estimator():
    """Test block error and mean estimate with custom estimator."""
    values = np.arange(8.0)

    mean, stderr = block_estimate(values, block_size=2, estimator=np.var)

    block_values = np.array(
        [
            np.var([0.0, 1.0]),
            np.var([2.0, 3.0]),
            np.var([4.0, 5.0]),
            np.var([6.0, 7.0]),
        ]
    )

    expected_mean = np.var(values)

    expected_stderr = np.std(block_values, ddof=1) / np.sqrt(len(block_values))

    assert mean == pytest.approx(expected_mean)
    assert stderr == pytest.approx(expected_stderr)


def test_block_estimate_multiple_series():
    """Test block error and mean estimate for multiple series."""
    x = np.arange(8.0)
    y = 2 * x

    mean, stderr = block_estimate(x, y, block_size=2, estimator=correlator)

    block_values = np.array(
        [
            correlator(x[0:2], y[0:2]),
            correlator(x[2:4], y[2:4]),
            correlator(x[4:6], y[4:6]),
            correlator(x[6:8], y[6:8]),
        ]
    )

    assert mean == pytest.approx(correlator(x, y))
    assert stderr == pytest.approx(
        np.std(block_values, ddof=1) / np.sqrt(len(block_values))
    )


def test_block_estimate_requires_two_blocks():
    """Test block error and mean estimate minumum requirement of two blocks."""
    mean, stderr = block_estimate(np.arange(4.0), block_size=4)
    assert np.isnan(mean)
    assert np.isnan(stderr)


def test_block_estimate_requires_equal_lengths():
    """Test block error and mean estimate requirement of homogeneous data."""
    with pytest.raises(ValueError):
        block_estimate(np.arange(8.0), np.arange(7.0), block_size=2)


def test_maze():
    """Test Mean Absolute Zeta Error."""
    ref = [1.0, 2.0, 3.0]
    prediction = [1.1, 1.8, 3.3]
    stderr = [0.1, 0.2, 0.3]

    assert maze(ref, prediction, stderr) == pytest.approx(1.0)


def test_maze_nan_prediction():
    """Test Mean Absolute Zeta Error handling NaNs."""
    assert np.isnan(maze([1.0, 2.0], [1.0, np.nan], [0.1, 0.1]))


def test_maze_zero_stderr():
    """Test Mean Absolute Zeta Error handling zero error."""
    assert np.isnan(maze([1.0, 2.0], [1.1, 2.1], [0.1, 0.0]))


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
