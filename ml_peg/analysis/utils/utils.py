"""Utility functions for analysis."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable
import json
import os
from pathlib import Path
import threading
from typing import Any
from warnings import warn

from ase import Atoms
from ase.io import Trajectory, read, write
from matplotlib import colormaps
from matplotlib.colors import Colormap
import numpy as np
import pytest
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)
from yaml import safe_load

from ml_peg.app.utils.theory import validate_metric_reference
from ml_peg.app.utils.utils import (
    DEFAULT_COLORMAP,
    RESERVED_TABLE_COLUMNS,
    ThresholdEntry,
    Thresholds,
    clean_thresholds,
    clean_weights,
    is_missing_score,
)
from ml_peg.models.get_models import get_model_names, load_model_configs

MetricRow = dict[str, float | int | str | None]
TableRow = dict[str, object]

# Opacity applied to a column whose weight is zero (excluded from the score).
# Matches the original faded look so it clearly reads as "off".
ZERO_WEIGHT_OPACITY = 0.4

# Alpha used to composite table-cell colormap colours over white: keeps the
# dark cell text legible while leaving the hue punchy (a lower alpha washes the
# colour steps out to pastel). Deliberately theme-independent — the cell
# palette is calibrated data-ink shared by light and dark mode.
TABLE_CELL_ALPHA = 0.85

# Metric key declaring that its values are calculated from its thresholds, so they
# cannot be rescored against changed thresholds without rerunning the analysis
THRESHOLD_DEPENDENT_KEY = "threshold_dependent"


def dump_json(data: Any, filename: Path | str) -> None:
    """
    Save data as json, without overwriting the saved file if writing fails.

    Data is written to a temporary file in the same directory, which replaces the
    saved file only once it has been written successfully. Saved tables preserve
    results that cannot be recovered without rerunning the analysis, so a failed
    write must leave them intact. The temporary file is named for the current
    process, so concurrent writes cannot overwrite each other's data.

    Parameters
    ----------
    data
        Data to save.
    filename
        Filename to save data as.
    """
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf8") as file:
            json.dump(data, file)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def check_frame_count(traj: Trajectory, n_frames: int) -> None:
    """
    Check that a trajectory has every frame of a finished run.

    Parameters
    ----------
    traj
        Open trajectory.
    n_frames
        Number of frames in a finished run, including the starting frame.

    Raises
    ------
    ValueError
        If the trajectory has fewer than ``n_frames`` frames.
    """
    if len(traj) < n_frames:
        raise ValueError(f"incomplete run: {len(traj)} of {n_frames} frames")


def build_dispersion_name_map(
    models: Iterable[str] | None = None,
    suffix: str = "-D3",
) -> dict[str, str]:
    """
    Return a suffix map for models requiring runtime dispersion corrections.

    Parameters
    ----------
    models
        Iterable of model identifiers to inspect. Default is all defined models, so
        display names are also correct for models outside the current analysis run.
    suffix
        String appended to model names that need the dispersion correction indicator.
        Defaults to "-D3" for D3 dispersion corrections.

    Returns
    -------
    dict[str, str]
        Mapping of model -> display name for models not trained with dispersion.
    """
    models = tuple(get_model_names() if models is None else models)

    configs, _ = load_model_configs(models)
    name_map: dict[str, str] = {}

    for model in models:
        if configs[model]["trained_on_dispersion"]:
            continue
        dispersion_kwargs = configs[model].get("dispersion_kwargs") or {}
        label = dispersion_kwargs.get("label")
        suffix_to_use = (
            label.strip() if isinstance(label, str) and label.strip() else suffix
        )
        if not suffix_to_use.startswith("-"):
            suffix_to_use = f"-{suffix_to_use}"
        name_map[model] = f"{model}{suffix_to_use}"

    return name_map


def load_metrics_config(
    config_path: Path,
) -> tuple[Thresholds, dict[str, str], dict[str, float]]:
    """
    Load metric thresholds and tooltips from a YAML configuration file.

    Parameters
    ----------
    config_path
        Path to the YAML file containing metric definitions.

    Returns
    -------
    tuple[Thresholds, dict[str, str], dict[str, float]]
        Mapping of metric thresholds, tooltips, and weights.
    """
    if not config_path.exists():
        msg = f"Metrics configuration file not found: {config_path}"
        raise FileNotFoundError(msg)

    with config_path.open(encoding="utf8") as stream:
        data = safe_load(stream)

    metrics_data = data.get("metrics", {})
    thresholds: Thresholds = {}
    tooltips: dict[str, str] = {}
    weights: dict[str, float] = {}

    for metric_name, metric_config in metrics_data.items():
        good_value = float(metric_config["good"])
        bad_value = float(metric_config["bad"])

        if "unit" not in metric_config:
            raise KeyError(
                f"Metric '{metric_name}' must define a 'unit' entry in {config_path}"
            )

        if metric_config["unit"] is not None:
            unit_value = str(metric_config["unit"]).strip()
        else:
            unit_value = "-"
        validate_metric_reference(metric_config, f"{config_path} [{metric_name}]")
        level_of_theory = metric_config["level_of_theory"]

        metric_threshold: ThresholdEntry = {
            "good": good_value,
            "bad": bad_value,
            "unit": unit_value,
            "level_of_theory": level_of_theory,
        }

        # Only set when declared, so saved tables of other benchmarks are unchanged
        if metric_config.get(THRESHOLD_DEPENDENT_KEY, False):
            metric_threshold[THRESHOLD_DEPENDENT_KEY] = True

        thresholds[metric_name] = metric_threshold

        tooltip = metric_config.get("tooltip")

        if tooltip is None or tooltip == "":
            msg = (
                f"Metric '{metric_name}' in '{config_path}' must define a non-empty "
                "'tooltip' entry."
            )
            raise ValueError(msg)

        tooltip_text = tooltip.strip()
        tooltip_lines = [tooltip_text]
        if unit_value and unit_value not in ("", "-"):
            tooltip_lines[0] = f"{tooltip_lines[0]} [{unit_value}]"
        if level_of_theory:
            tooltip_lines.append(f"Level of theory: {level_of_theory}")
        markdown_value = "\n".join(tooltip_lines).replace("\n", "  \n")
        tooltips[metric_name] = {
            "value": markdown_value,
            "type": "markdown",
        }

        weights[metric_name] = float(metric_config.get("weight", 1.0))

    return thresholds, tooltips, weights


def mae(ref: list, prediction: list) -> float:
    """
    Get mean absolute error.

    Parameters
    ----------
    ref
        Reference data.
    prediction
        Predicted data.

    Returns
    -------
    float
        Mean absolute error. NaN if any data is missing.
    """
    if len(ref) != len(prediction) or not len(ref) or np.isnan(np.sum(prediction)):
        return np.nan
    return mean_absolute_error(ref, prediction)


def mape(ref: list, prediction: list) -> float:
    """
    Get mean absolute percentage error.

    Parameters
    ----------
    ref
        Reference data.
    prediction
        Predicted data.

    Returns
    -------
    float
        Mean absolute percentage error, as a percentage.
    """
    if not np.isfinite(np.sum(ref) + np.sum(prediction)):
        return np.nan
    return mean_absolute_percentage_error(ref, prediction) * 100


def rmse(ref: list, prediction: list) -> float:
    """
    Get root mean squared error.

    Parameters
    ----------
    ref
        Reference data.
    prediction
        Predicted data.

    Returns
    -------
    float
        Root mean squared error. NaN if any data is missing.
    """
    if len(ref) != len(prediction) or not len(ref) or np.isnan(np.sum(prediction)):
        return np.nan
    return np.sqrt(mean_squared_error(ref, prediction))


def count_valid(values: Iterable[float | None]) -> int:
    """
    Count values from successful calculations, ignoring `None` and NaN.

    Parameters
    ----------
    values
        Values to count, typically predictions for a single model.

    Returns
    -------
    int
        Number of valid values.
    """
    return sum(1 for value in values if value is not None and np.isfinite(value))


def correlator(x: list, y: list) -> float:
    """
    Compute the covariance between two data series.

    This is just a simple helper function to wrap
    np.cov()

    Parameters
    ----------
    x
        First data series.
    y
        Second data series.

    Returns
    -------
    float
        Covariance between the two data series.
    """
    return np.cov(x, y, ddof=0)[0, 1]


def block_estimate(
    *values,
    block_size: int,
    estimator=np.mean,
) -> tuple[float, float]:
    """
    Compute an observable and its standard error using block averaging.

    Parameters
    ----------
    *values
        One or more aligned input data series.
    block_size
        Number of samples in each block.
    estimator
        Function used to compute the observable.

    Returns
    -------
    value
        Observable computed over the full dataset.
    stderr
        Standard error estimated from the block values.
    """
    arrays = [np.asarray(value) for value in values]

    if not np.all([array.size == arrays[0].size for array in arrays]):
        raise ValueError("Input data series must have the same length.")

    # The central estimate (value, below) is evaluated on the full dataset.
    # For fluctuation-based (ie, nonlinear) observables like cp, compressibility, etc.,
    # this is important because the full variance equals the mean block variance plus
    # the variance of the block means.
    # Averaging block variances therefore omits the positive block cross-contributions
    # and generally underestimates the observable. For linear observables like
    # the density, this does not matter.
    value = estimator(*arrays)

    nblocks = len(arrays[0]) // block_size

    if nblocks < 2:
        return np.nan, np.nan

    # Use the same samples for the central estimate and the block analysis.
    nsamples = nblocks * block_size
    arrays = [array[:nsamples] for array in arrays]

    blocked_arrays = [array.reshape(nblocks, block_size) for array in arrays]

    block_values = np.asarray(
        [estimator(*(array[i] for array in blocked_arrays)) for i in range(nblocks)]
    )

    return (
        value,
        np.std(block_values, ddof=1) / np.sqrt(nblocks),
    )


def maze(ref: list, prediction: list, stderr: list) -> float:
    """
    Get mean absolute z error.

    Parameters
    ----------
    ref
        Reference data.
    prediction
        Predicted data.
    stderr
        Standard errors of the predicted data.

    Returns
    -------
    float
        Mean absolute z error.
    """
    if np.isnan(np.sum(prediction)) or np.isnan(np.sum(stderr)):
        return np.nan

    ref = np.asarray(ref)
    prediction = np.asarray(prediction)
    stderr = np.asarray(stderr)

    if np.any(stderr <= 0):
        return np.nan

    return np.mean(np.abs(ref - prediction) / stderr)


DENSITY_GRID_SIZE = 80
DENSITY_MAX_POINTS_PER_CELL = 5
DENSITY_SAMPLE_SEED = 0


def symlog_transform(values: np.ndarray, scale: float) -> np.ndarray:
    """
    Apply a symmetric logarithmic transform, preserving sign.

    Values well within ``scale`` are mapped near-linearly, while larger magnitudes
    are compressed logarithmically. This keeps small and large values legible on a
    single colour scale, rather than saturating the scale with outliers.

    Parameters
    ----------
    values
        Values to transform.
    scale
        Magnitude below which the transform is approximately linear. Typically the
        "good" threshold for the metric, so values scoring as good stay near zero.

    Returns
    -------
    np.ndarray
        Transformed values.
    """
    return np.sign(values) * np.log10(1 + np.abs(values) / scale)


def sample_density_grid(
    ref_vals: list[float] | np.ndarray,
    pred_vals: list[float] | np.ndarray,
    *,
    grid_size: int = DENSITY_GRID_SIZE,
    max_points_per_cell: int = DENSITY_MAX_POINTS_PER_CELL,
    seed: int = DENSITY_SAMPLE_SEED,
) -> tuple[list[int], list[int], list[list[int]]]:
    """
    Sample indices from a density grid, returning density and cell memberships.

    This is the shared implementation used by ``plot_density_scatter`` so the
    sampling order stays consistent across density-driven artifacts.

    Parameters
    ----------
    ref_vals
        Reference (x-axis) values for all systems, in the same order as the
        data passed to the density scatter fixture.
    pred_vals
        Predicted (y-axis) values, same order as ``ref_vals``.
    grid_size
        Number of bins per axis. Must match ``@plot_density_scatter`` default.
    max_points_per_cell
        Maximum sampled points per cell. Must match decorator default.
    seed
        RNG seed for deterministic sampling. Must match decorator default.

    Returns
    -------
    tuple[list[int], list[int], list[list[int]]]
        ``sampled_indices``: original indices kept in plotting order.
        ``sampled_density``: density value per sampled index.
        ``sampled_mapping``: list of source indices for each sampled point.
    """
    ref_arr = np.asarray(ref_vals, dtype=float)
    pred_arr = np.asarray(pred_vals, dtype=float)

    if ref_arr.size == 0 or pred_arr.size == 0:
        return [], [], []

    # Points cannot be paired
    if ref_arr.size != pred_arr.size:
        warn(
            f"{pred_arr.size} predictions for {ref_arr.size} reference values. "
            "No density plotted.",
            stacklevel=2,
        )
        return [], [], []

    # Drop missing data, so a single NaN cannot make all bins NaN
    valid = np.isfinite(ref_arr) & np.isfinite(pred_arr)
    orig_indices = np.flatnonzero(valid)
    ref_arr = ref_arr[valid]
    pred_arr = pred_arr[valid]

    if ref_arr.size == 0:
        return [], [], []

    delta_x = ref_arr.max() - ref_arr.min()
    delta_y = pred_arr.max() - pred_arr.min()
    eps = 1e-9

    norm_x = np.clip((ref_arr - ref_arr.min()) / max(delta_x, eps), 0.0, 0.999999)
    norm_y = np.clip((pred_arr - pred_arr.min()) / max(delta_y, eps), 0.0, 0.999999)
    bins_x = (norm_x * grid_size).astype(int)
    bins_y = (norm_y * grid_size).astype(int)

    cell_points: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (cx, cy) in enumerate(zip(bins_x, bins_y, strict=True)):
        cell_points[(int(cx), int(cy))].append(int(orig_indices[idx]))

    rng = np.random.default_rng(seed)
    sampled_indices: list[int] = []
    sampled_density: list[int] = []
    sampled_mapping: list[list[int]] = []
    for indices in cell_points.values():
        if len(indices) > max_points_per_cell:
            chosen = rng.choice(indices, size=max_points_per_cell, replace=False)
        else:
            chosen = indices
        density = len(indices)
        for idx in chosen:
            sampled_indices.append(int(idx))
            sampled_density.append(density)
            sampled_mapping.append(indices)

    return sampled_indices, sampled_density, sampled_mapping


def build_density_inputs(
    models: list[str],
    model_results: dict[str, dict[str, Any]],
    property_key: str,
    metric_fn: Callable[[list, list], float],
) -> dict[str, dict[str, Any]]:
    """
    Prepare a model->data mapping for density scatter plots.

    Parameters
    ----------
    models
        Ordered list of model names to include.
    model_results
        Mapping of model -> {"<property_key>": {"ref": [...], "pred": [...]},
        "excluded": int}. These per-model property arrays come from the analysis step
        (e.g. filtered bulk/shear values and metadata).
    property_key
        Key to extract from ``model_results`` for each model (e.g. ``"bulk"`` or
        ``"shear"``).
    metric_fn
        Function that turns the ``ref`` and ``pred`` lists into a single value (for
        example, MAE). This number is stored in the result so the plotting code can show
        it in hover text/annotations.

    Returns
    -------
    dict[str, dict[str, Any]]
        Mapping ready for ``plot_density_scatter``.
    """
    inputs: dict[str, dict[str, Any]] = {}

    for model_name in models:
        stats = model_results.get(model_name, {})
        prop = stats.get(property_key)
        if prop is None:
            inputs[model_name] = {}
            continue
        excluded = stats.get("excluded")

        ref_vals = prop.get("ref", [])
        pred_vals = prop.get("pred", [])
        inputs[model_name] = {
            "ref": ref_vals,
            "pred": pred_vals,
            "metric": metric_fn(ref_vals, pred_vals) if ref_vals else None,
            "meta": {"excluded": excluded} if excluded is not None else {},
        }

    return inputs


def write_density_trajectories(
    *,
    labels_list: list[str],
    ref_vals: list[float],
    pred_vals: list[float],
    struct_dir: Path,
    traj_dir: Path,
    struct_filename_builder: Callable[[str], str],
    grid_size: int = DENSITY_GRID_SIZE,
    max_points_per_cell: int = DENSITY_MAX_POINTS_PER_CELL,
    seed: int = DENSITY_SAMPLE_SEED,
) -> None:
    """
    Write one extxyz trajectory per sampled density point for WEAS display.

    Parameters
    ----------
    labels_list
        Ordered system labels matching ``ref_vals``/``pred_vals``.
    ref_vals
        Reference values passed to the density scatter.
    pred_vals
        Predicted values passed to the density scatter.
    struct_dir
        Directory containing per-system structure files.
    traj_dir
        Output directory for sampled density trajectories.
    struct_filename_builder
        Function to convert each label into the source structure filename.
    grid_size
        Number of bins per axis. Must match ``@plot_density_scatter``.
    max_points_per_cell
        Maximum sampled points per occupied density cell.
    seed
        RNG seed for deterministic sampling.
    """
    _, _, sampled_mapping = sample_density_grid(
        ref_vals,
        pred_vals,
        grid_size=grid_size,
        max_points_per_cell=max_points_per_cell,
        seed=seed,
    )

    traj_dir.mkdir(parents=True, exist_ok=True)

    # Sampling depends on the results, so trajectories from a previous run would
    # otherwise survive as a point the current run did not write
    for stale in traj_dir.glob("*.extxyz"):
        stale.unlink()

    for point_idx, source_indices in enumerate(sampled_mapping):
        frames = []
        for source_idx in source_indices:
            label = labels_list[source_idx]
            struct_path = struct_dir / struct_filename_builder(label)
            if not struct_path.exists():
                continue
            try:
                frames.append(read(struct_path))
            except Exception as exc:
                # An interrupted calculation can leave a truncated structure
                warn(f"Could not read {struct_path}: {exc}", stacklevel=2)

        # Skipped points keep their index, so remaining files match plotted points
        if frames:
            write(traj_dir / f"{point_idx}.extxyz", frames)


def calc_metric_scores(
    metrics_data: list[MetricRow],
    thresholds: Thresholds | None = None,
    normalizer: Callable[[float, float, float], float] | None = None,
) -> list[MetricRow]:
    """
    Calculate all normalised scores.

    Parameters
    ----------
    metrics_data
        Rows data containing model name and metric values.
    thresholds
        Normalisation thresholds keyed by metric name. Each value must be a mapping
        containing ``good``, ``bad``, and ``unit`` entries. Default is `None`.
    normalizer
        Optional function to map (value, good, bad) -> normalised score.
        If `None`, and thresholds are specified, uses `normalize_metric`.

    Returns
    -------
    list[MetricRow]
        Rows data with metric scores in place of values.
    """
    normalizer = normalizer if normalizer is not None else normalize_metric
    cleaned_thresholds = clean_thresholds(thresholds) if thresholds else None

    if cleaned_thresholds is None or not metrics_data:
        return metrics_data

    metric_columns = [
        key for key in metrics_data[0] if key not in {"MLIP", "Score", "id", "link"}
    ]
    threshold_lookup = {
        key: (entry["good"], entry["bad"]) for key, entry in cleaned_thresholds.items()
    }

    metrics_scores = []
    for row in metrics_data:
        new_row = row.copy()

        for key in metric_columns:
            if (value := row.get(key)) is None:
                continue

            if (thresholds_entry := threshold_lookup.get(key)) is None:
                continue

            good, bad = thresholds_entry
            new_row[key] = normalizer(value, good, bad)

        metrics_scores.append(new_row)

    return metrics_scores


def calc_table_scores(
    metrics_data: list[MetricRow],
    weights: dict[str, float] | None = None,
    thresholds: Thresholds | None = None,
    normalizer: Callable[[float, float, float], float] | None = None,
    return_scores: bool = False,
) -> list[MetricRow] | tuple[list[MetricRow], list[MetricRow]]:
    """
    Calculate (normalised) score for each model and add to table data.

    If `thresholds` is not `None`, `normalizer` will be used to normalise the score.

    Parameters
    ----------
    metrics_data
        Rows data containing model name and metric values.
    weights
        Weight for each metric. Default is 1.0 for each metric.
    thresholds
        Normalisation thresholds keyed by metric name. Each value must be a mapping
        with ``good``, ``bad``, and ``unit`` entries. Defauls is `None`.
    normalizer
        Optional function to map (value, good, bad) -> normalised score.
        If `None`, and thresholds are specified, uses `normalize_metric`.
    return_scores
        If True, also return the normalised metric rows used to calculate scores.
        Default is False.

    Returns
    -------
    list[MetricRow] | tuple[list[MetricRow], list[MetricRow]]
        Rows of data with combined score for each model added. If `return_scores` is
        `True`, the normalised metric rows are also returned.
    """
    weights = weights if weights else {}

    metrics_scores = calc_metric_scores(metrics_data, thresholds, normalizer)

    if not metrics_data:
        return metrics_data if not return_scores else (metrics_data, metrics_scores)

    metric_columns = [
        key for key in metrics_data[0] if key not in {"MLIP", "Score", "id", "link"}
    ]
    metric_weights = {key: weights.get(key, 1.0) for key in metric_columns}

    # Decide per column, not per row, so every model's score combines the same
    # columns. A column with a value for nobody is discarded like a zero weight.
    scored_columns = {
        key
        for key in metric_columns
        if metric_weights[key] != 0
        and any(not is_missing_score(row.get(key)) for row in metrics_scores)
    }

    for metrics_row, scores_row in zip(metrics_data, metrics_scores, strict=True):
        weighted_sum = 0.0
        weight_sum = 0.0
        missing = []

        for key in metric_columns:
            score = scores_row[key]
            weight = metric_weights[key]

            if key not in scored_columns:
                continue

            # Missing a value another model has makes this model's score NaN
            if is_missing_score(score):
                missing.append(score)
                continue

            weighted_sum += score * weight
            weight_sum += weight

        if missing and weight_sum == 0 and all(value is None for value in missing):
            # Filtered out rather than failed, so the score is filtered too
            metrics_row["Score"] = None
        elif missing:
            metrics_row["Score"] = "NaN"
        elif weight_sum > 0:
            metrics_row["Score"] = weighted_sum / weight_sum
        else:
            metrics_row["Score"] = None

    if return_scores:
        return metrics_data, metrics_scores

    return metrics_data


# Memoize computed styles: the same (data, cmap, weights, …) recurs constantly as
# callbacks re-render tables (colormap toggles, weight/threshold edits, model
# filters), and the per-cell colormap + contrast maths dominate. Bounded LRU.
# OrderedDict lets hits move to the end and eviction remove the oldest entry.
_TABLE_STYLE_CACHE: OrderedDict[str, list[TableRow]] = OrderedDict()
_TABLE_STYLE_CACHE_MAX = 128
# Dash serves callbacks on a threaded WSGI server, so concurrent renders can hit
# the shared cache at once. Guard the read/insert/evict sequence so a race can't
# corrupt the LRU ordering or pop from a mid-mutation dict.
_TABLE_STYLE_CACHE_LOCK = threading.Lock()


def get_table_style(
    data: list[TableRow],
    *,
    scored_data: list[dict] | None = None,
    normalized: bool = True,
    all_cols: bool = True,
    col_names: list[str] | str | None = None,
    cmap_name: str = DEFAULT_COLORMAP,
    weights: dict[str, float] | None = None,
    score_rows: list[TableRow] | None = None,
) -> list[TableRow]:
    """
    Memoized wrapper around :func:`_compute_table_style`.

    Caches on a JSON key of all inputs; the style is a pure function of them, so a
    repeat call (very common as tables re-render) returns instantly. Falls back to
    a direct compute if the inputs aren't serialisable.

    Parameters
    ----------
    data
        Data from Dash table to be coloured.
    scored_data
        Data with metric values replaced with scores.
    normalized
        Whether metric/score columns have been normalized to between 0 and 1. Default is
        `True`.
    all_cols
        Whether to colour all numerical columns.
    col_names
        Column name or list of names to be coloured.
    cmap_name
        Matplotlib colormap name. Default is ``"viridis_r"``.
    weights
        Current weight per column id. Columns with a weight of ``0`` are excluded
        from the score, so their cells are dimmed to signal they are switched off.
        Default is None.
    score_rows
        Rows that scoring runs on, used to decide which columns hold a value for
        no model. Pass the unfiltered rows when ``data`` is filtered by model.
        Default is `None`, which uses ``data``.

    Returns
    -------
    list[TableRow]
        Conditional style data to apply to table. A fresh list of fresh entry dicts,
        so callers can freely ``+``/append without poisoning the cache.
    """
    try:
        key = json.dumps(
            [
                data,
                scored_data,
                normalized,
                all_cols,
                col_names,
                cmap_name,
                weights,
                score_rows,
            ],
            sort_keys=True,
            default=str,
        )
    except (TypeError, ValueError):
        return _compute_table_style(
            data,
            scored_data=scored_data,
            normalized=normalized,
            all_cols=all_cols,
            col_names=col_names,
            cmap_name=cmap_name,
            weights=weights,
            score_rows=score_rows,
        )

    with _TABLE_STYLE_CACHE_LOCK:
        cached = _TABLE_STYLE_CACHE.get(key)
        if cached is not None:
            _TABLE_STYLE_CACHE.move_to_end(key)

    if cached is None:
        # Compute outside the lock so an expensive miss doesn't serialise other
        # threads; a rare duplicate compute on a concurrent miss is harmless.
        cached = _compute_table_style(
            data,
            scored_data=scored_data,
            normalized=normalized,
            all_cols=all_cols,
            col_names=col_names,
            cmap_name=cmap_name,
            weights=weights,
            score_rows=score_rows,
        )
        with _TABLE_STYLE_CACHE_LOCK:
            _TABLE_STYLE_CACHE[key] = cached
            if len(_TABLE_STYLE_CACHE) > _TABLE_STYLE_CACHE_MAX:
                _TABLE_STYLE_CACHE.popitem(last=False)
    # Copy the nested "if" filter too: a one-level copy would hand every caller
    # the same rule object that lives in the process-wide cache.
    return [
        {**entry, "if": dict(entry["if"])} if "if" in entry else dict(entry)
        for entry in cached
    ]


def _column_is_scored(rows: list[TableRow], col: str) -> bool:
    """
    Check whether a column holds a usable value for any model.

    Parameters
    ----------
    rows
        Rows that scoring runs on.
    col
        Column identifier to check.

    Returns
    -------
    bool
        `True` if any row holds a numeric value in the column.
    """
    for row in rows:
        value = row.get(col)
        if is_missing_score(value):
            continue
        try:
            float(value)
        except (TypeError, ValueError):
            continue
        return True
    return False


def _compute_table_style(
    data: list[TableRow],
    *,
    scored_data: list[dict] | None = None,
    normalized: bool = True,
    all_cols: bool = True,
    col_names: list[str] | str | None = None,
    cmap_name: str = DEFAULT_COLORMAP,
    weights: dict[str, float] | None = None,
    score_rows: list[TableRow] | None = None,
) -> list[TableRow]:
    """
    Viridis-style colormap for Dash DataTable.

    Parameters
    ----------
    data
        Data from Dash table to be coloured.
    scored_data
        Data with metric values replaced with scores.
    normalized
        Whether metric/score columns have been normalized to between 0 and 1. Default is
        `True`.
    all_cols
        Whether to colour all numerical columns.
    col_names
        Column name or list of names to be coloured.
    cmap_name
        Matplotlib colormap name. Default is ``"viridis_r"``.
    weights
        Current weight per column id. Columns with a weight of ``0`` are excluded
        from the score, so their cells are dimmed to signal they are switched off.
        Default is None.
    score_rows
        Rows that scoring runs on, used to decide which columns hold a value for
        no model at all. Default is `None`, which uses ``data``.

    Returns
    -------
    list[TableRow]
        Conditional style data to apply to table.
    """
    cmap = colormaps[cmap_name]

    def rgb_from_val(
        val: float, vmin: float, vmax: float, cmap: Colormap
    ) -> tuple[int, int, int]:
        """
        Get RGB values for a cell.

        Parameters
        ----------
        val
            Value to colour.
        vmin
            Minimum value in column.
        vmax
            Maximum value in column.
        cmap
            Colour map for cell colours.

        Returns
        -------
        tuple[int, int, int]
            RGB colour channels from 0 to 255.
        """
        norm = (val - vmin) / (vmax - vmin) if vmax != vmin else 0
        rgba = cmap(norm)
        # Composite over white (see TABLE_CELL_ALPHA) so the numbers drawn on
        # top stay legible with a crisp good/bad signal.
        return tuple(
            int(255 * (TABLE_CELL_ALPHA * channel + (1 - TABLE_CELL_ALPHA)))
            for channel in rgba[:3]
        )

    def text_colour_for_background(rgb: tuple[int, int, int]) -> str:
        """
        Choose black or white text for the given cell background.

        Parameters
        ----------
        rgb
            RGB colour channels from 0 to 255.

        Returns
        -------
        str
            Text colour with the stronger contrast against the background.
        """
        linear_channels = []
        for channel in rgb:
            scaled = channel / 255
            if scaled <= 0.03928:
                linear_channels.append(scaled / 12.92)
            else:
                linear_channels.append(((scaled + 0.055) / 1.055) ** 2.4)

        r, g, b = linear_channels
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        contrast_with_black = (luminance + 0.05) / 0.05
        contrast_with_white = 1.05 / (luminance + 0.05)
        return "black" if contrast_with_black >= contrast_with_white else "white"

    if not data:
        return []

    style_data_conditional: list[TableRow] = []

    # All columns other than MLIP and ID (not displayed) should be coloured
    if all_cols:
        cols = data[0].keys() - {"MLIP", "id"}
    elif col_names:
        if isinstance(col_names, str):
            cols = [col_names]
    else:
        raise ValueError("Specify either all_cols=True or provide col_name.")

    for col in cols:
        if col not in data[0]:
            raise ValueError(f"Column '{col}' not found in data.")

    unscored_columns: set[str] = set()

    for col in cols:
        numeric_entries: list[tuple[object, float, float]] = []
        none_row_indices: list[int] = []  # Track rows with None values
        nan_row_indices: list[int] = []  # Track rows with NaN values
        for i, row in enumerate(data):
            if col not in row:
                continue
            raw_value = row[col]
            # Track missing values separately for styling
            is_none = raw_value is None
            is_nan = (
                isinstance(raw_value, float) and np.isnan(raw_value)
            ) or raw_value == "NaN"
            if is_none:
                none_row_indices.append(i)
                continue
            if is_nan:
                nan_row_indices.append(i)
                continue
            # Skip if unable to convert to float
            try:
                numeric_value = float(raw_value)
            except (TypeError, ValueError):
                nan_row_indices.append(i)
                continue

            # Get scored value, if is exists
            try:
                scored_value = float(scored_data[i][col])
            except (TypeError, ValueError, IndexError):
                scored_value = raw_value

            numeric_entries.append((raw_value, numeric_value, scored_value))

        # Apply styling for None values: gray hashed pattern
        for row_idx in none_row_indices:
            mlip_name = data[row_idx].get("MLIP", "")
            style_data_conditional.append(
                {
                    "if": {
                        "filter_query": f"{{MLIP}} = '{mlip_name}'",
                        "column_id": col,
                    },
                    "backgroundColor": "var(--mlpeg-table-missing-bg, #e0e0e0)",
                    "backgroundImage": (
                        "repeating-linear-gradient("
                        "45deg, "
                        "transparent, "
                        "transparent 5px, "
                        "var(--mlpeg-table-missing-stripe, #d0d0d0) 5px, "
                        "var(--mlpeg-table-missing-stripe, #d0d0d0) 10px"
                        ")"
                    ),
                    "color": "transparent",
                    "fontStyle": "italic",
                }
            )

        # Apply styling for NaN values: red-tinted hash
        for row_idx in nan_row_indices:
            mlip_name = data[row_idx].get("MLIP", "")
            style_data_conditional.append(
                {
                    "if": {
                        "filter_query": f"{{MLIP}} = '{mlip_name}'",
                        "column_id": col,
                    },
                    "backgroundColor": "var(--mlpeg-table-nan-bg, #f4e3e3)",
                    "backgroundImage": (
                        "repeating-linear-gradient("
                        "45deg, "
                        "transparent, "
                        "transparent 5px, "
                        "var(--mlpeg-table-nan-stripe, #e6bcbc) 5px, "
                        "var(--mlpeg-table-nan-stripe, #e6bcbc) 10px"
                        ")"
                    ),
                    "color": "transparent",
                    "fontStyle": "italic",
                }
            )

        if not numeric_entries:
            # Scored for nobody, so dim it like a zero weight. Checked against
            # the rows scoring uses, so hiding a model cannot switch a column off.
            if col not in RESERVED_TABLE_COLUMNS and not _column_is_scored(
                score_rows if score_rows is not None else data, col
            ):
                unscored_columns.add(col)
            continue

        numeric_values = [numeric for _, numeric, _ in numeric_entries]

        # Use thresholds
        if normalized:
            min_value, max_value = 1, 0
        else:
            min_value = min(numeric_values)
            max_value = max(numeric_values)

        for raw_value, _, scored_value in numeric_entries:
            background_rgb = rgb_from_val(scored_value, min_value, max_value, cmap)
            background_color = (
                f"rgb({background_rgb[0]}, {background_rgb[1]}, {background_rgb[2]})"
            )
            style_data_conditional.append(
                {
                    "if": {
                        "filter_query": f"{{{col}}} = {raw_value}",
                        "column_id": col,
                    },
                    "backgroundColor": background_color,
                    "color": text_colour_for_background(background_rgb),
                }
            )

    # Dim any column switched off, by a zero weight or by holding no value
    dimmed = unscored_columns.union(
        column for column, weight in (weights or {}).items() if weight == 0
    )
    for column in sorted(dimmed):
        style_data_conditional.append(
            {"if": {"column_id": column}, "opacity": ZERO_WEIGHT_OPACITY}
        )

    return style_data_conditional


def update_score_style(
    data: list[MetricRow],
    weights: dict[str, float] | None = None,
    thresholds: Thresholds | None = None,
) -> tuple[list[MetricRow], list[TableRow]]:
    """
    Update table scores and table styles.

    Parameters
    ----------
    data
        Rows data containing model name and metric values.
    weights
        Weight for each metric. Default is `None`.
    thresholds
        Normalisation thresholds keyed by metric name. Each value must be a mapping
        with ``good``, ``bad``, and ``unit`` entries. Default is `None`.

    Returns
    -------
    tuple[list[MetricRow], list[TableRow]]
        Updated table rows and style data.
    """
    weights = clean_weights(weights)
    data, scored_data = calc_table_scores(data, weights, thresholds, return_scores=True)
    style = get_table_style(data, scored_data=scored_data)
    return data, style


def normalize_metric(
    value: float, good_threshold: float, bad_threshold: float
) -> float | None:
    """
    Normalize a metric value to [0.0, 1.0].

    `good_threshold` is mapped to 1.0 and `bad_threshold` mapped to 0.0. Values beyond
    these thresholds are clipped to 0.0 and 1.0.

    Works regardless of whether `good_threshold` > `bad_threshold` or
    `good_threshold` < `bad_threshold`.

    Parameters
    ----------
    value
        The metric value to normalise.
    good_threshold
        Threshold that maps to score 1.0.
    bad_threshold
        Threshold that maps to score 0.0.

    Returns
    -------
    float | None
        Normalized score between 0 and 1, or `None` if normalisation process
        raises an error.
    """
    if value is None or good_threshold is None or bad_threshold is None:
        return None

    try:
        # Handle NaNs robustly
        if np.isnan([value, good_threshold, bad_threshold]).any() or value == "NaN":
            return np.nan
    except TypeError:
        return np.nan

    if good_threshold == bad_threshold:
        return 1.0 if value == good_threshold else 0.0

    # Linear map: Y -> 0, X -> 1
    t = (value - bad_threshold) / (good_threshold - bad_threshold)

    # Clip to [0, 1] and turn -0.0 into 0.0. Dash saves Store data as JSON,
    # which reads -0.0 back as 0.0; returning 0.0 directly keeps the stored
    # score stable across page loads.
    return max(min(1.0, float(t)), 0.0) + 0.0


def clean_info(info: dict[str, Any] | list[Any]) -> None:
    """
    Ensure all data is JSON serializable.

    Parameters
    ----------
    info
        Dictionary of info to clean.
    """
    if isinstance(info, list):
        for i, item in enumerate(info):
            if isinstance(item, dict | list):
                clean_info(item)
            else:
                if isinstance(item, np.int64):
                    info[i] = int(item)

    elif isinstance(info, dict):
        for key, value in info.items():
            if isinstance(value, dict | list):
                clean_info(value)

            if isinstance(value, np.int64):
                info[key] = int(value)


def check_dataset(dataset_path: Path) -> None:
    """
    Skip the module if the dataset saved by the calculation is unavailable.

    The calculation copies the downloaded dataset into its outputs, so the
    analysis does not need to download the input data again.

    Parameters
    ----------
    dataset_path
        Path to the dataset within the calculation outputs.
    """
    if not dataset_path.exists():
        pytest.skip(
            f"{dataset_path} does not exist. Please run the calculation.",
            allow_module_level=True,
        )


def get_struct_info(
    *,
    calc_path: Path,
    model_name: str = "mock",
    glob_pattern: str = "*.xyz",
    sort_key: Callable | None = None,
    index: int | str = ":",
    info_keys: list[str] | None = None,
    write_info: bool = True,
    write_structs: bool = True,
    struct_name_key: str | None = None,
    out_path: Path | None = None,
    include_filenames: bool = False,
    include_dirs: bool = False,
    per_file_info: dict[str, Callable[[list[Atoms]], Any]] | None = None,
) -> dict[str, Any]:
    """
    Get info from structure files and optionally write out info structures.

    Typically used in analysis where many calculation output structures are read to
    extract data saved to info, such as labels for scatter plot hoverdata. `write_info`
    should usually be set to `True` to store elemental info, as this is required for
    filtering.

    Parameters
    ----------
    calc_path
        Path to calculation outputs.
    model_name
        Model name to read structures for. Default is "mock".
    glob_pattern
        Glob pattern to match structure files.
    sort_key
        Key passed to `sorted` when sorting files returned by glob. Default is `None`.
    index
        Index to read from structure files. Default is ":".
    info_keys
        List of info keys to extract from structure files. Default is None.
    write_info
        Whether to write out info for each system. Default is True. Requires `out_path`.
    write_structs
        Whether to write out structure files for each system. Default is `True` if
        `out_path` is specified.
    struct_name_key
        If set (and `write_structs` is `True`), write one file per frame named by this
        info key (e.g. a material ID) instead of one combined file per input file.
        Default is None.
    out_path
        Path to write out info for each system. Required if `write_info` is `True`.
    include_filenames
        Whether to include filenames in the output info. Default is False.
    include_dirs
        Whether to include directory names in the output info. Default is False.
    per_file_info
        Per-file info extractors. Each callable receives all frames from the file
        and should return one value to append. Default is None.

    Returns
    -------
    dict[str, Any]
        Dictionary of system info for all systems.
    """
    if out_path is None and (write_info or write_structs):
        raise ValueError(
            "`out_path` must be specified if `write_info` or `write_structs` is `True`."
        )

    info_keys = info_keys or []
    per_file_info = per_file_info or {}
    info = {"elements": []} | {key: [] for key in info_keys}

    if include_filenames:
        info["filenames"] = []

    if include_dirs:
        info["dirs"] = []

    for key in per_file_info:
        info[key] = []

    model_dir = calc_path / model_name
    if not model_dir.exists():
        pytest.skip(
            f"{model_dir} does not exist. Please run mock calculation.",
            allow_module_level=True,
        )

    files = sorted(model_dir.glob(glob_pattern), key=sort_key)
    if not files:
        pytest.skip(
            f"No file matches in {model_dir}. Please run mock calculation.",
            allow_module_level=True,
        )

    for file in files:
        if include_filenames:
            info["filenames"].append(file.stem)

        if include_dirs:
            info["dirs"].append(file.parent.name)

        structs = read(file, index=index)
        if isinstance(structs, Atoms):
            structs = [structs]
        if per_file_info:
            all_structs = structs if index == ":" else read(file, index=":")
            if isinstance(all_structs, Atoms):
                all_structs = [all_structs]
            for key, extractor in per_file_info.items():
                info[key].append(extractor(all_structs))
        for struct in structs:
            for key in info_keys:
                info[key].append(struct.info.get(key))
            info["elements"].append(sorted(set(struct.get_chemical_symbols())))
        if write_structs:
            (out_path / model_name).mkdir(parents=True, exist_ok=True)
            if struct_name_key is None:
                write(out_path / model_name / file.name, structs)
            else:
                for struct in structs:
                    write(
                        out_path / model_name / f"{struct.info[struct_name_key]}.xyz",
                        struct,
                    )

    if write_info:
        out_path.mkdir(parents=True, exist_ok=True)
        out_file = out_path / "info.json"
        with out_file.open("w", encoding="utf8") as f:
            clean_info(info)
            json.dump(info, f, indent=1)

    return info


def write_element_info(elements: list[list[str]], out_path: Path) -> None:
    """
    Write out element info for benchmarks with a known, fixed set of elements.

    Allows elemental info to be saved for filtering without reading mock
    calculation outputs, which may be expensive to generate for little benefit,
    such as for molecular dynamics benchmarks.

    Parameters
    ----------
    elements
        Elements in each system of the benchmark.
    out_path
        Path to write out info.
    """
    out_path.mkdir(parents=True, exist_ok=True)
    with (out_path / "info.json").open("w", encoding="utf8") as f:
        json.dump({"elements": elements}, f, indent=1)


def write_struct_info(
    data_path: Path | list[Path], out_path: Path, index: str = ":"
) -> None:
    """
    Write out element info on structures used in benchmark.

    Typically used when structures are not iterated through during analysis, but
    elemental info is still required for filtering.

    Parameters
    ----------
    data_path
        Path to calculation structure file or list of paths.
    out_path
        Path to write out info.
    index
        Index to read from structure files. Default is ":".
    """
    elements = []

    if isinstance(data_path, Path):
        data_path = [data_path]

    for path in data_path:
        if not path.exists():
            pytest.skip(
                f"{path} does not exist. Please run mock calculation.",
                allow_module_level=True,
            )

        structs = read(path, index=index)
        if isinstance(structs, Atoms):
            structs = [structs]
        for struct in structs:
            elements.append(sorted(set(struct.get_chemical_symbols())))

    elements = sorted({e for sublist in elements for e in sublist})

    out_path.mkdir(parents=True, exist_ok=True)
    with (out_path / "info.json").open("w", encoding="utf8") as f:
        json.dump({"elements": elements}, f, indent=1)
