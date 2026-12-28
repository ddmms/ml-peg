"""Update saved table metadata without re-running the analysis."""

from __future__ import annotations

import json
from pathlib import Path
from warnings import warn

from yaml import safe_load

from ml_peg.analysis import ANALYSIS_ROOT
from ml_peg.analysis.utils.utils import (
    THRESHOLD_DEPENDENT_KEY,
    calc_table_scores,
    dump_json,
    load_metrics_config,
)
from ml_peg.app import APP_ROOT

# Keys identifying a saved benchmark table, as written by `build_table`
TABLE_KEYS = frozenset({"data", "columns", "thresholds", "weights"})

# Columns of a table that are not metrics
NON_METRIC_COLUMNS = frozenset({"MLIP", "Score", "id", "link"})

DATA_ROOT = APP_ROOT / "data"

METRICS_FILENAME = "metrics.yml"

# Saved tables are small, so larger files (figures, trajectories) are not parsed
MAX_TABLE_BYTES = 10_000_000


def is_table(path: Path) -> bool:
    """
    Check whether a json file is a saved benchmark table.

    Parameters
    ----------
    path
        Path to the json file.

    Returns
    -------
    bool
        Whether the file contains the metadata saved for a benchmark table.
    """
    try:
        if path.stat().st_size > MAX_TABLE_BYTES:
            return False
        with path.open() as fp:
            contents = json.load(fp)
    except (OSError, json.JSONDecodeError):
        return False

    return isinstance(contents, dict) and TABLE_KEYS <= contents.keys()


def supports_metadata_only(metrics_path: Path) -> bool:
    """
    Check whether a benchmark's saved tables can be updated without being rerun.

    Metrics calculated from their thresholds, such as penalties applied in units of
    the bad threshold, must set ``threshold_dependent: true`` in the metrics
    configuration file. Rescoring their saved values against changed thresholds would
    otherwise score values that are no longer meaningful.

    Parameters
    ----------
    metrics_path
        Path to the metrics configuration file.

    Returns
    -------
    bool
        Whether metadata of the benchmark's tables can be updated on its own. `False`
        if any of its metrics is calculated from its thresholds.
    """
    config = safe_load(metrics_path.read_text(encoding="utf8")) or {}

    return not any(
        (metric or {}).get(THRESHOLD_DEPENDENT_KEY, False)
        for metric in (config.get("metrics") or {}).values()
    )


def find_tables(data_dir: Path) -> list[Path]:
    """
    Find saved benchmark tables for a benchmark.

    Parameters
    ----------
    data_dir
        Directory containing the benchmark's saved app data.

    Returns
    -------
    list[Path]
        Paths to all saved tables in the directory, sorted by filename.
    """
    if not data_dir.is_dir():
        return []

    return sorted(path for path in data_dir.glob("*.json") if is_table(path))


def update_table_metadata(table_path: Path, metrics_path: Path) -> None:
    """
    Update metadata of a saved table, and recalculate scores.

    Thresholds, weights, tooltips and levels of theory are reloaded from the metrics
    configuration file, and scores are recalculated from the saved metric values.
    Metrics missing from the configuration file keep their saved metadata.

    Parameters
    ----------
    table_path
        Path to the saved table to update.
    metrics_path
        Path to the metrics configuration file to load metadata from.
    """
    with table_path.open() as fp:
        table = json.load(fp)

    thresholds, tooltips, weights = load_metrics_config(metrics_path)

    metrics = [
        column["id"]
        for column in table["columns"]
        if column["id"] not in NON_METRIC_COLUMNS
    ]

    missing = [metric for metric in metrics if metric not in thresholds]
    if missing:
        warn(
            f"Metrics {', '.join(missing)} in {table_path} are not defined in "
            f"{metrics_path}. Their saved metadata will be preserved.",
            stacklevel=2,
        )

    new_thresholds = {
        metric: thresholds.get(metric, table["thresholds"].get(metric))
        for metric in metrics
    }
    new_weights = {
        metric: weights.get(metric, table["weights"].get(metric, 1.0))
        for metric in metrics
    }

    # Preserve tooltips for the MLIP and Score columns, and any undefined metrics
    tooltip_header = table.get("tooltip_header", {}) | {
        metric: tooltip for metric, tooltip in tooltips.items() if metric in metrics
    }

    table["data"] = calc_table_scores(
        metrics_data=table["data"],
        thresholds=new_thresholds,
        weights=new_weights,
    )
    table["thresholds"] = new_thresholds
    table["weights"] = new_weights
    table["tooltip_header"] = tooltip_header
    table["metric_levels_of_theory"] = {
        metric: (new_thresholds[metric] or {}).get("level_of_theory")
        for metric in metrics
    }

    dump_json(table, table_path)

    print(f"Updated metadata and scores in {table_path}")


def update_metadata(category: str = "*", test: str = "*") -> None:
    """
    Update metadata of all saved tables matching a category and test.

    Parameters
    ----------
    category
        Category to update metadata for. Default is `*`, corresponding to all
        categories.
    test
        Test to update metadata for. Default is `*`, corresponding to all tests.
    """
    test_dirs = sorted(
        {path.parent for path in ANALYSIS_ROOT.glob(f"{category}/{test}/analyse_*.py")}
    )
    if not test_dirs:
        raise ValueError(
            f"No tests were found matching {category}/{test}/analyse_*.py in "
            f"{ANALYSIS_ROOT}"
        )

    updated = 0
    for test_dir in test_dirs:
        metrics_path = test_dir / METRICS_FILENAME
        if not metrics_path.exists():
            warn(
                f"No {METRICS_FILENAME} found for {test_dir.name}. Skipping.",
                stacklevel=2,
            )
            continue

        if not supports_metadata_only(metrics_path):
            warn(
                f"Metrics of {test_dir.name} are calculated from its thresholds, so "
                "its metadata cannot be updated on its own. Please rerun its analysis "
                f"in full to apply the current {METRICS_FILENAME}. Skipping.",
                stacklevel=2,
            )
            continue

        tables = find_tables(
            DATA_ROOT / test_dir.parent.name / test_dir.name,
        )
        if not tables:
            print(f"No saved tables found for {test_dir.name}. Skipping.")
            continue

        for table_path in tables:
            update_table_metadata(table_path, metrics_path)
            updated += 1

    print(f"Updated metadata for {updated} table(s)")
