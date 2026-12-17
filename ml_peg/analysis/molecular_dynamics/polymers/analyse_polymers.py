"""Analyse the polymer-density benchmark."""

from __future__ import annotations

import functools
import logging
import pathlib

import ase.io
import ase.io.trajectory as ase_traj
import ase.units as ase_units
import numpy as np
import pandas as pd
import pytest

from ml_peg import app, calcs
from ml_peg.analysis.utils import decorators
from ml_peg.analysis.utils import utils as analysis_utils
from ml_peg.analysis.utils.timeseries import (
    MetricEstimate,
    TimeSeriesEstimate,
    bootstrap_metric,
    estimate_mean,
)
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

LOG = logging.getLogger(__name__)

MODELS = get_model_names(current_models)
DISPERSION_NAME_MAP = analysis_utils.build_dispersion_name_map(MODELS)
PRECOMPUTED_DENSITY_MODELS: tuple[str, ...] = (
    "MACE-OFF23-S",
    "PCFF",
    "uma-s-1p1-omol",
    "Vivace",
)

AU_TO_G_CM3 = 1e24 / ase_units.mol
PRODUCTION_STAGE = "23_step22_final_npt"

CALC_PATH = calcs.CALCS_ROOT / "molecular_dynamics" / "polymers" / "outputs"
DATA_CSV = (
    calcs.CALCS_ROOT / "molecular_dynamics" / "polymers" / "resources" / "data.csv"
)
POLYMER_SETS_DIR = (
    calcs.CALCS_ROOT / "molecular_dynamics" / "polymers" / "resources" / "polymer_sets"
)
POLYMER_SETS: dict[str, frozenset[str]] = {
    "MAE (small)": frozenset((POLYMER_SETS_DIR / "small.txt").read_text().splitlines()),
    "MAE (medium)": frozenset(
        (POLYMER_SETS_DIR / "medium.txt").read_text().splitlines()
    ),
    "MAE (large)": frozenset((POLYMER_SETS_DIR / "large.txt").read_text().splitlines()),
    "MAE (X-large)": frozenset(
        (POLYMER_SETS_DIR / "x-large.txt").read_text().splitlines()
    ),
}
OUT_PATH = app.APP_ROOT / "data" / "molecular_dynamics" / "polymers"
REFERENCE_STRUCTURES_DIR = CALC_PATH / "reference"
TRAJECTORY_MODEL_NAMES = tuple(
    model_name
    for model_name in MODELS
    if any((CALC_PATH / model_name).glob(f"*/{PRODUCTION_STAGE}.traj"))
)
DENSITY_MODEL_NAMES = list(
    dict.fromkeys((*PRECOMPUTED_DENSITY_MODELS, *TRAJECTORY_MODEL_NAMES))
)

METRICS_CONFIG_PATH = pathlib.Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = (
    analysis_utils.load_metrics_config(METRICS_CONFIG_PATH)
)


@functools.cache
def load_polymer_table() -> pd.DataFrame:
    """
    Load the experimental polymer table indexed by polymer id.

    Cached so the CSV is read once per session, however many callers ask for it,
    without reading it during pytest collection.

    Returns
    -------
    pd.DataFrame
        The polymer table indexed by ``id``, sorted alphabetically.
    """
    df = pd.read_csv(DATA_CSV, na_values=["NaN"], encoding="utf-8", comment="%")
    return df.set_index("id").sort_index()


def labels() -> list[str]:
    """
    Return the list of polymer ids covered by the benchmark.

    Returns
    -------
    list[str]
        Polymer ids from ``data.csv``, in sorted order.
    """
    return [str(poly_id) for poly_id in load_polymer_table().index]


def _load_density_csv(model_name: str) -> dict[str, float]:
    """
    Load precomputed model densities from ``outputs/<model>/densities.csv``.

    Parameters
    ----------
    model_name
        Model/output directory name.

    Returns
    -------
    dict[str, float]
        Mapping from polymer id to density in g/cm³.
    """
    csv_path = CALC_PATH / model_name / "densities.csv"
    if not csv_path.exists():
        LOG.warning(f"Missing precomputed density CSV: {csv_path}")
        return {}
    df = pd.read_csv(csv_path, comment="#")
    return dict(
        zip(df["poly_id"].astype(str), df["density"].astype(float), strict=False)
    )


def _write_polymer_structure(
    poly_id: str,
    structs_dir: pathlib.Path,
    atoms=None,
) -> None:
    """
    Write a polymer structure into a model-specific app data directory.

    Parameters
    ----------
    poly_id
        Polymer identifier.
    structs_dir
        Model-specific app data directory.
    atoms
        Final trajectory frame to write. If None, write the input structure.
    """
    if atoms is None:
        input_structure = REFERENCE_STRUCTURES_DIR / f"{poly_id}.xyz"
        if not input_structure.exists():
            return
        atoms = ase.io.read(input_structure)
    ase.io.write(str(structs_dir / f"{poly_id}.xyz"), atoms)


def _open_trajectory(traj_path: pathlib.Path) -> ase_traj.TrajectoryReader | None:
    """
    Open an ASE trajectory for reading; ``None`` if missing or unreadable.

    Parameters
    ----------
    traj_path
        Path to an ASE trajectory file.

    Returns
    -------
    TrajectoryReader | None
        Open reader, or ``None`` if the file is missing or unreadable.
    """
    if not traj_path.exists():
        return None
    try:
        return ase_traj.Trajectory(str(traj_path))
    except (OSError, ValueError, RuntimeError) as err:
        LOG.warning(f"Could not read {traj_path}: {err}")
        return None


def _density_estimate(
    traj: ase_traj.TrajectoryReader, label: str | None = None
) -> TimeSeriesEstimate:
    """
    Average the density (g/cm³) over every frame of an ASE trajectory.

    Parameters
    ----------
    traj
        Open ASE trajectory reader (already known to be non-empty).
    label
        Label to identify the trajectory in warnings.

    Returns
    -------
    TimeSeriesEstimate
        Frame-averaged density in g/cm³, with its uncertainty.
    """
    densities = [
        AU_TO_G_CM3 * float(frame.get_masses().sum()) / float(frame.get_volume())
        for frame in traj
    ]
    return estimate_mean(densities, label=label)


@pytest.fixture
def density_estimates() -> dict[str, list[TimeSeriesEstimate | float]]:
    """
    Get density estimates for all polymers and models, and write final structures.

    Returns
    -------
    dict[str, list[TimeSeriesEstimate | float]]
        Density estimates for each model, aligned to ``labels()``. Precomputed
        densities are floats, without uncertainties. Missing, unreadable, or empty
        trajectories contribute ``NaN``.
    """
    poly_ids = labels()
    results: dict[str, list[TimeSeriesEstimate | float]] = {}

    for model_name in DENSITY_MODEL_NAMES:
        results[model_name] = []
        # Per project convention, the dashboard/app must not read from the
        # calc outputs directory: anything the app needs (here, the final
        # production-stage frame for visualisation) is copied here, into the
        # app's data tree, during analysis.
        csv_densities = (
            _load_density_csv(model_name)
            if model_name in PRECOMPUTED_DENSITY_MODELS
            else {}
        )
        structs_dir = OUT_PATH / model_name
        structs_dir.mkdir(parents=True, exist_ok=True)
        for poly_id in poly_ids:
            traj_path = CALC_PATH / model_name / poly_id / f"{PRODUCTION_STAGE}.traj"
            traj = _open_trajectory(traj_path)
            final_frame = None
            density: TimeSeriesEstimate | float = float("nan")
            if traj is not None and len(traj) > 0:
                # Frames are only read here, so a truncated trajectory raises
                # OSError, ValueError or IndexError. Keep its density as NaN.
                try:
                    final_frame = traj[-1]
                    if poly_id not in csv_densities:
                        # Average over the full production-NPT stage; the
                        # preceding `npt_equilibration` stage is the warm-up window.
                        density = _density_estimate(
                            traj, label=f"{model_name}/{poly_id}"
                        )
                except (OSError, ValueError, IndexError) as err:
                    LOG.warning(f"Could not read {traj_path}: {err}")
            _write_polymer_structure(poly_id, structs_dir, final_frame)

            results[model_name].append(csv_densities.get(poly_id, density))

    return results


@pytest.fixture
@decorators.plot_parity(
    filename=str(OUT_PATH / "figure_polymers.json"),
    title="Polymer densities",
    x_label="Reference density / g/cm^3",
    y_label="Predicted density / g/cm^3",
    hoverdata={"Labels": labels()},
)
def polymer_densities(
    density_estimates: dict[str, list[TimeSeriesEstimate | float]],
) -> dict[str, list[float]]:
    """
    Collect reference and predicted densities for all polymers and models.

    Parameters
    ----------
    density_estimates
        Density estimates for each model.

    Returns
    -------
    dict[str, list[float]]
        ``{"ref": [...], "<model>": [...], ...}`` aligned to ``labels()``, with
        95 % confidence interval half-widths of predictions under ``"pred_err"``.
        Missing, unreadable, or empty trajectories contribute ``NaN``.
    """
    polymer_table = load_polymer_table()
    results: dict[str, list[float]] = {
        "ref": [float(polymer_table.loc[poly_id, "density"]) for poly_id in labels()],
        "pred_err": {},
    }
    for model_name, estimates in density_estimates.items():
        results[model_name] = [
            est.mean if isinstance(est, TimeSeriesEstimate) else est
            for est in estimates
        ]
        results["pred_err"][model_name] = [
            est.ci_95 if isinstance(est, TimeSeriesEstimate) else float("nan")
            for est in estimates
        ]
    return results


@pytest.fixture
def get_mae_by_subset(
    polymer_densities: dict[str, list[float]],
    density_estimates: dict[str, list[TimeSeriesEstimate | float]],
) -> dict[str, dict[str, MetricEstimate | None]]:
    """
    Compute per-subset MAE for each model, with confidence intervals.

    Confidence intervals only include sampling noise within each trajectory, not
    variation between independent simulations (e.g. from chain packing).

    Parameters
    ----------
    polymer_densities
        Output of :func:`polymer_densities`.
    density_estimates
        Density estimates for each model, aligned to ``labels()``.

    Returns
    -------
    dict[str, dict[str, MetricEstimate | None]]
        ``{"MAE (small)": {model: mae, ...}, "MAE (medium)": ..., ...}``.
        A subset MAE is reported only when all polymers in that subset are available.
    """
    poly_ids = labels()
    ref = np.asarray(polymer_densities["ref"], dtype=float)
    result: dict[str, dict[str, MetricEstimate | None]] = {}
    for set_name, poly_set in POLYMER_SETS.items():
        subset_mask = np.array([pid in poly_set for pid in poly_ids])
        model_maes: dict[str, MetricEstimate | None] = {}
        for model_name in DENSITY_MODEL_NAMES:
            pred = np.asarray(polymer_densities[model_name], dtype=float)
            mask = subset_mask & np.isfinite(ref) & np.isfinite(pred)
            model_maes[model_name] = (
                bootstrap_metric(
                    analysis_utils.mae,
                    ref[mask],
                    [
                        est
                        for est, keep in zip(
                            density_estimates[model_name], mask, strict=True
                        )
                        if keep
                    ],
                    note="within-trajectory sampling only",
                )
                if mask.sum() == subset_mask.sum()
                else None
            )
        result[set_name] = model_maes
    return result


@pytest.fixture
@decorators.build_table(
    filename=str(OUT_PATH / "polymers_metrics_table.json"),
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    mlip_name_map=DISPERSION_NAME_MAP,
    weights=DEFAULT_WEIGHTS,
)
def metrics(
    get_mae_by_subset: dict[str, dict[str, MetricEstimate | None]],
) -> dict[str, dict[str, MetricEstimate | None]]:
    """
    Assemble the metric table consumed by the dashboard.

    Parameters
    ----------
    get_mae_by_subset
        Per-subset, per-model MAE in g/cm³.

    Returns
    -------
    dict[str, dict]
        ``{"MAE (small)": {...}, "MAE (medium)": {...}, "MAE (large)": {...}}``.
    """
    return get_mae_by_subset


def test_polymers(metrics: dict[str, dict[str, float]]) -> None:  # noqa: PT019
    """
    Materialize the polymer metric table (no assertions).

    Parameters
    ----------
    metrics
        Per-metric, per-model values produced by :func:`metrics`.
    """
    analysis_utils.get_struct_info(
        calc_path=REFERENCE_STRUCTURES_DIR.parent,
        model_name=REFERENCE_STRUCTURES_DIR.name,
        glob_pattern="*.xyz",
        include_filenames=True,
        write_info=True,
        write_structs=True,
        out_path=OUT_PATH,
    )
