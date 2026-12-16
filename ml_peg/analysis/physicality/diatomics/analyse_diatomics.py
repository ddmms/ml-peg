"""Analyse diatomics benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from warnings import warn

from ase.io import read
import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks

from ml_peg.analysis.utils.decorators import build_table, periodic_curve_gallery
from ml_peg.analysis.utils.utils import load_metrics_config, write_element_info
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.utils.utils import download_s3_data
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
CALC_PATH = CALCS_ROOT / "physicality" / "diatomics" / "outputs"
OUT_PATH = APP_ROOT / "data" / "physicality" / "diatomics"
CURVE_PATH = OUT_PATH / "curves"

# The PBE metrics are defined as in Matbench Discovery, so change them together.
# They skip the repulsive wall above this reference energy (eV) relative to 6 Å
MAX_REF_ENERGY = 5.0
# Energies and forces are compared at this many evenly spaced distances
N_COMPARED = 200
# Wells are only compared for references bound by at least this much (eV)
MIN_BINDING_ENERGY = 0.05
# Repulsive wall positions are compared at these energies (eV) above the well minimum
WALL_ENERGIES = (1.0, 5.0, 10.0, 20.0, 50.0, 100.0)
MISMATCH_METRIC = "Force-energy mismatch"
# Metrics of the homonuclear curves in the range compared to PBE
PBE_METRICS = (
    "Energy MAE vs PBE",
    "Force MAE vs PBE",
    "Bond length error",
    "Well depth error",
    "Wall distance error",
    MISMATCH_METRIC,
)
# Forces on the second atom perpendicular to the bond
OFF_AXIS_FORCES = ["force_x", "force_y"]
WELL_METRICS = ("Bond length error", "Well depth error")
# Not in the Materials Project, so models trained on its elements do not support them.
# Left out of the PBE metrics so that all models are averaged over the same pairs
UNSCORED_PAIRS = ("Po-Po", "At-At", "Rn-Rn", "Fr-Fr", "Ra-Ra")


METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, _ = load_metrics_config(METRICS_CONFIG_PATH)


def load_model_data(model_name: str) -> pd.DataFrame:
    """
    Load diatomic curve data for a model.

    Forces perpendicular to the bond, which is along z, are only stored in the
    trajectories. They are read for the homonuclear pairs, which are compared to PBE,
    and stay NaN without a complete trajectory, so that the pair counts as failed.

    Parameters
    ----------
    model_name
        Model identifier.

    Returns
    -------
    pd.DataFrame
        Dataframe containing pair, distance, energy, and projected force columns, and
        the x and y forces on the second atom for homonuclear pairs.
    """
    model_dir = CALC_PATH / model_name
    csv_path = model_dir / "diatomics.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    df[OFF_AXIS_FORCES] = np.nan
    for pair, df_pair in df[df["element_1"] == df["element_2"]].groupby("pair"):
        try:
            frames = read(model_dir / "diatomics" / f"{pair}.xyz", index=":")
            distances = [atoms.get_distance(0, 1) for atoms in frames]
            np.testing.assert_allclose(distances, df_pair["distance"], atol=1e-6)
            forces = [atoms.get_forces()[1, :2] for atoms in frames]
        # ASE raises many types of errors for truncated files
        except Exception as exc:
            warn(f"No complete {pair} trajectory of {model_name}: {exc}", stacklevel=2)
            continue
        df.loc[df_pair.index, OFF_AXIS_FORCES] = np.array(forces)
    return df


def prepare_pair_series(
    pair_dataframe: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sort and align energy/force series for a diatomic pair.

    Parameters
    ----------
    pair_dataframe
        Pair-specific dataframe.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Distances, shifted energies, and projected forces sorted by decreasing
        distance.
    """
    df_sorted = pair_dataframe.sort_values("distance").drop_duplicates("distance")
    series = df_sorted[["distance", "energy", "force_parallel"]].to_numpy()
    if len(series) < 3:
        return np.array([]), np.array([]), np.array([])

    distances = series[:, 0]
    energies = series[:, 1]
    forces = series[:, 2]

    descending = np.argsort(distances)[::-1]
    distances = distances[descending]
    energies = energies[descending]
    forces = forces[descending]

    shifted_energies = energies - energies[0]
    return distances, shifted_energies, forces


def count_sign_changes(array: np.ndarray, tol: float) -> int:
    """
    Count sign changes in a sequence while ignoring small magnitudes.

    Parameters
    ----------
    array
        Input values.
    tol
        Absolute tolerance below which values are treated as zero.

    Returns
    -------
    int
        Number of sign changes exceeding the specified tolerance.
    """
    if array.size < 3:
        return 0
    clipped = array.copy()
    clipped = clipped[np.abs(clipped) > tol]
    signs = np.sign(clipped)
    sign_flips = signs[:-1] != signs[1:]
    return int(np.sum(sign_flips))


def compute_pair_metrics(
    df_pair: pd.DataFrame,
) -> dict[str, float] | None:
    """
    Compute diagnostics for a single diatomic pair.

    Parameters
    ----------
    df_pair
        Pair-specific dataframe.

    Returns
    -------
    dict[str, float] | None
        Dictionary of metrics, or None if insufficient data.
    """
    distances, shifted_energies, projected_forces = prepare_pair_series(df_pair)
    if distances.size < 3:
        return None

    energy_gradient = np.gradient(shifted_energies, distances)
    energy_curvature = np.gradient(energy_gradient, distances)

    # Energy minima: count gradient sign changes from negative to positive
    # Filter small gradients (< 0.01 eV/Å) to avoid counting noise as minima
    minima = 0
    if energy_gradient.size >= 2:
        # Find minima (invert the signal)
        minima_indices, properties = find_peaks(
            -shifted_energies,
            prominence=0.1,  # Very small prominence catches shallow minima
            width=1,  # Require at least 1 point width
        )
        minima = len(minima_indices)

    inflections = count_sign_changes(energy_curvature, tol=0.5)

    # Force flip calculation: count sign changes in projected forces
    # Use tolerance of 0.01 eV/Å to ignore numerical noise
    force_flip_count = count_sign_changes(projected_forces, tol=1e-2)

    spearman_repulsion = np.nan
    spearman_attraction = np.nan

    try:
        from scipy import stats

        well_index = int(np.argmin(shifted_energies))
        if distances[well_index:].size > 1:
            spearman_repulsion = float(
                stats.spearmanr(
                    distances[well_index:], shifted_energies[well_index:]
                ).statistic
            )
        if distances[:well_index].size > 1:
            spearman_attraction = float(
                stats.spearmanr(
                    distances[:well_index], shifted_energies[:well_index]
                ).statistic
            )
    except Exception:
        pass

    return {
        "Force flips": float(force_flip_count),
        "Energy minima": float(minima),
        "Energy inflections": float(inflections),
        "ρ(E, repulsion)": float(spearman_repulsion),
        "ρ(E, attraction)": float(spearman_attraction),
    }


def bond_length(distances: np.ndarray, energies: np.ndarray) -> float:
    """
    Get the well position from a quadratic fit to the 5 points around the lowest one.

    Parameters
    ----------
    distances
        Distances sorted in increasing order.
    energies
        Energies at ``distances``.

    Returns
    -------
    float
        Distance of the fitted minimum, or of the lowest point if the fit has no minimum
        between the fitted points.
    """
    min_idx = int(np.argmin(energies))
    start_idx = min(max(0, min_idx - 2), max(0, len(distances) - 5))
    fitted = slice(start_idx, start_idx + 5)
    quadratic, linear, _ = np.polyfit(distances[fitted], energies[fitted], 2)
    if quadratic > 0:
        r_min = -linear / (2 * quadratic)
        if distances[fitted].min() <= r_min <= distances[fitted].max():
            return float(r_min)
    return float(distances[min_idx])


def inner_wall(
    distances: np.ndarray, energies: np.ndarray, r_start: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Follow a curve from its well inwards.

    Parameters
    ----------
    distances
        Distances sorted in increasing order.
    energies
        Energies at ``distances``, finite from the last one at or below ``r_start`` on.
    r_start
        Distance at which the compared range starts. The well is the lowest point from
        the last one at or below it outwards.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Decreasing distances, down to the shortest one or the first non-finite energy,
        and energies relative to the well.
    """
    start_idx = int(np.searchsorted(distances, r_start, side="right")) - 1
    well_idx = start_idx + int(np.argmin(energies[start_idx:]))
    distances = distances[well_idx::-1]
    energies = energies[well_idx::-1] - energies[well_idx]
    n_finite = int(np.argmin(np.append(np.isfinite(energies), False)))
    return distances[:n_finite], energies[:n_finite]


def wall_radius(distances: np.ndarray, energies: np.ndarray, energy: float) -> float:
    """
    Get the distance at which the repulsive wall first rises to an energy.

    Parameters
    ----------
    distances
        Distances from the well inwards, in decreasing order.
    energies
        Energies at ``distances`` relative to the well, so the first is zero.
    energy
        Positive energy above the well to reach.

    Returns
    -------
    float
        Distance at which the curve first reaches ``energy``, interpolated linearly
        between the two points around it. NaN if it never does or first falls that far
        below the well (a hole).
    """
    reached = np.flatnonzero(np.abs(energies) >= energy)
    if reached.size == 0 or energies[reached[0]] < 0:
        return np.nan
    crossing = slice(reached[0] - 1, reached[0] + 1)
    return float(np.interp(energy, energies[crossing], distances[crossing]))


def wall_distance_error(
    ref_wall: tuple[np.ndarray, np.ndarray], pred_wall: tuple[np.ndarray, np.ndarray]
) -> float:
    """
    Compare the positions of the repulsive walls of two curves.

    Parameters
    ----------
    ref_wall
        Distances and energies of the reference from ``inner_wall``.
    pred_wall
        Distances and energies of the prediction from ``inner_wall``.

    Returns
    -------
    float
        Mean absolute difference of the wall positions over the ``WALL_ENERGIES`` that
        the reference reaches, or NaN if it reaches none. If the prediction has no wall
        at one of them (too soft, or a hole or a failed calculation comes first), that
        counts as a wall at zero distance.
    """
    errors = []
    for energy in WALL_ENERGIES:
        ref_radius = wall_radius(*ref_wall, energy)
        if np.isnan(ref_radius):
            continue
        pred_radius = wall_radius(*pred_wall, energy)
        errors.append(
            ref_radius if np.isnan(pred_radius) else abs(pred_radius - ref_radius)
        )
    return float(np.mean(errors)) if errors else np.nan


def force_energy_mismatch(
    distances: np.ndarray, energies: np.ndarray, forces: np.ndarray
) -> float:
    """
    Compare the force along the bond to the negative slope of the energy.

    Compares the energy change between neighbouring distances with the work done by the
    splined forces, as that needs no numerical derivative of the energy.

    Parameters
    ----------
    distances
        Distances sorted in increasing order.
    energies
        Energies at ``distances``.
    forces
        Forces on the second atom along the bond at ``distances``.

    Returns
    -------
    float
        Mean absolute difference over the distance range. Zero for conservative forces
        up to the spline error, unless the energy jumps, e.g. at a cutoff.
    """
    work = np.diff(CubicSpline(distances, forces).antiderivative()(distances))
    mismatch = np.abs(np.diff(energies) + work).sum()
    return float(mismatch / (distances[-1] - distances[0]))


def compute_pbe_metrics(
    df_pair: pd.DataFrame, df_ref: pd.DataFrame
) -> dict[str, float]:
    """
    Compare a homonuclear curve to the PBE reference curve, and its forces to its slope.

    The definitions are those of Matbench Discovery. All metrics but the wall distance
    leave out the repulsive wall: they start at the first reference point at most
    ``MAX_REF_ENERGY`` above the energy at the largest reference distance, and compare
    the prediction from its last point at or below that.

    Parameters
    ----------
    df_pair
        Predicted curve, with distance, energy, projected and off-axis force columns.
    df_ref
        PBE reference curve with the same columns, except for the off-axis forces, which
        are zero by symmetry.

    Returns
    -------
    dict[str, float]
        Energy and force MAEs, errors in the bond length, well depth and wall position,
        and the mismatch of the predicted forces and energies. NaN if the prediction
        does not span the compared range or the model failed in it. Without bond length
        and well depth if PBE does not bind the pair.
    """
    columns = ["distance", "energy", "force_parallel"]
    ref_dist, ref_energy, ref_force = (
        df_ref.sort_values("distance")[columns].to_numpy().T
    )
    pred_dist, pred_energy, *pred_forces = (
        df_pair.sort_values("distance")[columns + OFF_AXIS_FORCES].to_numpy().T
    )
    ref_energy = ref_energy - ref_energy[-1]
    r_end = ref_dist[-1]
    in_ref = ref_energy <= MAX_REF_ENERGY
    r_start = ref_dist[in_ref][0]
    is_bound = -ref_energy[in_ref].min() >= MIN_BINDING_ENERGY

    in_pred = pred_dist <= r_end
    in_pred &= pred_dist >= pred_dist[pred_dist <= r_start].max(initial=0)
    spans_range = pred_dist[0] <= r_start and pred_dist[-1] >= r_end
    if not (
        spans_range
        and np.isfinite(pred_energy[in_pred]).all()
        and all(np.isfinite(force[in_pred]).all() for force in pred_forces)
    ):
        return {
            key: np.nan for key in PBE_METRICS if is_bound or key not in WELL_METRICS
        }
    pred_energy = pred_energy - pred_energy[in_pred][-1]

    grid = np.linspace(r_start, r_end, N_COMPARED)
    energy_errors = np.interp(grid, pred_dist, pred_energy) - np.interp(
        grid, ref_dist, ref_energy
    )
    # The errors of the three components add up, so off-axis forces count in full
    force_errors = np.array([np.interp(grid, pred_dist, f) for f in pred_forces])
    force_errors[0] -= np.interp(grid, ref_dist, ref_force)
    metrics = {
        "Energy MAE vs PBE": float(np.mean(np.abs(energy_errors))),
        "Force MAE vs PBE": float(np.mean(np.abs(force_errors).sum(axis=0))),
        # The walls are followed inwards from the wells, beyond the compared range
        "Wall distance error": wall_distance_error(
            inner_wall(ref_dist, ref_energy, r_start),
            inner_wall(pred_dist, pred_energy, r_start),
        ),
        MISMATCH_METRIC: force_energy_mismatch(
            pred_dist[in_pred], pred_energy[in_pred], pred_forces[0][in_pred]
        ),
    }
    if is_bound:
        metrics["Bond length error"] = abs(
            bond_length(pred_dist[in_pred], pred_energy[in_pred])
            - bond_length(ref_dist[in_ref], ref_energy[in_ref])
        )
        metrics["Well depth error"] = float(
            abs(pred_energy[in_pred].min() - ref_energy[in_ref].min())
        )
    return metrics


def load_reference() -> dict[str, pd.DataFrame]:
    """
    Download the PBE reference curves of the homonuclear diatomics.

    Returns
    -------
    dict[str, pd.DataFrame]
        Reference curve of each scored pair, such as ``"O-O"``.
    """
    ref_dir = (
        download_s3_data(
            key="inputs/physicality/diatomics/diatomics_pbe.zip",
            filename="diatomics_pbe.zip",
        )
        / "diatomics_pbe"
    )
    curves = pd.read_csv(ref_dir / "diatomics_pbe.csv")
    return dict(tuple(curves[~curves["pair"].isin(UNSCORED_PAIRS)].groupby("pair")))


def aggregate_model_metrics(
    model_dataframe: pd.DataFrame,
    reference: dict[str, pd.DataFrame],
) -> dict[str, float]:
    """
    Aggregate metrics across all homo/heteronuclear diatomic pairs.

    Parameters
    ----------
    model_dataframe
        Per-model diatomic dataset.
    reference
        PBE reference curves by pair, compared to the matching homonuclear pairs.

    Returns
    -------
    dict[str, float]
        Model metrics averaged across all pairs, or across the pairs with a PBE
        reference for the metrics comparing to it. Those are NaN if the model failed
        for any such pair, unless it returned no energy at all (unsupported element).
    """
    if model_dataframe.empty:
        return {}

    pair_metrics: list[dict[str, float]] = []
    pbe_metrics: list[dict[str, float]] = []

    for pair, pair_dataframe in model_dataframe.groupby("pair"):
        if pair in reference and np.isfinite(pair_dataframe["energy"]).any():
            pbe_metrics.append(compute_pbe_metrics(pair_dataframe, reference[pair]))
        metrics = compute_pair_metrics(pair_dataframe)
        if metrics is None:
            continue
        pair_metrics.append(metrics)

    if not pair_metrics:
        return {}

    averages = {
        key: float(np.nanmean([metrics.get(key, np.nan) for metrics in pair_metrics]))
        for key in DEFAULT_THRESHOLDS.keys()
        if key not in PBE_METRICS
    }
    # Unlike nanmean, propagate failures instead of averaging over the other pairs
    for key in PBE_METRICS:
        errors = [metrics[key] for metrics in pbe_metrics if key in metrics]
        # The mismatch tells how a model computes forces, not if single curves explode
        average = np.median if key == MISMATCH_METRIC else np.mean
        averages[key] = float(average(errors)) if errors else np.nan
    return averages


# helper to load per-model pair data -----------------------------------------


def _load_pair_data() -> dict[str, pd.DataFrame]:
    """
    Load per-model diatomic curve dataframes from calculator outputs.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping of model name to curve dataframe.
    """
    pair_data: dict[str, pd.DataFrame] = {}
    for model_name in MODELS:
        model_dataframe = load_model_data(model_name)
        if not model_dataframe.empty:
            pair_data[model_name] = model_dataframe
    return pair_data


@periodic_curve_gallery(
    curve_dir=CURVE_PATH,
    periodic_dir=None,
    overview_title=None,
    overview_formats=(),
    focus_title_template=None,
    focus_formats=(),
    series_columns={"force_parallel": "force_parallel"},
    x_ticks=(0.0, 2.0, 4.0, 6.0),
    y_ticks=(-20.0, -10.0, 0.0, 10.0, 20.0),
    x_range=(0.0, 6.0),
    y_range=(-20.0, 20.0),
)
def persist_diatomics_pair_data() -> dict[str, pd.DataFrame]:
    """
    Persist curve payloads and return the per-model dataframes.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping of model name to per-pair curve data.
    """
    return _load_pair_data()


@pytest.fixture
def diatomics_pair_data_fixture() -> dict[str, pd.DataFrame]:
    """
    Load curve data and persist gallery assets for pytest use.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping of model name to per-pair curve data.
    """
    return persist_diatomics_pair_data()


def collect_metrics(
    pair_data: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """
    Gather metrics for all models.

    Metrics are averaged across all diatomic pairs (both homonuclear and heteronuclear),
    and the PBE metrics across the homonuclear pairs with a reference curve.

    Parameters
    ----------
    pair_data
        Optional mapping of model names to curve dataframes. When ``None``,
        the data is loaded via ``persist_diatomics_pair_data``.

    Returns
    -------
    pd.DataFrame
        Aggregated metrics table (all pairs).
    """
    metrics_rows: list[dict[str, float | str]] = []

    OUT_PATH.mkdir(parents=True, exist_ok=True)

    data = pair_data if pair_data is not None else persist_diatomics_pair_data()
    reference = load_reference()

    for model_name, model_dataframe in data.items():
        metrics = aggregate_model_metrics(model_dataframe, reference)
        row = {"Model": model_name} | metrics
        metrics_rows.append(row)

    columns = ["Model"] + list(DEFAULT_THRESHOLDS.keys())

    return pd.DataFrame(metrics_rows).reindex(columns=columns)


@pytest.fixture
def diatomics_collection(
    diatomics_pair_data_fixture: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Collect diatomics metrics across all models.

    Parameters
    ----------
    diatomics_pair_data_fixture
        Mapping of model names to curve dataframes generated by the fixture.

    Returns
    -------
    pd.DataFrame
        Aggregated metrics dataframe.
    """
    return collect_metrics(diatomics_pair_data_fixture)


@pytest.fixture
def diatomics_metrics_dataframe(
    diatomics_collection: pd.DataFrame,
) -> pd.DataFrame:
    """
    Provide the aggregated diatomics metrics dataframe.

    Parameters
    ----------
    diatomics_collection
        Metrics dataframe produced by ``collect_metrics``.

    Returns
    -------
    pd.DataFrame
        Aggregated diatomics metrics indexed by model.
    """
    return diatomics_collection


@pytest.fixture
@build_table(
    filename=OUT_PATH / "diatomics_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=None,
)
def metrics(
    diatomics_metrics_dataframe: pd.DataFrame,
) -> dict[str, dict]:
    """
    Compute diatomics metrics for all models.

    Parameters
    ----------
    diatomics_metrics_dataframe
        Aggregated per-model metrics produced by ``collect_metrics``.

    Returns
    -------
    dict[str, dict]
        Mapping of metric names to per-model results.
    """
    metrics_df = diatomics_metrics_dataframe
    metrics_dict: dict[str, dict[str, float | None]] = {}
    for column in metrics_df.columns:
        if column == "Model":
            continue
        values = [
            value if pd.notna(value) else None for value in metrics_df[column].tolist()
        ]
        metrics_dict[column] = dict(zip(metrics_df["Model"], values, strict=False))
    return metrics_dict


@pytest.mark.test_suite("mace-multihead", "mace-mp", "matbench-discovery")
def test_diatomics(
    metrics: dict[str, dict], diatomics_pair_data_fixture: dict[str, pd.DataFrame]
) -> None:
    """
    Run diatomics analysis.

    Parameters
    ----------
    metrics
        Benchmark metrics generated by fixtures.
    diatomics_pair_data_fixture
        Calculated pairs used for the app's element filter.
    """
    pairs = {
        pair
        for frame in diatomics_pair_data_fixture.values()
        for pair in frame["pair"].unique()
    }
    # The optional mock calculation can cover pairs unsupported by the models.
    mock = CALC_PATH / "mock" / "metadata.json"
    if mock.is_file():
        pairs.update(json.loads(mock.read_text())["supported_pairs"])
    write_element_info([pair.split("-") for pair in sorted(pairs)], OUT_PATH)
