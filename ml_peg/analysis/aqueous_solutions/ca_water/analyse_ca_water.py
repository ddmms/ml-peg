"""
Analyse the Ca2+ in water benchmark.

Each model's trajectory is compared with each reference through the Ca-O
coordination number (CN) and the Ca-O and Ca-H radial distribution functions
(RDFs). Each reference is MD with an MLIP trained at its level of theory, analysed
once with ``analyse_frames`` and stored as JSON (see ``reference_to_json``). The
CCSD(T) MLIP metrics are scored by default; the PBE-D3 MLIP and r2SCAN MLIP metrics
have zero weight.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from warnings import warn

from ase import Atoms
from ase.io import read
import mdtraj as mdt
import numpy as np
import pytest
from scipy.signal import savgol_filter

from ml_peg.analysis.utils import aml_md_analysis as aml
from ml_peg.analysis.utils.decorators import build_table, plot_scatter
from ml_peg.analysis.utils.md_water_analysis import require_reference_data
from ml_peg.analysis.utils.run_log import completed_models
from ml_peg.analysis.utils.timeseries import (
    MetricEstimate,
    TimeSeriesEstimate,
    bootstrap_metric,
    estimate_mean,
)
from ml_peg.analysis.utils.utils import (
    build_dispersion_name_map,
    load_metrics_config,
    write_struct_info,
)
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.aqueous_solutions.ca_water.calc_ca_water import (
    REFERENCE_FILES,
    REFERENCE_VERSION,
    RUN_STEPS,
    TRAJ_EVERY,
)
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)
DISPERSION_NAME_MAP = build_dispersion_name_map(MODELS)
CALC_PATH = CALCS_ROOT / "aqueous_solutions" / "ca_water" / "outputs"
OUT_PATH = APP_ROOT / "data" / "aqueous_solutions" / "ca_water"

# Staged by the calculation
DATA_PATH = CALC_PATH / "references"

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)

# Reference data, by the label used in metric names and plot legends. Each is
# computed with analyse_frames from MD with an MLIP (MACE) trained at that level of
# theory, not ab initio MD: the whole production part of its run (9139 ps, 785 ps
# and 2482 ps), after 100 ps of equilibration, with frames 1 ps apart. The
# references are longer than the models' 500 ps, so that they add little noise to
# the comparison.
REFERENCE_DATA = {
    "CCSD(T) MLIP": REFERENCE_FILES[3],
    "PBE-D3 MLIP": REFERENCE_FILES[1],
    "r2SCAN MLIP": REFERENCE_FILES[2],
}

ANG_TO_NM = 0.1

# RDF grid, as in the bulk water benchmark, up to half the edge of the 15.577 Å box
# used for the models and references
RDF_BINS = 150
RDF_R_MAX = 15.577 / 2  # Å

# The g(r) is
# smoothed before its first minimum is found, because beyond the first peak it is
# noisy, or flat at zero for a tightly bound shell. An 11-point window spans
# 0.22 Å, much narrower than the first shell.
CN_BIN_WIDTH = 0.02  # Å
SMOOTH_WINDOW = 11  # bins
SMOOTH_ORDER = 2
MIN_SEARCH_RANGE = 1.5  # Å past the first peak searched for the first minimum
MIN_RISE = 0.1  # rise in g(r) that ends the first minimum; smaller rises are noise

# Hover text for plotted curves
CURVE_HOVER = "r = %{x:.2f} Å<br>%{y:.3f}<br>"


def to_mdtraj(frames: list[Atoms]) -> mdt.Trajectory:
    """
    Convert ASE frames into an mdtraj trajectory.

    Parameters
    ----------
    frames
        Frames of the trajectory, with periodic cells.

    Returns
    -------
    mdt.Trajectory
        Trajectory in mdtraj units (nm), with the unit cell of each frame.
    """
    topology = mdt.Topology()
    residue = topology.add_residue("SYS", topology.add_chain())
    for symbol in frames[0].get_chemical_symbols():
        topology.add_atom(symbol, mdt.element.get_by_symbol(symbol), residue)
    return mdt.Trajectory(
        np.array([atoms.positions for atoms in frames]) * ANG_TO_NM,
        topology,
        unitcell_lengths=np.array([atoms.cell.lengths() for atoms in frames])
        * ANG_TO_NM,
        unitcell_angles=np.array([atoms.cell.angles() for atoms in frames]),
    )


def ca_rdfs(frames: list[Atoms]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Compute the Ca-O and Ca-H RDFs, as the bulk water benchmark computes its RDFs.

    Parameters
    ----------
    frames
        Frames of the trajectory, with periodic cells.

    Returns
    -------
    dict[str, tuple[np.ndarray, np.ndarray]]
        Distances (Å) and g(r) of the "Ca-O" and "Ca-H" pairs.
    """
    trj = to_mdtraj(frames)
    symbols = np.array(frames[0].get_chemical_symbols())
    ca = np.flatnonzero(symbols == "Ca")
    r_max = min(RDF_R_MAX * ANG_TO_NM, trj.unitcell_lengths[0].min() / 2)
    rdfs = {}
    for partner in ("O", "H"):
        pairs = trj.topology.select_pairs(ca, np.flatnonzero(symbols == partner))
        r, g_r = mdt.compute_rdf(trj, pairs, (0, r_max), n_bins=RDF_BINS)
        rdfs[f"Ca-{partner}"] = (r / ANG_TO_NM, g_r)
    return rdfs


def ca_o_distances(frames: list[Atoms]) -> np.ndarray:
    """
    Get the minimum-image distances from the Ca ion to every O atom.

    Parameters
    ----------
    frames
        Frames of the trajectory, with one Ca atom.

    Returns
    -------
    np.ndarray
        Distances (Å), with shape (frames, O atoms).
    """
    symbols = np.array(frames[0].get_chemical_symbols())
    (ca,) = np.flatnonzero(symbols == "Ca")
    oxygens = np.flatnonzero(symbols == "O")
    return np.array([atoms.get_distances(ca, oxygens, mic=True) for atoms in frames])


def ca_o_rdf_and_running_cn(
    distances: np.ndarray, volume: float, r_max: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the Ca-O g(r) and running coordination number on a fine grid.

    Parameters
    ----------
    distances
        Ca-O distances (Å), with shape (frames, O atoms).
    volume
        Mean cell volume (Å^3).
    r_max
        Largest distance to include (Å).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Bin centres (Å), g(r), and running coordination number n(r).
    """
    # g(r) = <counts per frame in shell> / (O number density * shell volume),
    # n(r) is the cumulative count of O atoms per frame within r.
    edges = np.arange(0.0, r_max + 0.5 * CN_BIN_WIDTH, CN_BIN_WIDTH)
    counts = np.histogram(distances, edges)[0] / len(distances)
    density = distances.shape[1] / volume
    shell_volumes = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    r = 0.5 * (edges[1:] + edges[:-1])
    return r, counts / (density * shell_volumes), np.cumsum(counts)


def first_minimum(r: np.ndarray, g_r: np.ndarray) -> float:
    """
    Find the first minimum of a g(r), after its first (highest) peak.

    This is the lowest point before g(r) rises again by more than ``MIN_RISE``, having
    fallen below half the peak height. If it does not rise again within
    ``MIN_SEARCH_RANGE`` of the peak, as for a tightly bound shell followed by
    g(r) = 0, this is the lowest point in that range.

    Parameters
    ----------
    r
        Bin centres (Å), evenly spaced.
    g_r
        Ca-O g(r).

    Returns
    -------
    float
        Position of the first minimum of the smoothed g(r) (Å).
    """
    # the peak is found on the raw g(r), the minimum on the smoothed one,
    # within MIN_SEARCH_RANGE of the peak.
    smoothed = savgol_filter(g_r, SMOOTH_WINDOW, SMOOTH_ORDER)
    peak = int(np.argmax(g_r))
    window = smoothed[peak : peak + int(round(MIN_SEARCH_RANGE / (r[1] - r[0])))]
    # Stop where g(r) rises again, so that a deeper, later minimum is not selected.
    # Dips above half the peak height are noise at the top of the peak.
    lowest = np.minimum.accumulate(window)
    risen = (lowest < g_r[peak] / 2) & (window > lowest + MIN_RISE)
    if risen.any():
        window = window[: int(np.argmax(risen))]
    return float(r[peak + int(np.argmin(window))])


def analyse_frames(frames: list[Atoms], label: str) -> dict:
    """
    Compute the RDFs and Ca-O coordination number of a trajectory.

    Model and reference trajectories are analysed with this function.

    Parameters
    ----------
    frames
        Frames of the trajectory, with periodic cells.
    label
        Label to identify the trajectory in warnings.

    Returns
    -------
    dict
        Ca-O and Ca-H RDFs, the fine Ca-O g(r) and running coordination number,
        the first minimum of that g(r), and the mean coordination number within
        it, with its uncertainty.
    """
    if not all(np.isfinite(atoms.positions).all() for atoms in frames):
        raise ValueError("Non-finite positions in trajectory")

    distances = ca_o_distances(frames)
    volume = float(np.mean([atoms.get_volume() for atoms in frames]))
    r, g_r, running_cn = ca_o_rdf_and_running_cn(
        distances, volume, frames[0].cell.lengths().min() / 2
    )
    # Each model's CN is counted within its own first minimum, found in the
    # same way as for the references
    r_cut = first_minimum(r, g_r)
    cn_per_frame = (distances < r_cut).sum(axis=1)
    return {
        "rdfs": ca_rdfs(frames),
        "ca_o": {"r": r, "g": g_r, "cn": running_cn},
        "r_cut": r_cut,
        # Mean with an autocorrelation-corrected standard error
        "cn": estimate_mean(cn_per_frame, label=label),
    }


def analyse_trajectory(traj_path: Path, label: str) -> dict:
    """
    Analyse a model's production trajectory.

    Parameters
    ----------
    traj_path
        Trajectory to analyse.
    label
        Label to identify the trajectory in warnings.

    Returns
    -------
    dict
        Results of ``analyse_frames``.
    """
    frames = read(traj_path, ":")
    expected_frames = RUN_STEPS // TRAJ_EVERY
    if len(frames) < expected_frames:
        raise ValueError(f"Incomplete trajectory: {len(frames)} of {expected_frames}")
    return analyse_frames(frames, label=label)


def reference_to_json(result: dict) -> dict:
    """
    Convert the results of ``analyse_frames`` into JSON-serialisable reference data.

    Parameters
    ----------
    result
        Results of ``analyse_frames`` for a reference trajectory.

    Returns
    -------
    dict
        The same data, with arrays as lists, and the reference data version.
    """
    return {
        "version": REFERENCE_VERSION,
        "rdfs": {
            pair: {"r": r.tolist(), "g": g_r.tolist()}
            for pair, (r, g_r) in result["rdfs"].items()
        },
        "ca_o": {key: values.tolist() for key, values in result["ca_o"].items()},
        "r_cut": result["r_cut"],
        "cn": asdict(result["cn"]),
    }


def reference_from_json(data: dict) -> dict:
    """
    Convert reference data read from JSON back into the results of ``analyse_frames``.

    Parameters
    ----------
    data
        Reference data, as written by ``reference_to_json``.

    Returns
    -------
    dict
        Reference curves and values, in the form returned by ``analyse_frames``.

    Raises
    ------
    ValueError
        If the data are not of the current ``REFERENCE_VERSION``.
    """
    # Files written before versions were added have none
    version = data.get("version")
    if version != REFERENCE_VERSION:
        raise ValueError(f"reference version {version}, expected {REFERENCE_VERSION}")
    return {
        "rdfs": {
            pair: (np.array(curve["r"]), np.array(curve["g"]))
            for pair, curve in data["rdfs"].items()
        },
        "ca_o": {key: np.array(values) for key, values in data["ca_o"].items()},
        "r_cut": data["r_cut"],
        "cn": TimeSeriesEstimate(**data["cn"]),
    }


def rdf_score(
    ref_rdfs: dict[str, tuple[np.ndarray, np.ndarray]],
    rdfs: dict[str, tuple[np.ndarray, np.ndarray]],
) -> float:
    """
    Score the similarity of RDFs to reference RDFs, averaged over pairs.

    Parameters
    ----------
    ref_rdfs
        Reference distances and g(r) of each pair.
    rdfs
        Distances and g(r) of each pair.

    Returns
    -------
    float
        Mean score over pairs, where 100 means identical curves.
    """
    # the bulk water curve similarity score, averaged over Ca-O and Ca-H.
    errors = aml.compute_all_errors(ref_rdfs, rdfs)
    return float(
        np.mean([aml.error_score_percentage(error[2]) for error in errors.values()])
    )


def absolute_error(ref: np.ndarray, pred: np.ndarray) -> float:
    """
    Get the absolute error of a single prediction.

    Parameters
    ----------
    ref
        Reference value, with shape (1,).
    pred
        Predicted value, with shape (1,).

    Returns
    -------
    float
        Absolute error.
    """
    return float(np.abs(pred - ref).item())


@pytest.fixture
def references() -> dict[str, dict]:
    """
    Load the reference data staged by the calculation.

    Skips the analysis if any reference file is missing, outdated or incomplete, such
    as after an interrupted copy.

    Returns
    -------
    dict[str, dict]
        Reference curves and values, by reference label.
    """
    require_reference_data(DATA_PATH)
    references = {}
    for label, filename in REFERENCE_DATA.items():
        path = DATA_PATH / filename
        try:
            with open(path, encoding="utf8") as file:
                references[label] = reference_from_json(json.load(file))
        # Missing or unreadable, truncated, outdated, or without the expected contents
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            pytest.skip(
                f"Unable to read reference data {path} ({type(exc).__name__}: {exc}). "
                "Rerun the calculation without --skip-completed to stage it again; "
                "completed trajectories are reused."
            )
    return references


@pytest.fixture
def results() -> dict[str, dict | None]:
    """
    Analyse the trajectory of each model.

    Returns
    -------
    dict[str, dict | None]
        Results for each model, or None if its MD failed or was not run.
    """
    completed = set(completed_models(CALC_PATH, MODELS))
    results = dict.fromkeys(MODELS)
    for model_name in MODELS:
        model_dir = CALC_PATH / model_name
        # "md-failed" is written by the calculation when MD raised
        if model_name not in completed or (model_dir / "md-failed").exists():
            continue
        try:
            results[model_name] = analyse_trajectory(
                model_dir / "md-traj.extxyz", label=model_name
            )
        except Exception as exc:
            warn(f"Unable to analyse {model_name}: {exc}", stacklevel=2)
    return results


def curves(
    results: dict[str, dict | None], references: dict[str, dict], key: str
) -> dict[str, list]:
    """
    Collect a Ca-O curve from each reference and each model, for plotting.

    Parameters
    ----------
    results
        Results for each model.
    references
        Reference data, by reference label.
    key
        Curve to collect: "g" for g(r) or "cn" for the running coordination number.

    Returns
    -------
    dict[str, list]
        Distances and curve values for each reference and each model.
    """
    plotted = {
        f"Reference ({label})": [
            reference["ca_o"]["r"].tolist(),
            reference["ca_o"][key].tolist(),
        ]
        for label, reference in references.items()
    }
    for model_name, result in results.items():
        if result is not None:
            plotted[DISPERSION_NAME_MAP.get(model_name, model_name)] = [
                result["ca_o"]["r"].tolist(),
                result["ca_o"][key].tolist(),
            ]
    return plotted


@pytest.fixture
@plot_scatter(
    title="Ca-O radial distribution function",
    x_label="r / Å",
    y_label="g(r)",
    show_line=True,
    show_markers=False,
    hovertemplate=CURVE_HOVER,
    filename=str(OUT_PATH / "figure_ca_o_rdf.json"),
)
def ca_o_rdf(
    results: dict[str, dict | None], references: dict[str, dict]
) -> dict[str, list]:
    """
    Plot the Ca-O g(r) of each reference and each model.

    Parameters
    ----------
    results
        Results for each model.
    references
        Reference data, by reference label.

    Returns
    -------
    dict[str, list]
        Distances and g(r) for each reference and each model.
    """
    return curves(results, references, "g")


@pytest.fixture
@plot_scatter(
    title="Ca-O running coordination number",
    x_label="r / Å",
    y_label="n(r)",
    show_line=True,
    show_markers=False,
    hovertemplate=CURVE_HOVER,
    filename=str(OUT_PATH / "figure_ca_o_cn.json"),
)
def ca_o_cn(
    results: dict[str, dict | None], references: dict[str, dict]
) -> dict[str, list]:
    """
    Plot the Ca-O running coordination number of each reference and each model.

    Parameters
    ----------
    results
        Results for each model.
    references
        Reference data, by reference label.

    Returns
    -------
    dict[str, list]
        Distances and running coordination numbers for each reference and each
        model.
    """
    return curves(results, references, "cn")


@pytest.fixture
@build_table(
    filename=OUT_PATH / "ca_water_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
    mlip_name_map=DISPERSION_NAME_MAP,
)
def metrics(
    results: dict[str, dict | None], references: dict[str, dict]
) -> dict[str, dict]:
    """
    Get all metrics.

    Parameters
    ----------
    results
        Results for each model.
    references
        Reference data, by reference label.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    cn_estimates: dict[str, TimeSeriesEstimate | None] = {
        model_name: None if result is None else result["cn"]
        for model_name, result in results.items()
    }
    metric_values = {}
    for label, reference in references.items():
        # the CN error has 95 % confidence intervals from the model's
        # sampling, and also including the reference's standard error.
        # A failed model's error is None.
        cn_errors: dict[str, MetricEstimate | None] = {
            model_name: bootstrap_metric(
                absolute_error,
                [reference["cn"].mean],
                [estimate],
                ref_sigma_1sd=[reference["cn"].sem],
            )
            for model_name, estimate in cn_estimates.items()
        }
        rdf_scores = {
            model_name: (
                np.nan
                if result is None
                else rdf_score(reference["rdfs"], result["rdfs"])
            )
            for model_name, result in results.items()
        }
        metric_values[f"CN error ({label})"] = cn_errors
        metric_values[f"RDF score ({label})"] = rdf_scores
    return metric_values


def test_ca_water(metrics: dict[str, dict], ca_o_rdf: dict, ca_o_cn: dict) -> None:
    """
    Run the Ca2+ in water analysis against each reference.

    Parameters
    ----------
    metrics
        All benchmark metrics.
    ca_o_rdf
        Ca-O g(r) of each reference and each model.
    ca_o_cn
        Ca-O running coordination number of each reference and each model.
    """
    # Save elemental info for element filtering
    write_struct_info(data_path=DATA_PATH / "init.xyz", out_path=OUT_PATH, index=0)
