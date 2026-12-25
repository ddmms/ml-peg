"""Analyse model-driven dopant-hop NEB stability in alpha-Al2O3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ase.atoms import Atoms
from ase.io import read, write
import numpy as np
import plotly.graph_objects as go
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_scatter
from ml_peg.analysis.utils.run_log import completed_models
from ml_peg.analysis.utils.utils import load_metrics_config, write_struct_info
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.nebs.al2o3_neb_stability.hops import enumerate_hops, hop_label
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)

BENCHMARK_DIR = "al2o3_neb_stability"
CALC_PATH = CALCS_ROOT / "nebs" / BENCHMARK_DIR / "outputs"
OUT_PATH = APP_ROOT / "data" / "nebs" / BENCHMARK_DIR

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)

# A hop fails if its NEB crashed (NaN), its hump above the higher endpoint exceeds
# BARRIER_LIMIT, |delta E| exceeds DELTA_E_LIMIT (catches monotonic uphill/downhill
# energy explosions where hump == 0), or final max force exceeds FORCE_LIMIT.
BARRIER_LIMIT = 5.0  # eV
DELTA_E_LIMIT = 20.0  # eV
FORCE_LIMIT = 10.0  # eV/Å

EXPECTED_HOP_LABELS: tuple[str, ...] = tuple(
    sorted(hop_label(*hop) for hop in enumerate_hops())
)


@dataclass(frozen=True)
class _HopResult:
    """Summary values read from one hop's ``-neb-results.dat`` file."""

    barrier: float
    delta_e: float
    max_force: float

    @property
    def hump(self) -> float:
        """
        Compute barrier height above the higher endpoint.

        Returns
        -------
        float
            ``barrier - max(delta_e, 0)`` in eV (NaN if either is non-finite).
        """
        return float(self.barrier - max(self.delta_e, 0.0))

    @property
    def failed(self) -> bool:
        """
        Determine whether this hop failed stability sanity bounds.

        Returns
        -------
        bool
            True if any value is non-finite or exceeds its sanity limit.
        """
        return (
            not (self.hump <= BARRIER_LIMIT)
            or not (abs(self.delta_e) <= DELTA_E_LIMIT)
            or not (self.max_force <= FORCE_LIMIT)
        )


def _frame_energy(atoms: Atoms) -> float:
    """
    Extract potential energy in eV from an NEB band frame.

    Parameters
    ----------
    atoms
        ASE Atoms object from a ``*-neb-band.extxyz`` trajectory.

    Returns
    -------
    float
        Potential energy in eV, or NaN if unavailable.
    """
    try:
        return float(atoms.get_potential_energy())
    except Exception:
        if "energy" in atoms.info:
            return float(atoms.info["energy"])
        return float("nan")


def _hop_results(model_name: str) -> dict[str, _HopResult]:
    """
    Read NEB barrier, delta E, and max force for every dopant hop of a model.

    Parameters
    ----------
    model_name
        Name of the model.

    Returns
    -------
    dict[str, _HopResult]
        Hop results indexed by hop label.
    """
    results: dict[str, _HopResult] = {}
    model_dir = CALC_PATH / model_name
    if not model_dir.is_dir():
        return results
    for path in sorted(model_dir.glob("*-neb-results.dat")):
        barrier, delta_e, max_force = np.loadtxt(path)
        label = path.name.removesuffix("-neb-results.dat")
        results[label] = _HopResult(
            barrier=float(barrier),
            delta_e=float(delta_e),
            max_force=float(max_force),
        )
    return results


def _write_hop_profiles_and_bands(model_name: str, labels: list[str]) -> None:
    """
    Export per-hop NEB trajectories and relative-energy profile plots.

    Parameters
    ----------
    model_name
        Name of the model.
    labels
        Hop labels to export.
    """
    calc_dir = CALC_PATH / model_name
    out_dir = OUT_PATH / model_name
    profile_dir = out_dir / "profiles"
    profile_dir.mkdir(parents=True, exist_ok=True)

    for label in labels:
        band_path = calc_dir / f"{label}-neb-band.extxyz"
        if not band_path.exists():
            continue
        frames = read(band_path, index=":")
        if not isinstance(frames, list) or not frames:
            continue

        write(out_dir / f"band_{label}.extxyz", frames)

        energies = np.asarray([_frame_energy(frame) for frame in frames], dtype=float)
        if not np.isfinite(energies).all():
            continue

        rel_energies = (energies - energies[0]).tolist()
        fig = go.Figure()
        fig.add_scatter(
            x=list(range(len(frames))),
            y=rel_energies,
            name=model_name,
            mode="lines+markers",
            customdata=[label] * len(frames),
            hovertemplate=(
                "Hop %{customdata}<br>Image %{x}<br>"
                "Relative energy: %{y:.3f} eV<extra></extra>"
            ),
        )
        fig.update_layout(
            title=f"NEB profile: {label} ({model_name})",
            xaxis_title="NEB image",
            yaxis_title="Relative energy / eV",
            showlegend=True,
        )
        fig.write_json(profile_dir / f"{label}.json")


def _plot_hop_barriers(model_name: str, results: dict[str, _HopResult]) -> None:
    """
    Plot the barrier above higher endpoint for every dopant hop of a model.

    Parameters
    ----------
    model_name
        Name of the model.
    results
        Hop results indexed by hop label.
    """
    model_out_dir = OUT_PATH / model_name
    model_out_dir.mkdir(parents=True, exist_ok=True)

    labels = list(results)
    humps = [r.hump for r in results.values()]
    delta_es = [f"{r.delta_e:.3g} eV" for r in results.values()]
    max_forces = [f"{r.max_force:.3g} eV/Å" for r in results.values()]

    @plot_scatter(
        filename=model_out_dir / "figure_hop_barriers.json",
        title=f"Dopant-hop NEB barriers ({model_name})",
        x_label="Hop index",
        y_label="Barrier above higher endpoint / eV",
        hoverdata={
            "Delta E": delta_es,
            "Max force": max_forces,
            "Hop": labels,
        },
        hovertemplate="<b>Barrier above higher endpoint: </b>%{y:.3f} eV<br>",
        horizontal_lines=[{"y": BARRIER_LIMIT, "name": "failure cap"}],
    )
    def plot_barriers() -> dict[str, list[list]]:
        """
        Plot hop barriers.

        Returns
        -------
        dict[str, list[list]]
            Mapping of model name to x/y arrays.
        """
        return {model_name: [list(range(len(labels))), humps]}

    plot_barriers()


@pytest.fixture
def failure_rate() -> dict[str, float]:
    """
    Get the fraction of dopant-hop NEBs that crashed or blew up per model.

    Models missing any expected hop are reported as NaN rather than scored on a
    partial sweep.

    Returns
    -------
    dict[str, float]
        Failure fraction in [0, 1], or NaN if incomplete.
    """
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    expected = set(EXPECTED_HOP_LABELS)
    rates: dict[str, float] = {}

    for model_name in completed_models(CALC_PATH, MODELS):
        results = _hop_results(model_name)
        if not results:
            continue
        _plot_hop_barriers(model_name, results)
        _write_hop_profiles_and_bands(model_name, list(results))
        if expected and not expected.issubset(results):
            rates[model_name] = float("nan")
            continue
        scored = (
            [results[label] for label in EXPECTED_HOP_LABELS]
            if expected
            else list(results.values())
        )
        rates[model_name] = float(np.mean([r.failed for r in scored]))
    return rates


@pytest.fixture
def metrics_dict(failure_rate: dict[str, float]) -> dict[str, dict[str, float]]:
    """
    Build raw metric dict for the benchmark table.

    Parameters
    ----------
    failure_rate
        Fraction of failed dopant-hop NEBs per model.

    Returns
    -------
    dict[str, dict[str, float]]
        Metric values for all models.
    """
    return {"NEB failure rate": failure_rate}


@pytest.fixture
@build_table(
    filename=OUT_PATH / f"{BENCHMARK_DIR}_metrics_table.json",
    metric_tooltips=DEFAULT_TOOLTIPS,
    thresholds=DEFAULT_THRESHOLDS,
    weights=DEFAULT_WEIGHTS,
)
def metrics(metrics_dict: dict[str, dict[str, float]]) -> dict[str, dict]:
    """
    Build the benchmark table JSON.

    Parameters
    ----------
    metrics_dict
        Metric values for all models.

    Returns
    -------
    dict[str, dict]
        Metric names and values for all models.
    """
    return metrics_dict


def test_al2o3_neb_stability(metrics: dict[str, dict]) -> None:
    """
    Run analysis for Al2O3 dopant-hop NEB stability.

    Parameters
    ----------
    metrics
        Benchmark metrics table.
    """
    mock_bands = sorted(CALC_PATH.glob("mock/*-neb-band.extxyz"))
    write_struct_info(
        data_path=mock_bands or [CALC_PATH / "mock" / "neb-band.extxyz"],
        out_path=OUT_PATH,
    )
