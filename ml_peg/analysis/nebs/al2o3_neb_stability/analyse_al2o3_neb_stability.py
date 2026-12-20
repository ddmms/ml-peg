"""Analyse model-driven dopant-hop NEB stability in alpha-Al2O3."""

from __future__ import annotations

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

# A hop fails if its NEB crashed (NaN) or its hump above the higher endpoint exceeds
# this sanity cap; measuring from the higher endpoint keeps uphill hops (barrier ~ dE,
# e.g. Y moving into an O site) from counting as blow-ups.
BARRIER_LIMIT = 5.0  # eV

EXPECTED_HOP_LABELS: tuple[str, ...] = tuple(
    sorted(hop_label(*hop) for hop in enumerate_hops())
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


def _hop_barriers(model_name: str) -> dict[str, float]:
    """
    Read the NEB hump above the higher endpoint for every dopant hop of a model.

    Parameters
    ----------
    model_name
        Name of the model.

    Returns
    -------
    dict[str, float]
        ``barrier - max(dE, 0)`` (eV, NaN if the NEB failed) indexed by hop label.
    """
    barriers: dict[str, float] = {}
    model_dir = CALC_PATH / model_name
    if not model_dir.is_dir():
        return barriers
    for path in sorted(model_dir.glob("*-neb-results.dat")):
        barrier, delta_e, _ = np.loadtxt(path)
        label = path.name.removesuffix("-neb-results.dat")
        barriers[label] = float(barrier - max(delta_e, 0.0))
    return barriers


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


def _plot_hop_barriers(model_name: str, barriers: dict[str, float]) -> None:
    """
    Plot the barrier above higher endpoint for every dopant hop of a model.

    Parameters
    ----------
    model_name
        Name of the model.
    barriers
        Barrier indexed by hop label.
    """
    model_out_dir = OUT_PATH / model_name
    model_out_dir.mkdir(parents=True, exist_ok=True)

    @plot_scatter(
        filename=model_out_dir / "figure_hop_barriers.json",
        title=f"Dopant-hop NEB barriers ({model_name})",
        x_label="Hop index",
        y_label="Barrier above higher endpoint / eV",
        hoverdata={"Hop": list(barriers)},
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
        return {model_name: [list(range(len(barriers))), list(barriers.values())]}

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
        barriers = _hop_barriers(model_name)
        if not barriers:
            continue
        _plot_hop_barriers(model_name, barriers)
        _write_hop_profiles_and_bands(model_name, list(barriers))
        if expected and not expected.issubset(barriers):
            rates[model_name] = float("nan")
            continue
        scored = (
            [barriers[label] for label in EXPECTED_HOP_LABELS]
            if expected
            else list(barriers.values())
        )
        failed = [not (b <= BARRIER_LIMIT) for b in scored]  # NaN fails
        rates[model_name] = float(np.mean(failed))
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
