"""Analyse Al2O3 dopant NEB DFT singlepoints (energies, barriers, and forces)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ase.atoms import Atoms
from ase.io import read, write
import numpy as np
import plotly.graph_objects as go
import pytest

from ml_peg.analysis.utils.decorators import build_table, plot_parity, plot_scatter
from ml_peg.analysis.utils.run_log import completed_models
from ml_peg.analysis.utils.utils import (
    load_metrics_config,
    mae,
    rmse,
    write_struct_info,
)
from ml_peg.app import APP_ROOT
from ml_peg.calcs import CALCS_ROOT
from ml_peg.models import current_models
from ml_peg.models.get_models import get_model_names

MODELS = get_model_names(current_models)

BENCHMARK_DIR = "al2o3_defects"
CASE_KEY = "all_dopants"
CALC_PATH = CALCS_ROOT / "nebs" / BENCHMARK_DIR / "outputs"
OUT_PATH = APP_ROOT / "data" / "nebs" / BENCHMARK_DIR

METRICS_CONFIG_PATH = Path(__file__).with_name("metrics.yml")
DEFAULT_THRESHOLDS, DEFAULT_TOOLTIPS, DEFAULT_WEIGHTS = load_metrics_config(
    METRICS_CONFIG_PATH
)


@dataclass(frozen=True)
class _PathResult:
    """Computed metrics and ordered frames for one dopant NEB path."""

    label: str
    indices: list[float]
    ref_rel_e: list[float]
    pred_rel_e: list[float]
    ref_barrier: float
    pred_barrier: float
    force_mae: float
    structs: list[Atoms]


@dataclass(frozen=True)
class _ModelResults:
    """Aggregated errors and per-path data for one model."""

    force_mae: float
    force_rmse: float
    rel_energy_mae: float
    barrier_mae: float
    paths: list[_PathResult]


def _load_structs(model: str) -> list[Atoms] | None:
    """
    Load MLIP-evaluated dopant NEB frames (with DFT reference stored).

    Parameters
    ----------
    model
        Model name.

    Returns
    -------
    list[ase.atoms.Atoms] | None
        Frames if the calculation output exists, otherwise ``None``.
    """
    path = CALC_PATH / model / CASE_KEY / f"{BENCHMARK_DIR}.extxyz"
    if not path.exists():
        return None
    structs = read(path, index=":")
    if not isinstance(structs, list) or not structs:
        raise ValueError(f"Unexpected output content: {path}")
    return structs


def _group_paths(structs: list[Atoms]) -> dict[str, list[Atoms]]:
    """
    Group frames by ``NEB_label`` and order each path by ``NEB_index``.

    Parameters
    ----------
    structs
        Evaluated frames.

    Returns
    -------
    dict[str, list[ase.atoms.Atoms]]
        Ordered frames indexed by path label.
    """
    grouped: dict[str, list[tuple[float, int, Atoms]]] = defaultdict(list)
    for pos, atoms in enumerate(structs):
        label = str(atoms.info.get("NEB_label", CASE_KEY))
        index = float(atoms.info.get("NEB_index", pos))
        grouped[label].append((index, pos, atoms))

    return {
        label: [item[2] for item in sorted(items, key=lambda x: (x[0], x[1]))]
        for label, items in sorted(grouped.items())
    }


def _compute(structs: list[Atoms]) -> _ModelResults:
    """
    Compute global force, relative-energy, and barrier MAEs plus per-path data.

    Parameters
    ----------
    structs
        Evaluated frames containing ``ref_energy_ev``, ``pred_energy_ev``,
        ``ref_forces``, and ``pred_forces``.

    Returns
    -------
    _ModelResults
        Aggregated metrics and per-path results.
    """
    grouped = _group_paths(structs)
    path_results: list[_PathResult] = []
    all_ref_f: list[np.ndarray] = []
    all_pred_f: list[np.ndarray] = []
    all_ref_rel_e: list[float] = []
    all_pred_rel_e: list[float] = []

    for label, frames in grouped.items():
        ref_e = np.asarray([float(s.info["ref_energy_ev"]) for s in frames])
        pred_e = np.asarray([float(s.info["pred_energy_ev"]) for s in frames])
        ref_rel = ref_e - ref_e[0]
        pred_rel = pred_e - pred_e[0]

        ref_f = np.concatenate(
            [np.asarray(s.arrays["ref_forces"], dtype=float).ravel() for s in frames]
        )
        pred_f = np.concatenate(
            [np.asarray(s.arrays["pred_forces"], dtype=float).ravel() for s in frames]
        )
        all_ref_f.append(ref_f)
        all_pred_f.append(pred_f)

        if len(frames) > 1:
            all_ref_rel_e.extend(ref_rel[1:].tolist())
            all_pred_rel_e.extend(pred_rel[1:].tolist())

        indices = [float(s.info.get("NEB_index", i)) for i, s in enumerate(frames)]
        path_results.append(
            _PathResult(
                label=label,
                indices=indices,
                ref_rel_e=ref_rel.tolist(),
                pred_rel_e=pred_rel.tolist(),
                ref_barrier=float(np.max(ref_rel)),
                pred_barrier=float(np.max(pred_rel)),
                force_mae=float(mae(ref_f, pred_f)),
                structs=frames,
            )
        )

    all_ref_f_flat = np.concatenate(all_ref_f)
    all_pred_f_flat = np.concatenate(all_pred_f)
    force_mae = float(mae(all_ref_f_flat, all_pred_f_flat))
    force_rmse = float(rmse(all_ref_f_flat, all_pred_f_flat))
    rel_energy_mae = (
        float(mae(all_ref_rel_e, all_pred_rel_e)) if all_ref_rel_e else float("nan")
    )
    barrier_mae = float(
        mae(
            [p.ref_barrier for p in path_results],
            [p.pred_barrier for p in path_results],
        )
    )

    return _ModelResults(
        force_mae=force_mae,
        force_rmse=force_rmse,
        rel_energy_mae=rel_energy_mae,
        barrier_mae=barrier_mae,
        paths=path_results,
    )


def _write_profiles_and_bands(model: str, results: _ModelResults) -> None:
    """
    Write per-path NEB trajectories and DFT-vs-MLIP energy profile plots.

    Parameters
    ----------
    model
        Model name.
    results
        Computed model results.
    """
    model_dir = OUT_PATH / model
    profile_dir = model_dir / "profiles"
    profile_dir.mkdir(parents=True, exist_ok=True)

    for path_res in results.paths:
        write(model_dir / f"band_{path_res.label}.extxyz", path_res.structs)

        fig = go.Figure()
        customdata = [path_res.label] * len(path_res.indices)
        fig.add_scatter(
            x=path_res.indices,
            y=path_res.ref_rel_e,
            name="DFT (PBE)",
            mode="lines+markers",
            line={"dash": "dash", "color": "#444444"},
            customdata=customdata,
            hovertemplate=(
                "Path %{customdata}<br>Image %{x}<br>"
                "DFT relative energy: %{y:.3f} eV<extra></extra>"
            ),
        )
        fig.add_scatter(
            x=path_res.indices,
            y=path_res.pred_rel_e,
            name=model,
            mode="lines+markers",
            customdata=customdata,
            hovertemplate=(
                "Path %{customdata}<br>Image %{x}<br>"
                f"{model} relative energy: %{{y:.3f}} eV<extra></extra>"
            ),
        )
        fig.update_layout(
            title=f"Dopant NEB profile: {path_res.label}",
            xaxis_title="NEB image index",
            yaxis_title="Relative energy / eV",
            showlegend=True,
        )
        fig.write_json(profile_dir / f"{path_res.label}.json")


def _write_overview_plots(model: str, results: _ModelResults) -> None:
    """
    Write per-model overview plots for Force MAE, Relative Energy, and Barriers.

    Parameters
    ----------
    model
        Model name.
    results
        Computed model results.
    """
    model_dir = OUT_PATH / model
    model_dir.mkdir(parents=True, exist_ok=True)

    path_labels = [p.label for p in results.paths]
    path_force_maes = [p.force_mae for p in results.paths]

    @plot_scatter(
        filename=model_dir / "figure_force_mae.json",
        title=f"Per-path force MAE ({model})",
        x_label="Dopant NEB path index",
        y_label="Force MAE / (eV/Å)",
        hoverdata={"Path": path_labels},
        hovertemplate="<b>Force MAE: </b>%{y:.3f} eV/Å<br>",
    )
    def plot_force_mae() -> dict[str, list[list]]:
        """
        Plot per-path force MAE.

        Returns
        -------
        dict[str, list[list]]
            Mapping of model name to x/y arrays.
        """
        return {model: [list(range(len(path_labels))), path_force_maes]}

    plot_force_mae()

    ref_rel_all: list[float] = []
    pred_rel_all: list[float] = []
    frame_indices: list[str] = []
    frame_paths: list[str] = []
    for path_res in results.paths:
        for img_idx, ref_val, pred_val in zip(
            path_res.indices[1:],
            path_res.ref_rel_e[1:],
            path_res.pred_rel_e[1:],
            strict=True,
        ):
            ref_rel_all.append(ref_val)
            pred_rel_all.append(pred_val)
            frame_indices.append(f"{img_idx:g}")
            frame_paths.append(path_res.label)

    @plot_parity(
        filename=model_dir / "figure_relative_energy.json",
        title=f"Relative energy parity ({model})",
        x_label="Reference relative energy / eV",
        y_label="Predicted relative energy / eV",
        hoverdata={"Image": frame_indices, "Path": frame_paths},
    )
    def plot_relative_energy() -> dict[str, list[float]]:
        """
        Plot per-frame relative energy parity.

        Returns
        -------
        dict[str, list[float]]
            Reference and predicted relative energies.
        """
        return {"ref": ref_rel_all, model: pred_rel_all}

    plot_relative_energy()

    @plot_parity(
        filename=model_dir / "figure_barrier.json",
        title=f"Forward barrier parity ({model})",
        x_label="Reference barrier / eV",
        y_label="Predicted barrier / eV",
        hoverdata={"Path": path_labels},
    )
    def plot_barriers() -> dict[str, list[float]]:
        """
        Plot per-path barrier parity.

        Returns
        -------
        dict[str, list[float]]
            Reference and predicted barrier heights.
        """
        return {
            "ref": [p.ref_barrier for p in results.paths],
            model: [p.pred_barrier for p in results.paths],
        }

    plot_barriers()


@pytest.fixture
def model_results() -> dict[str, _ModelResults]:
    """
    Compute metrics and write plots/assets for all completed models.

    Returns
    -------
    dict[str, _ModelResults]
        Results indexed by model name.
    """
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    results: dict[str, _ModelResults] = {}
    for model in completed_models(CALC_PATH, MODELS):
        structs = _load_structs(model)
        if structs is None:
            continue
        computed = _compute(structs)
        _write_profiles_and_bands(model, computed)
        _write_overview_plots(model, computed)
        results[model] = computed
    return results


@pytest.fixture
def metrics_dict(
    model_results: dict[str, _ModelResults],
) -> dict[str, dict[str, float]]:
    """
    Build raw metric dict for the benchmark table.

    Parameters
    ----------
    model_results
        Computed results indexed by model name.

    Returns
    -------
    dict[str, dict[str, float]]
        Metric values for all models.
    """
    return {
        "Force MAE": {m: r.force_mae for m, r in model_results.items()},
        "Force RMSE": {m: r.force_rmse for m, r in model_results.items()},
        "Relative Energy MAE": {m: r.rel_energy_mae for m, r in model_results.items()},
        "Barrier MAE": {m: r.barrier_mae for m, r in model_results.items()},
    }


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


def test_al2o3_defects(metrics: dict[str, dict]) -> None:
    """
    Run analysis for Al2O3 dopant NEB DFT singlepoints.

    Parameters
    ----------
    metrics
        Benchmark metrics table.
    """
    write_struct_info(
        data_path=CALC_PATH / "mock" / CASE_KEY / f"{BENCHMARK_DIR}.extxyz",
        out_path=OUT_PATH,
    )
