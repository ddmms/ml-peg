"""Tests for the Al2O3 dopant NEB and Al2O3 NEB stability benchmarks."""

from __future__ import annotations

from inspect import unwrap
import json
from pathlib import Path

from ase import Atoms
from ase.io import write
import dash
import numpy as np
import pytest

from ml_peg.analysis.nebs.al2o3_defects import analyse_al2o3_defects as defects_an
from ml_peg.analysis.nebs.al2o3_neb_stability import (
    analyse_al2o3_neb_stability as stab_an,
)
from ml_peg.analysis.utils.decorators import build_table
from ml_peg.app.nebs.al2o3_defects import app_al2o3_defects
from ml_peg.app.nebs.al2o3_neb_stability import app_al2o3_neb_stability
from ml_peg.calcs.nebs.al2o3_neb_stability.hops import (
    enumerate_hops,
    hop_endpoints,
    hop_label,
)


def _make_singlepoint_frame(
    neb_label: str,
    neb_index: int,
    ref_e: float,
    pred_e: float,
    ref_f: np.ndarray,
    pred_f: np.ndarray,
) -> Atoms:
    """Create a synthetic evaluated frame for al2o3_defects analysis tests."""
    atoms = Atoms(
        "AlO",
        positions=[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    atoms.info["NEB_label"] = neb_label
    atoms.info["NEB_index"] = neb_index
    atoms.info["ref_energy_ev"] = ref_e
    atoms.info["pred_energy_ev"] = pred_e
    atoms.arrays["ref_forces"] = ref_f
    atoms.arrays["pred_forces"] = pred_f
    return atoms


def test_al2o3_defects_analysis_metrics_and_plots(tmp_path: Path, monkeypatch) -> None:
    """Verify Force MAE, Relative Energy MAE, Barrier MAE, and plot artifacts."""
    calc_dir = tmp_path / "calc" / "test-model" / defects_an.CASE_KEY
    calc_dir.mkdir(parents=True)
    app_dir = tmp_path / "app"

    zero_f = np.zeros((2, 3))
    one_f = np.full((2, 3), 0.2)

    # Path A: constant +10 eV offset, exact relative energies (0, 1.0, 0.2), barrier=1.0
    # Path B: relative energies ref (0, 2.0, 0.0), pred (0, 2.6, 0.2) -> barrier err=0.6
    # Non-zero rel-energy errors: [0.0, 0.0, 0.6, 0.2] -> MAE = 0.2 eV
    # Barrier errors: [0.0, 0.6] -> MAE = 0.3 eV
    # Force errors: 3 frames with 0.0, 3 frames with 0.2 -> MAE = 0.1 eV/A
    frames = [
        _make_singlepoint_frame("Y_0_to_3", 0, -100.0, -90.0, zero_f, zero_f),
        _make_singlepoint_frame("Y_0_to_3", 20, -99.0, -89.0, zero_f, zero_f),
        _make_singlepoint_frame("Y_0_to_3", 50, -99.8, -89.8, zero_f, zero_f),
        _make_singlepoint_frame("Co_0_to_1", 0, -200.0, -50.0, zero_f, one_f),
        _make_singlepoint_frame("Co_0_to_1", 18, -198.0, -47.4, zero_f, one_f),
        _make_singlepoint_frame("Co_0_to_1", 50, -200.0, -49.8, zero_f, one_f),
    ]
    write(calc_dir / "al2o3_defects.extxyz", frames)

    monkeypatch.setattr(defects_an, "CALC_PATH", tmp_path / "calc")
    monkeypatch.setattr(defects_an, "OUT_PATH", app_dir)
    monkeypatch.setattr(defects_an, "MODELS", ["test-model"])
    monkeypatch.setattr(defects_an, "completed_models", lambda *_: ["test-model"])

    results = unwrap(defects_an.model_results)()
    metrics = unwrap(defects_an.metrics_dict)(results)

    assert metrics["Force MAE"]["test-model"] == pytest.approx(0.1)
    assert metrics["Relative Energy MAE"]["test-model"] == pytest.approx(0.2)
    assert metrics["Barrier MAE"]["test-model"] == pytest.approx(0.3)

    model_out = app_dir / "test-model"
    assert (model_out / "figure_force_mae.json").exists()
    assert (model_out / "figure_relative_energy.json").exists()
    assert (model_out / "figure_barrier.json").exists()
    assert (model_out / "profiles" / "Y_0_to_3.json").exists()
    assert (model_out / "profiles" / "Co_0_to_1.json").exists()
    assert (model_out / "band_Y_0_to_3.extxyz").exists()
    assert (model_out / "band_Co_0_to_1.extxyz").exists()

    barrier_fig = json.loads((model_out / "figure_barrier.json").read_text())
    assert barrier_fig["layout"]["xaxis"]["title"]["text"] == "Reference barrier / eV"
    assert barrier_fig["layout"]["yaxis"]["title"]["text"] == "Predicted barrier / eV"


def _write_hop_output(
    model_dir: Path, label: str, barrier: float, delta_e: float, max_force: float = 0.1
) -> None:
    """Write synthetic janus-core NEB result and band files for one hop."""
    with open(model_dir / f"{label}-neb-results.dat", "w", encoding="utf8") as out:
        print("#Barrier [eV] | delta E [eV] | Max force [eV/Å]", file=out)
        print(barrier, delta_e, max_force, file=out)

    band = []
    for i, energy in enumerate((0.0, barrier, delta_e)):
        atoms = Atoms("AlO", positions=[[0.0, 0.0, 0.0], [1.8 + 0.1 * i, 0.0, 0.0]])
        atoms.info["energy"] = energy
        band.append(atoms)
    write(model_dir / f"{label}-neb-band.extxyz", band)


def test_al2o3_neb_stability_analysis_and_completeness(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify hump-above-higher-endpoint failure logic and incomplete-run NaN."""
    calc_root = tmp_path / "calc"
    app_dir = tmp_path / "app"

    # Model A: 6 expected hops ->
    #   Y_0_to_1: OK (hump 1.5, dE 0.5, fmax 0.1)
    #   Y_0_to_2: uphill OK (barrier == dE == 8.0 -> hump 0, dE 8.0, fmax 0.2)
    #   Y_0_to_3: high hump fail (barrier 7.0, dE 1.0 -> hump 6.0 > 5.0)
    #   Y_0_to_4: NaN crash fail
    #   Y_0_to_5: monotonic energy explosion (barrier == dE == 1e15 -> hump 0, fail!)
    #   Y_0_to_6: force explosion (hump 1.5, dE 0.5, fmax 1e4 -> fail!)
    #   -> 4/6 failed
    m_full = calc_root / "model-full"
    m_full.mkdir(parents=True)
    _write_hop_output(m_full, "Y_0_to_1", barrier=2.0, delta_e=0.5, max_force=0.1)
    _write_hop_output(m_full, "Y_0_to_2", barrier=8.0, delta_e=8.0, max_force=0.2)
    _write_hop_output(m_full, "Y_0_to_3", barrier=7.0, delta_e=1.0, max_force=0.3)
    _write_hop_output(
        m_full, "Y_0_to_4", barrier=np.nan, delta_e=np.nan, max_force=np.nan
    )
    _write_hop_output(m_full, "Y_0_to_5", barrier=1e15, delta_e=1e15, max_force=1e8)
    _write_hop_output(m_full, "Y_0_to_6", barrier=2.0, delta_e=0.5, max_force=1e4)

    # Model B: missing expected hops -> must be scored as NaN
    m_partial = calc_root / "model-partial"
    m_partial.mkdir(parents=True)
    _write_hop_output(m_partial, "Y_0_to_1", barrier=1.0, delta_e=0.0)

    monkeypatch.setattr(stab_an, "CALC_PATH", calc_root)
    monkeypatch.setattr(stab_an, "OUT_PATH", app_dir)
    monkeypatch.setattr(stab_an, "MODELS", ["model-full", "model-partial"])
    monkeypatch.setattr(
        stab_an, "completed_models", lambda *_: ["model-full", "model-partial"]
    )
    monkeypatch.setattr(
        stab_an,
        "EXPECTED_HOP_LABELS",
        ("Y_0_to_1", "Y_0_to_2", "Y_0_to_3", "Y_0_to_4", "Y_0_to_5", "Y_0_to_6"),
    )

    rates = unwrap(stab_an.failure_rate)()
    assert rates["model-full"] == pytest.approx(4 / 6)
    assert np.isnan(rates["model-partial"])

    fig_path = app_dir / "model-full" / "figure_hop_barriers.json"
    assert fig_path.exists()
    fig = json.loads(fig_path.read_text())
    hover = fig["data"][0]["hovertemplate"]
    assert "Barrier above higher endpoint" in hover
    assert "Pred" not in hover
    assert (app_dir / "model-full" / "profiles" / "Y_0_to_1.json").exists()
    assert (app_dir / "model-full" / "band_Y_0_to_1.extxyz").exists()


def test_hop_enumeration_and_endpoints() -> None:
    """Verify bundled alpha-Al2O3 cell enumerates valid index-aligned dopant hops."""
    hops = enumerate_hops()
    assert len(hops) == 33
    assert hop_label(*hops[0]).startswith("Y_")

    start, end = hop_endpoints(*hops[0])
    assert len(start) == 119
    assert len(end) == 119
    assert list(start.symbols) == list(end.symbols)
    assert start.info["charge"] == 0
    assert start.info["spin"] == 1


def test_al2o3_apps_register_callbacks(tmp_path: Path, monkeypatch) -> None:
    """Verify both Al2O3 Dash apps instantiate and register callbacks cleanly."""
    dash.Dash(__name__)

    cases = (
        (
            app_al2o3_defects,
            "al2o3_defects",
            "figure_force_mae.json",
            "Force MAE",
            defects_an.DEFAULT_THRESHOLDS,
            defects_an.DEFAULT_WEIGHTS,
            defects_an.DEFAULT_TOOLTIPS,
        ),
        (
            app_al2o3_neb_stability,
            "al2o3_neb_stability",
            "figure_hop_barriers.json",
            "NEB failure rate",
            stab_an.DEFAULT_THRESHOLDS,
            stab_an.DEFAULT_WEIGHTS,
            stab_an.DEFAULT_TOOLTIPS,
        ),
    )

    for (
        module,
        benchmark_dir,
        figure_name,
        metric_col,
        thresholds,
        weights,
        tooltips,
    ) in cases:
        data_dir = tmp_path / benchmark_dir
        model_dir = data_dir / "test-model"
        (model_dir / "profiles").mkdir(parents=True)
        table_path = data_dir / f"{benchmark_dir}_metrics_table.json"

        @build_table(
            filename=table_path,
            metric_tooltips=tooltips,
            thresholds=thresholds,
            weights=weights,
        )
        def _build(col: str = metric_col) -> dict[str, dict[str, float]]:
            return {col: {"test-model": 0.1}}

        _build()
        (model_dir / figure_name).write_text(json.dumps({"data": [], "layout": {}}))
        monkeypatch.setattr(module, "DATA_PATH", data_dir)
        monkeypatch.setattr(module, "INFO_PATH", data_dir / "info.json")
        monkeypatch.setattr(module, "MODELS", ["test-model"])

        app = module.get_app()
        app.register_callbacks()
