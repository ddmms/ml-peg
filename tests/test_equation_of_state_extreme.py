"""Tests for the extreme compression/tension EOS benchmark (ml-peg#1119)."""

from __future__ import annotations

import json

from ase.build import bulk
import numpy as np
import pytest

from ml_peg.analysis.bulk_crystal.equation_of_state_extreme import (
    analyse_equation_of_state_extreme as extreme_analysis,
)
from ml_peg.analysis.bulk_crystal.equation_of_state_extreme.analyse_equation_of_state_extreme import (  # noqa: E501
    DEFAULT_THRESHOLDS,
    compare_curve_against_reference,
    compare_model,
    compute_curve_metrics,
    find_equilibrium_v_frac,
)
from ml_peg.app.bulk_crystal.equation_of_state_extreme import (
    app_equation_of_state_extreme as app_module,
)
from ml_peg.app.utils.theory import validate_metric_reference
from ml_peg.calcs.bulk_crystal.equation_of_state_extreme.calc_equation_of_state_extreme import (  # noqa: E501
    VOLUME_SCALE_FACTORS,
    scaled_extreme_structures,
)


def test_scaled_extreme_structures_grid():
    """Scaled cells span 0.70 to 1.30 V0 and keep equilibrium scaling."""
    atoms = bulk("Al", "fcc", a=4.05)
    structs = scaled_extreme_structures(atoms, "Al-FCC", linear_scale_v0=1.0)
    ratios = [s.get_volume() / atoms.get_volume() for s in structs]
    assert ratios == pytest.approx(list(VOLUME_SCALE_FACTORS))
    assert all(s.info["label"] == "Al-FCC" for s in structs)


def test_compute_curve_metrics_detects_collapse():
    """Compression softening/turning points and MAE are flagged accurately."""
    vf = np.array([0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30])
    p_ref = np.array([59.2, 26.4, 7.7, 0.0, -8.8, -12.1, -13.5])
    p_bad = np.array([-70.1, -12.6, 2.9, 0.0, -5.4, -8.9, -11.0])

    m = compute_curve_metrics(vf, p_bad, p_ref)
    assert m["compression_turning_points"] >= 2
    assert m["compression_p_mae_gpa"] > 50.0
    assert m["tensile_limit_p_err_gpa"] == pytest.approx(2.5)


def test_compare_model_aggregates_pbe_and_r2scan():
    """Model comparison handles both PBE and r2SCAN references."""
    vf = np.array([0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30])
    p_good = np.array([60.0, 28.0, 9.0, 0.0, -7.0, -11.0, -13.0])
    p_bad = np.array([-60.0, -10.0, 3.0, 0.0, -7.0, -11.0, -13.0])
    ref = {"Al-FCC": {"v_fracs": vf, "pressures": p_good}}

    comp_good = compare_model(
        {"Al-FCC": {"v_fracs": vf, "pressures": p_good}}, ref, ref
    )
    assert comp_good["Al-FCC"]["Compression P MAE (PBE)"] == pytest.approx(0.0)
    assert comp_good["Al-FCC"]["Unphysical Turning Points"] == 0.0

    comp_bad = compare_model({"Al-FCC": {"v_fracs": vf, "pressures": p_bad}}, ref, ref)
    assert comp_bad["Al-FCC"]["Unphysical Turning Points"] == 1.0


def test_find_equilibrium_v_frac_and_no_clamping_overlap():
    """Shifted DFT V0 normalizes V/V0 cleanly without clamping beyond DFT bounds."""
    vf_raw = np.array([0.70, 0.75, 0.80, 0.85, 0.90, 1.00, 1.10, 1.20, 1.30])
    # Zero pressure at 0.9683 * V_ref (matching r2SCAN Al-FCC shift)
    p_dft = -120.0 * (vf_raw - 0.9683) + 60.0 * (vf_raw - 0.9683) ** 2
    v0_ratio = find_equilibrium_v_frac(vf_raw, p_dft)
    assert v0_ratio == pytest.approx(0.9683, abs=1e-3)

    # Identical physics evaluated at V/V0_MLIP yields ~0 error even though
    # vf_norm[0] = 0.70 / 0.9683 > 0.70 (outside clamping range if unnormalized)
    vf_norm = vf_raw / v0_ratio
    assert vf_norm[0] > 0.72
    vf_ml = np.array([0.70, 0.75, 0.80, 0.85, 0.90, 1.00, 1.10, 1.20, 1.30])
    p_ml = (
        -120.0 * (vf_ml * v0_ratio - 0.9683) + 60.0 * (vf_ml * v0_ratio - 0.9683) ** 2
    )
    res = compare_curve_against_reference(vf_ml, p_ml, vf_norm, p_dft)
    assert res["compression_p_mae_gpa"] < 0.05
    assert res["tensile_limit_p_err_gpa"] < 0.05

    # No-root curve safely falls back to 1.0
    assert find_equilibrium_v_frac(vf_raw, np.linspace(10.0, 1.0, len(vf_raw))) == 1.0


def test_compare_model_ignores_non_reference_labels():
    """Non-solid / unsupported Z>88 model curves do not pollute benchmark metrics."""
    vf = np.array([0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30])
    p_good = np.array([60.0, 28.0, 9.0, 0.0, -7.0, -11.0, -13.0])
    ref = {"Al-FCC": {"v_fracs": vf, "pressures": p_good}}
    curves = {
        "Al-FCC": {"v_fracs": vf, "pressures": p_good},
        "Fm-FCC": {"v_fracs": vf, "pressures": np.full_like(vf, np.nan)},
    }
    comp = compare_model(curves, ref, ref)
    assert list(comp) == ["Al-FCC"]
    assert comp["Al-FCC"]["Unphysical Turning Points"] == 0.0


def test_metrics_levels_of_theory_valid():
    """All metric entries carry valid theory-family metadata."""
    from yaml import safe_load

    cfg = safe_load(extreme_analysis.METRICS_CONFIG_PATH.read_text(encoding="utf8"))
    assert list(cfg["metrics"]) == list(DEFAULT_THRESHOLDS)
    for name, metric in cfg["metrics"].items():
        validate_metric_reference(metric, f"equation_of_state_extreme [{name}]")


def test_extreme_app_instantiates(tmp_path, monkeypatch):
    """Benchmark Dash app factory constructs cleanly given a metrics table."""
    table_payload = {
        "data": [
            {
                "MLIP": "mace-mh-1",
                "id": "mace-mh-1",
                "Compression P MAE (PBE)": 2.5,
                "Compression P MAE (r2SCAN)": 3.0,
                "Unphysical Turning Points": 0.0,
                "Score": 0.9,
            }
        ],
        "columns": [
            {"id": "MLIP", "name": "MLIP"},
            {"id": "Compression P MAE (PBE)", "name": "Compression P MAE (PBE)"},
            {"id": "Compression P MAE (r2SCAN)", "name": "Compression P MAE (r2SCAN)"},
            {"id": "Unphysical Turning Points", "name": "Unphysical Turning Points"},
            {"id": "Score", "name": "Score"},
        ],
        "weights": {
            "Compression P MAE (PBE)": 1.0,
            "Compression P MAE (r2SCAN)": 1.0,
            "Unphysical Turning Points": 1.0,
        },
        "thresholds": {
            "Compression P MAE (PBE)": {"good": 2.0, "bad": 20.0, "unit": "GPa"},
            "Compression P MAE (r2SCAN)": {"good": 2.0, "bad": 20.0, "unit": "GPa"},
            "Unphysical Turning Points": {"good": 0.0, "bad": 10.0, "unit": "%"},
        },
        "tooltip_header": {
            "Compression P MAE (PBE)": "PBE pressure error",
            "Compression P MAE (r2SCAN)": "r2SCAN pressure error",
            "Unphysical Turning Points": "Turning points",
        },
    }
    (tmp_path / "eos_extreme_metrics_table.json").write_text(
        json.dumps(table_payload), encoding="utf8"
    )
    monkeypatch.setattr(app_module, "DATA_PATH", tmp_path)
    monkeypatch.setattr(app_module, "INFO_PATH", tmp_path / "info.json")
    app = app_module.get_app()
    assert app.name == app_module.BENCHMARK_NAME
