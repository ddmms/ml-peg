"""Tests for the extreme compression/tension EOS benchmark (ml-peg#1119)."""

from __future__ import annotations

import json
from pathlib import Path

from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read as ase_read
from ase.io import write as ase_write
import numpy as np
import pytest

from ml_peg.analysis.bulk_crystal.equation_of_state_extreme import (
    analyse_equation_of_state_extreme as extreme_analysis,
)
from ml_peg.analysis.bulk_crystal.equation_of_state_extreme.analyse_equation_of_state_extreme import (  # noqa: E501
    DEFAULT_THRESHOLDS,
    PRESCRIBED_SCALES,
    _element_values,
    compare_curve_against_reference,
    compare_model,
    compute_curve_metrics,
    find_equilibrium_v_frac,
    load_curves,
    load_reference,
)
from ml_peg.app.bulk_crystal.equation_of_state_extreme import (
    app_equation_of_state_extreme as app_module,
)
from ml_peg.app.utils.theory import validate_metric_reference
from ml_peg.calcs.bulk_crystal.equation_of_state_extreme import (
    calc_equation_of_state_extreme as extreme_calc,
)
from ml_peg.calcs.bulk_crystal.equation_of_state_extreme.calc_equation_of_state_extreme import (  # noqa: E501
    VOLUME_SCALE_FACTORS,
    find_equilibrium_scale,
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

    # No-root curve returns None instead of silently falling back to 1.0
    assert find_equilibrium_v_frac(vf_raw, np.linspace(10.0, 1.0, len(vf_raw))) is None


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


class _DummyHookeanCalc(Calculator):
    """Minimal isotropic stress calculator for equilibrium scale search tests."""

    implemented_properties = ["energy", "stress"]

    def __init__(self, target_vol: float) -> None:
        super().__init__()
        self.target_vol = target_vol

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        """Return quadratic volume energy and linear isotropic stress."""
        super().calculate(atoms, properties, system_changes)
        vol = atoms.get_volume()
        dv = vol - self.target_vol
        # E = 0.5 * k * (V - V0)^2 -> P = -dE/dV = -k * (V - V0); stress_xx = -P
        k = 1.0
        stress_iso = k * dv
        self.results = {
            "energy": 0.5 * k * dv**2,
            "stress": np.array([stress_iso, stress_iso, stress_iso, 0.0, 0.0, 0.0]),
        }


def test_find_equilibrium_scale_metadata_and_no_crossing():
    """Equilibrium scale finder reports convergence metadata and no-crossing bounds."""
    atoms = bulk("Al", "fcc", a=4.05)
    target_vol = atoms.get_volume() * (1.03**3)
    s0, meta = find_equilibrium_scale(atoms, _DummyHookeanCalc(target_vol))
    assert s0 == pytest.approx(1.03, abs=1e-4)
    assert meta["equilibrium_found"] is True
    assert meta["equilibrium_at_bound"] is False
    assert abs(meta["equilibrium_residual_p_gpa"]) < 1e-2

    # Minimum outside bounds=(0.85, 1.15) triggers energy-minimization fallback
    far_vol = atoms.get_volume() * (2.0**3)
    s_bound, meta_bound = find_equilibrium_scale(atoms, _DummyHookeanCalc(far_vol))
    assert meta_bound["equilibrium_found"] is False
    assert meta_bound["equilibrium_at_bound"] is True
    assert s_bound == pytest.approx(1.15, abs=1e-2)


def test_nan_handling_preserves_domain_checks_and_tensile_isolation():
    """Missing compression fails check without flagging tensile NaNs as collapse."""
    vf = np.array([0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30])
    p_ref = np.array([59.2, 26.4, 7.7, 0.0, -8.8, -12.1, -13.5])

    # Missing compression frame must not interpolate across NaN
    p_comp_nan = p_ref.copy()
    p_comp_nan[1] = np.nan
    m_comp = compute_curve_metrics(vf, p_comp_nan, p_ref)
    assert m_comp["comp_failed"] == 1.0
    assert m_comp["failed"] == 1.0
    assert np.isnan(m_comp["compression_p_mae_gpa"])

    ref = {"Al-FCC": {"v_fracs": vf, "pressures": p_ref}}
    comp_nan_model = compare_model(
        {"Al-FCC": {"v_fracs": vf, "pressures": p_comp_nan}}, ref, ref
    )
    assert np.isnan(comp_nan_model["Al-FCC"]["Unphysical Turning Points"])

    # Missing tensile frame only should NOT mark compression failed or turning point
    p_tensile_nan = p_ref.copy()
    p_tensile_nan[-1] = np.nan
    m_tensile = compute_curve_metrics(vf, p_tensile_nan, p_ref)
    assert m_tensile["comp_failed"] == 0.0
    assert m_tensile["failed"] == 1.0
    assert m_tensile["compression_p_mae_gpa"] == pytest.approx(0.0)
    assert m_tensile["compression_turning_points"] == 0.0
    assert np.isnan(m_tensile["tensile_limit_p_err_gpa"])


def test_compare_model_propagates_normalization_invalid_and_element_nan():
    """Invalid equilibrium normalization voids turning points; missing elements NaN."""
    vf = np.array([0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30])
    p_good = np.array([60.0, 28.0, 9.0, 0.0, -7.0, -11.0, -13.0])
    ref = {
        "Al-FCC": {"v_fracs": vf, "pressures": p_good},
        "Al-BCC": {"v_fracs": vf, "pressures": p_good},
    }
    curves = {
        "Al-FCC": {"v_fracs": vf, "pressures": p_good, "normalization_valid": False},
        "Al-BCC": {"v_fracs": vf, "pressures": p_good, "normalization_valid": True},
    }
    comp = compare_model(curves, ref, ref)
    assert np.isnan(comp["Al-FCC"]["Unphysical Turning Points"])
    assert comp["Al-BCC"]["Unphysical Turning Points"] == 0.0
    assert np.isnan(_element_values(comp, "Unphysical Turning Points")["Al"])


def test_load_reference_explicit_path_and_load_curves_padding(
    tmp_path: Path, monkeypatch
):
    """Explicit ref_path loads cleanly and load_curves pads missing frames with NaN."""
    ref_file = tmp_path / "ref.json"
    ref_file.write_text(
        json.dumps(
            {
                "PBE": {
                    "Al-FCC": {
                        "v_fracs": [0.70, 1.00, 1.30],
                        "pressures_gpa": [60.0, 0.0, -12.0],
                    }
                },
                "R2SCAN": {},
            }
        ),
        encoding="utf8",
    )
    loaded_ref = load_reference(xc="PBE", ref_path=ref_file)
    assert "Al-FCC" in loaded_ref
    assert loaded_ref["Al-FCC"]["pressures"] == pytest.approx([60.0, 0.0, -12.0])

    model_dir = tmp_path / "dummy-model"
    model_dir.mkdir()
    frames = []
    for scale in PRESCRIBED_SCALES[:3]:
        at = bulk("Al", "fcc", a=4.05)
        at.info["label"] = "Al-FCC"
        at.info["volume_scale"] = float(scale)
        at.info["mlip_pressure_gpa"] = float(-50.0 * (scale - 1.0))
        at.info["normalization_valid"] = False
        frames.append(at)
    ase_write(model_dir / "unaries_extreme.extxyz", frames)

    corrupt_dir = tmp_path / "corrupt-model"
    corrupt_dir.mkdir()
    (corrupt_dir / "unaries_extreme.extxyz").write_text(
        "not a valid extxyz file\n", encoding="utf8"
    )

    monkeypatch.setattr(extreme_analysis, "CALC_PATH", tmp_path)
    assert load_curves("corrupt-model") is None
    curves = load_curves("dummy-model")
    assert curves is not None
    assert len(curves["Al-FCC"]["v_fracs"]) == len(PRESCRIBED_SCALES)
    assert np.isnan(curves["Al-FCC"]["pressures"][3:]).all()
    assert curves["Al-FCC"]["normalization_valid"] is False


def test_constant_compression_curve_flagged_as_turning_point() -> None:
    """Flat compression curves with zero pressure variation must not get full credit."""
    vf = np.array([0.70, 0.75, 0.80, 0.85, 0.90, 1.00, 1.10, 1.20, 1.30])
    p_flat = np.full_like(vf, 5.0)
    res = compute_curve_metrics(vf, p_flat)
    assert res["compression_turning_points"] >= 1.0
    assert res["comp_failed"] == 0.0

    # A strictly decreasing compression curve still passes cleanly
    p_mono = np.array([60.0, 45.0, 30.0, 18.0, 8.0, 0.0, -5.0, -7.0, -6.0])
    res_mono = compute_curve_metrics(vf, p_mono)
    assert res_mono["compression_turning_points"] == 0.0


def test_multiline_equilibrium_error_is_single_line_in_extxyz(
    tmp_path: Path, monkeypatch
) -> None:
    """Multiline equilibrium errors are sanitized and do not corrupt extxyz output."""
    unaries_dir = tmp_path / "structures" / "unaries"
    unaries_dir.mkdir(parents=True)
    ase_write(unaries_dir / "Al-FCC.xsf", bulk("Al", "fcc", a=4.05))
    ase_write(unaries_dir / "Cu-FCC.xsf", bulk("Cu", "fcc", a=3.61))

    class _SimpleCalc(Calculator):
        implemented_properties = ["energy", "stress"]

        def calculate(
            self,
            atoms=None,
            properties=("energy", "stress"),
            system_changes=all_changes,
        ) -> None:
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": -1.0, "stress": np.zeros(6)}

    class _DummyModel:
        def get_calculator(self, precision: str = "high") -> Calculator:
            return _SimpleCalc()

    def _fake_find_eq(atoms, calc):
        if atoms.get_chemical_symbols()[0] == "Al":
            raise RuntimeError("line one\n  line two\twith\nline three")
        return 1.0, {
            "equilibrium_found": True,
            "equilibrium_residual_p_gpa": 0.0,
            "equilibrium_at_bound": False,
        }

    out_root = tmp_path / "outputs"
    monkeypatch.setattr(extreme_calc.acwf_calc, "get_data_path", lambda: tmp_path)
    monkeypatch.setattr(extreme_calc, "OUT_PATH", out_root)
    monkeypatch.setattr(extreme_calc, "find_equilibrium_scale", _fake_find_eq)

    with pytest.warns(UserWarning, match="Equilibrium search failed for Al-FCC"):
        extreme_calc.test_equation_of_state_extreme(("dummy", _DummyModel()))

    reloaded = ase_read(out_root / "dummy" / "unaries_extreme.extxyz", index=":")
    assert len(reloaded) == 2 * len(PRESCRIBED_SCALES)

    al_frames = [at for at in reloaded if at.info["label"] == "Al-FCC"]
    cu_frames = [at for at in reloaded if at.info["label"] == "Cu-FCC"]
    assert len(al_frames) == len(PRESCRIBED_SCALES)
    assert len(cu_frames) == len(PRESCRIBED_SCALES)
    assert all(at.info["normalization_valid"] is False for at in al_frames)
    assert all(
        at.info["equilibrium_error"] == "line one line two with line three"
        for at in al_frames
    )
    assert all(at.info["normalization_valid"] is True for at in cu_frames)
    assert all(np.isfinite(at.info["mlip_pressure_gpa"]) for at in cu_frames)
