"""Unit and end-to-end tests for the surfaces/mgo_water_interface benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import write
import numpy as np
import pytest

from ml_peg.analysis import ANALYSIS_ROOT
from ml_peg.analysis.surfaces.mgo_water_interface import (
    analyse_mgo_water_interface as ana_mod,
)
from ml_peg.analysis.utils.utils import load_metrics_config
from ml_peg.app.surfaces.mgo_water_interface import (
    app_mgo_water_interface as app_mod,
)
from ml_peg.calcs import CALCS_ROOT
from ml_peg.calcs.surfaces.mgo_water_interface import (
    calc_mgo_water_interface as calc_mod,
)
from ml_peg.utils.citations import load_benchmark_credits


class _SyntheticInterfaceCalculator(Calculator):
    """Deterministic ASE calculator with controllable subset biases."""

    implemented_properties = ["energy"]

    def __init__(self, l1l2_bias_ev: float = 0.0, dissoc_bias_ev: float = 0.0) -> None:
        super().__init__()
        self.l1l2_bias_ev = l1l2_bias_ev
        self.dissoc_bias_ev = dissoc_bias_ev

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties or ["energy"], system_changes)
        assert atoms is not None
        subset = str(atoms.info.get("subset", ""))
        state = str(atoms.info.get("state", ""))
        ref_ev = float(atoms.info.get("ref", 0.0))
        if subset == "l1l2":
            energy = (ref_ev + self.l1l2_bias_ev) if state == "B" else 0.0
        elif subset == "dissoc":
            energy = (ref_ev + self.dissoc_bias_ev) if state == "D" else 0.0
        else:
            energy = 0.0
        self.results = {"energy": float(energy)}


class _FakeModel:
    """Minimal stand-in matching the ml_peg model adapter interface."""

    def __init__(self, l1l2_bias_ev: float = 0.0, dissoc_bias_ev: float = 0.0) -> None:
        self.l1l2_bias_ev = l1l2_bias_ev
        self.dissoc_bias_ev = dissoc_bias_ev
        self.d3_called = False

    def get_calculator(self, precision: str = "high") -> Calculator:
        return _SyntheticInterfaceCalculator(
            l1l2_bias_ev=self.l1l2_bias_ev,
            dissoc_bias_ev=self.dissoc_bias_ev,
        )

    def add_d3_calculator(self, calc: Calculator) -> Calculator:
        self.d3_called = True
        return calc


def _make_pair(
    subset: str, sys_id: str, ref_ev: float, states: tuple[str, str]
) -> list[Atoms]:
    """Create a minimal periodic two-frame proton-transfer pair."""
    cell = [12.66, 12.66, 30.0]
    a0 = Atoms(
        "MgO2H2",
        positions=[
            [0.0, 0.0, 2.0],
            [2.1, 0.0, 2.0],
            [0.0, 0.0, 4.1],
            [0.9, 0.0, 4.1],
            [0.0, 0.9, 4.4],
        ],
        cell=cell,
        pbc=True,
    )
    a1 = a0.copy()
    a1.positions[3, 0] += 0.35
    for atoms, state in zip((a0, a1), states, strict=True):
        atoms.info.update(
            {
                "subset": subset,
                "system": sys_id,
                "state": state,
                "ref": ref_ev,
                "charge": 0,
                "spin": 1,
            }
        )
    return [a0, a1]


def test_metrics_and_citations_yaml() -> None:
    """Validate 4-metric YAML thresholds, weights, and citations schema."""
    metrics_path = ANALYSIS_ROOT / "surfaces" / "mgo_water_interface" / "metrics.yml"
    thresholds, tooltips, weights = load_metrics_config(metrics_path)
    expected_metrics = {
        "L1/L2 MAE",
        "L1/L2 Abs Mean Bias",
        "Dissoc MAE",
        "Dissoc Abs Mean Bias",
    }
    assert set(thresholds) == expected_metrics
    assert thresholds["L1/L2 MAE"]["good"] == 10.0
    assert thresholds["L1/L2 MAE"]["bad"] == 60.0
    assert thresholds["L1/L2 Abs Mean Bias"]["good"] == 10.0
    assert thresholds["L1/L2 Abs Mean Bias"]["bad"] == 60.0
    assert thresholds["Dissoc MAE"]["good"] == 50.0
    assert thresholds["Dissoc MAE"]["bad"] == 300.0
    assert thresholds["Dissoc Abs Mean Bias"]["good"] == 50.0
    assert thresholds["Dissoc Abs Mean Bias"]["bad"] == 300.0
    assert weights["L1/L2 MAE"] == 1.0
    assert weights["Dissoc MAE"] == 1.0
    assert weights["L1/L2 Abs Mean Bias"] == 0.0
    assert weights["Dissoc Abs Mean Bias"] == 0.0
    assert all(m in tooltips for m in expected_metrics)

    citations_path = CALCS_ROOT / "surfaces" / "mgo_water_interface" / "citations.yml"
    credits = load_benchmark_credits(citations_path)
    assert len(credits.implementers) == 1
    assert credits.implementers[0].name == "Shu Yang"
    assert credits.implementers[0].github == "SYang4326"
    assert len(credits.contributors) == 0
    assert len(credits.citations) == 0


def test_end_to_end_calc_analysis_and_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run calc -> analysis -> 4-metric table & dual parity plots -> Dash app."""
    s3_root = tmp_path / "s3_cache"
    data_sub = s3_root / "mgo_water_interface"
    data_sub.mkdir(parents=True)

    cfgs: list[str] = []
    for i in range(4):
        sys_id = f"l1l2_u{i:03d}"
        write(
            data_sub / f"{sys_id}.xyz",
            _make_pair("l1l2", sys_id, 0.05 * (i + 1), ("A", "B")),
        )
        cfgs.append(sys_id)
    for i in range(4):
        sys_id = f"dissoc_d{i:03d}"
        write(
            data_sub / f"{sys_id}.xyz",
            _make_pair("dissoc", sys_id, -1.0 + 0.8 * i, ("M", "D")),
        )
        cfgs.append(sys_id)
    (data_sub / "list").write_text("\n".join(cfgs) + "\n", encoding="utf-8")

    calc_out = tmp_path / "calc_outputs"
    ana_out = tmp_path / "app_data"

    monkeypatch.setattr(calc_mod, "OUT_PATH", calc_out)
    monkeypatch.setattr(calc_mod, "download_s3_data", lambda **_kw: s3_root)

    models = {
        "exact_model": _FakeModel(l1l2_bias_ev=0.0, dissoc_bias_ev=0.0),
        "mixed_model": _FakeModel(l1l2_bias_ev=-0.035, dissoc_bias_ev=0.175),
        "bad_model": _FakeModel(l1l2_bias_ev=-0.100, dissoc_bias_ev=0.450),
    }
    for mname, mobj in models.items():
        calc_mod.test_mgo_water_interface((mname, mobj))
        assert mobj.d3_called is True

    monkeypatch.setattr(ana_mod, "CALC_PATH", calc_out)
    monkeypatch.setattr(ana_mod, "OUT_PATH", ana_out)
    monkeypatch.setattr(ana_mod, "MODELS", list(models.keys()))
    monkeypatch.setattr(ana_mod, "DEFAULT_THRESHOLDS", ana_mod.DEFAULT_THRESHOLDS)

    ana_mod.test_mgo_water_interface()

    table_json = ana_out / "mgo_water_interface_metrics_table.json"
    assert table_json.exists()
    assert (ana_out / "figure_mgo_water_l1l2.json").exists()
    assert (ana_out / "figure_mgo_water_dissoc.json").exists()

    payload = json.loads(table_json.read_text(encoding="utf-8"))
    by_model = {r["MLIP"]: r for r in payload["data"]}

    # exact_model: 0 meV on both subsets -> score 1.0
    assert np.isclose(by_model["exact_model"]["L1/L2 MAE"], 0.0, atol=1e-6)
    assert np.isclose(by_model["exact_model"]["Dissoc MAE"], 0.0, atol=1e-6)
    assert np.isclose(by_model["exact_model"]["Score"], 1.0, atol=1e-4)

    # mixed_model: 35 meV L1/L2 -> 0.5, 175 meV dissoc -> 0.5 -> overall 0.5
    assert np.isclose(by_model["mixed_model"]["L1/L2 MAE"], 35.0, atol=1e-4)
    assert np.isclose(by_model["mixed_model"]["L1/L2 Abs Mean Bias"], 35.0, atol=1e-4)
    assert np.isclose(by_model["mixed_model"]["Dissoc MAE"], 175.0, atol=1e-4)
    assert np.isclose(by_model["mixed_model"]["Dissoc Abs Mean Bias"], 175.0, atol=1e-4)
    assert np.isclose(by_model["mixed_model"]["Score"], 0.5, atol=1e-4)

    # bad_model: >60 and >300 meV -> score 0.0
    assert np.isclose(by_model["bad_model"]["Score"], 0.0, atol=1e-4)

    # Verify Dash app constructs cleanly
    monkeypatch.setattr(app_mod, "DATA_PATH", ana_out)
    monkeypatch.setattr(app_mod, "DOCS_URL", app_mod.DOCS_URL)
    app_instance = app_mod.get_app()
    assert app_instance is not None
    assert set(app_instance.plots.keys()) == {
        "L1/L2 MAE",
        "L1/L2 Abs Mean Bias",
        "Dissoc MAE",
        "Dissoc Abs Mean Bias",
    }
