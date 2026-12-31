"""Unit and end-to-end tests for the surfaces/mgo_water_interface benchmark."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read, write
import numpy as np
import pytest

from ml_peg.analysis import ANALYSIS_ROOT
from ml_peg.analysis.utils import decorators as ana_decorators
from ml_peg.analysis.utils.utils import load_metrics_config
import ml_peg.app as app_pkg
from ml_peg.app.surfaces.mgo_water_interface import (
    app_mgo_water_interface as app_mod,
)
from ml_peg.app.utils import utils as app_utils_mod
from ml_peg.app.utils.theory import theory_families, validate_metric_reference
import ml_peg.calcs as calcs_pkg
from ml_peg.calcs.surfaces.mgo_water_interface import (
    calc_mgo_water_interface as calc_mod,
)
from ml_peg.calcs.utils.run_log import end_run, start_run
import ml_peg.models as models_pkg
from ml_peg.models import get_models as get_models_mod
from ml_peg.utils.citations import load_benchmark_credits

ANA_MODULE_NAME = (
    "ml_peg.analysis.surfaces.mgo_water_interface.analyse_mgo_water_interface"
)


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


class _FailingAfterEnergyCalculator(Calculator):
    """Calculator that sets results['energy'] before raising an error."""

    implemented_properties = ["energy"]

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties or ["energy"], system_changes)
        assert atoms is not None
        assert type(atoms.info["charge"]) is int
        assert type(atoms.info["spin"]) is int
        self.results = {"energy": -1.0}
        raise RuntimeError("synthetic calculator failure")


class _FakeModel:
    """Minimal stand-in matching the ml_peg model adapter interface."""

    def __init__(
        self,
        l1l2_bias_ev: float = 0.0,
        dissoc_bias_ev: float = 0.0,
        *,
        failing: bool = False,
    ) -> None:
        self.l1l2_bias_ev = l1l2_bias_ev
        self.dissoc_bias_ev = dissoc_bias_ev
        self.failing = failing
        self.d3_called = False

    def get_calculator(self, precision: str = "high") -> Calculator:
        if self.failing:
            return _FailingAfterEnergyCalculator()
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


def _unwrap_fixture(fixture_def):
    """Return the underlying callable wrapped by ``@pytest.fixture``."""
    return fixture_def._get_wrapped_function()


def _seed_synthetic_dataset(
    s3_root: Path, n_l1l2: int = 24, n_dissoc: int = 24
) -> None:
    """Write synthetic L1/L2 and dissociation pairs to a fake S3 directory."""
    data_sub = s3_root / "mgo_water_interface"
    data_sub.mkdir(parents=True)

    cfgs: list[str] = []
    for i in range(n_l1l2):
        sys_id = f"l1l2_u{i:03d}"
        write(
            data_sub / f"{sys_id}.xyz",
            _make_pair("l1l2", sys_id, 0.02 * (i + 1), ("A", "B")),
        )
        cfgs.append(sys_id)
    for i in range(n_dissoc):
        sys_id = f"dissoc_d{i:03d}"
        write(
            data_sub / f"{sys_id}.xyz",
            _make_pair("dissoc", sys_id, -1.0 + 0.1 * i, ("M", "D")),
        )
        cfgs.append(sys_id)
    (data_sub / "list").write_text("\n".join(cfgs) + "\n", encoding="utf-8")


def _load_analysis_module(
    monkeypatch: pytest.MonkeyPatch,
    calcs_root: Path,
    app_root: Path,
    model_names: list[str],
):
    """Import analyse_mgo_water_interface against isolated temporary directories."""
    monkeypatch.setattr(calcs_pkg, "CALCS_ROOT", calcs_root)
    monkeypatch.setattr(app_pkg, "APP_ROOT", app_root)
    monkeypatch.setattr(models_pkg, "current_models", model_names)
    monkeypatch.setattr(
        get_models_mod,
        "get_model_names",
        lambda m=None, *_args, **_kwargs: list(model_names if m is None else m),
    )
    monkeypatch.setattr(
        ana_decorators,
        "get_model_names",
        lambda m=None, *_args, **_kwargs: list(model_names if m is None else m),
    )
    monkeypatch.setattr(
        app_utils_mod,
        "get_model_names",
        lambda m=None, *_args, **_kwargs: list(model_names if m is None else m),
    )
    sys.modules.pop(ANA_MODULE_NAME, None)
    return importlib.import_module(ANA_MODULE_NAME)


def test_metrics_and_citations_yaml() -> None:
    """Validate 4-metric YAML thresholds, weights, theory labels, and citations."""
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

    for name, metric in thresholds.items():
        validate_metric_reference(metric, f"mgo_water_interface [{name}]")
        assert theory_families(metric["level_of_theory"])

    citations_path = Path(calc_mod.__file__).parent / "citations.yml"
    credits = load_benchmark_credits(citations_path)
    assert len(credits.implementers) == 1
    assert credits.implementers[0].name == "Shu Yang"
    assert credits.implementers[0].github == "SYang4326"
    assert len(credits.contributors) == 0
    assert len(credits.citations) == 0


def test_calc_detaches_calculator_on_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure failing calculators detach, coerce charge to int, and log model name."""
    s3_root = tmp_path / "s3_cache"
    _seed_synthetic_dataset(s3_root, n_l1l2=1, n_dissoc=0)
    in_xyz = s3_root / "mgo_water_interface" / "l1l2_u000.xyz"
    in_frames = read(in_xyz, index=":")
    for frame in in_frames:
        frame.info["charge"] = 0.0
    write(in_xyz, in_frames)

    calc_out = tmp_path / "calc_out"
    monkeypatch.setattr(calc_mod, "OUT_PATH", calc_out)
    monkeypatch.setattr(calc_mod, "download_s3_data", lambda **_kw: s3_root)

    with pytest.warns(UserWarning, match="for fail_model on l1l2_u000"):
        calc_mod.test_mgo_water_interface(("fail_model", _FakeModel(failing=True)))

    out_xyz = calc_out / "fail_model" / "l1l2_u000.xyz"
    assert out_xyz.exists()
    frames = read(out_xyz, index=":")
    assert len(frames) == 2
    assert isinstance(frames[0].info["charge"], (int, np.integer))
    assert isinstance(frames[1].info["charge"], (int, np.integer))
    assert np.isnan(frames[0].get_potential_energy())
    assert np.isnan(frames[1].get_potential_energy())


def test_incomplete_mock_reference_skips_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skip analysis if mock outputs do not cover all 24 pairs per subset."""
    s3_root = tmp_path / "s3_cache"
    _seed_synthetic_dataset(s3_root, n_l1l2=10, n_dissoc=16)

    fake_calcs_root = tmp_path / "calcs"
    fake_app_root = tmp_path / "app"
    calc_out = fake_calcs_root / "surfaces" / "mgo_water_interface" / "outputs"
    monkeypatch.setattr(calc_mod, "OUT_PATH", calc_out)
    monkeypatch.setattr(calc_mod, "download_s3_data", lambda **_kw: s3_root)

    calc_mod.test_mgo_water_interface(("mock", _FakeModel()))
    try:
        with pytest.raises(pytest.skip.Exception, match="Incomplete mock reference"):
            _load_analysis_module(monkeypatch, fake_calcs_root, fake_app_root, ["mock"])
    finally:
        sys.modules.pop(ANA_MODULE_NAME, None)


@pytest.mark.parametrize("corruption", ["truncated", "missing_ref", "nan_ref"])
def test_invalid_mock_reference_skips_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corruption: str
) -> None:
    """Skip analysis when mock outputs are unreadable, missing keys, or non-finite."""
    s3_root = tmp_path / "s3_cache"
    _seed_synthetic_dataset(s3_root, n_l1l2=24, n_dissoc=24)

    fake_calcs_root = tmp_path / "calcs"
    fake_app_root = tmp_path / "app"
    calc_out = fake_calcs_root / "surfaces" / "mgo_water_interface" / "outputs"
    monkeypatch.setattr(calc_mod, "OUT_PATH", calc_out)
    monkeypatch.setattr(calc_mod, "download_s3_data", lambda **_kw: s3_root)

    calc_mod.test_mgo_water_interface(("mock", _FakeModel()))
    target_xyz = calc_out / "mock" / "l1l2_u000.xyz"
    if corruption == "truncated":
        target_xyz.write_text("5\nLattice=broken\nMg 0 0\n", encoding="utf-8")
        expected_msg = "Failed to read mock reference"
    elif corruption == "missing_ref":
        frames = read(target_xyz, index=":")
        del frames[0].info["ref"]
        write(target_xyz, frames)
        expected_msg = "Failed to read mock reference"
    else:
        frames = read(target_xyz, index=":")
        frames[0].info["ref"] = float("nan")
        write(target_xyz, frames)
        expected_msg = "Non-finite reference energies"

    try:
        with pytest.raises(pytest.skip.Exception, match=expected_msg):
            _load_analysis_module(monkeypatch, fake_calcs_root, fake_app_root, ["mock"])
    finally:
        sys.modules.pop(ANA_MODULE_NAME, None)


def test_end_to_end_calc_analysis_and_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run calc -> analysis -> 4-metric table & dual parity plots -> Dash app."""
    s3_root = tmp_path / "s3_cache"
    _seed_synthetic_dataset(s3_root, n_l1l2=24, n_dissoc=24)

    fake_calcs_root = tmp_path / "calcs"
    fake_app_root = tmp_path / "app"
    calc_out = fake_calcs_root / "surfaces" / "mgo_water_interface" / "outputs"
    ana_out = fake_app_root / "data" / "surfaces" / "mgo_water_interface"

    monkeypatch.setattr(calc_mod, "OUT_PATH", calc_out)
    monkeypatch.setattr(calc_mod, "download_s3_data", lambda **_kw: s3_root)

    models = {
        "mock": _FakeModel(l1l2_bias_ev=0.0, dissoc_bias_ev=0.0),
        "exact_model": _FakeModel(l1l2_bias_ev=0.0, dissoc_bias_ev=0.0),
        "mixed_model": _FakeModel(l1l2_bias_ev=-0.035, dissoc_bias_ev=0.175),
        "bad_model": _FakeModel(l1l2_bias_ev=-0.100, dissoc_bias_ev=0.450),
        "corrupt_model": _FakeModel(l1l2_bias_ev=0.0, dissoc_bias_ev=0.0),
        "failed_model": _FakeModel(l1l2_bias_ev=0.0, dissoc_bias_ev=0.0),
    }
    for mname, mobj in models.items():
        calc_mod.test_mgo_water_interface((mname, mobj))
        assert mobj.d3_called is True

    # Simulate a truncated XYZ in corrupt_model and a failed run log in failed_model
    (calc_out / "corrupt_model" / "l1l2_u000.xyz").write_text(
        "5\nLattice=broken\nMg 0 0\n", encoding="utf-8"
    )
    end_run(*start_run(calc_out, "failed_model"), "failed")

    eval_models = [
        "exact_model",
        "mixed_model",
        "bad_model",
        "corrupt_model",
        "failed_model",
    ]
    ana_mod = _load_analysis_module(
        monkeypatch, fake_calcs_root, fake_app_root, eval_models
    )
    try:
        # Unit checks on abs_mean_bias helper
        assert np.isclose(ana_mod.abs_mean_bias([10.0, 20.0], [15.0, 15.0]), 0.0)
        assert np.isclose(ana_mod.abs_mean_bias([10.0, 20.0], [0.0, 10.0]), 10.0)
        assert np.isnan(ana_mod.abs_mean_bias([], []))
        assert np.isnan(ana_mod.abs_mean_bias([1.0], [1.0, 2.0]))
        assert np.isnan(ana_mod.abs_mean_bias([1.0], [float("nan")]))

        # Run full decorated analysis pipeline
        l1l2_gaps = _unwrap_fixture(ana_mod.l1l2_vertical_gaps)()
        dissoc_gaps = _unwrap_fixture(ana_mod.dissoc_vertical_gaps)()
        l1l2_mae = _unwrap_fixture(ana_mod.l1l2_mae)(l1l2_gaps)
        l1l2_bias = _unwrap_fixture(ana_mod.l1l2_abs_bias)(l1l2_gaps)
        dissoc_mae = _unwrap_fixture(ana_mod.dissoc_mae)(dissoc_gaps)
        dissoc_bias = _unwrap_fixture(ana_mod.dissoc_abs_bias)(dissoc_gaps)
        _unwrap_fixture(ana_mod.metrics)(l1l2_mae, l1l2_bias, dissoc_mae, dissoc_bias)
    finally:
        sys.modules.pop(ANA_MODULE_NAME, None)

    table_json = ana_out / "mgo_water_interface_metrics_table.json"
    l1l2_fig_json = ana_out / "figure_l1l2_vertical_gaps.json"
    dissoc_fig_json = ana_out / "figure_dissoc_vertical_gaps.json"
    assert table_json.exists()
    assert l1l2_fig_json.exists()
    assert dissoc_fig_json.exists()
    assert (ana_out / "info.json").exists()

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

    # corrupt_model: truncated L1/L2 file yields NaN on L1/L2 without crashing
    assert np.isnan(by_model["corrupt_model"]["L1/L2 MAE"])
    assert np.isclose(by_model["corrupt_model"]["Dissoc MAE"], 0.0, atol=1e-6)

    # failed_model: excluded by completed_models -> NaN on both subsets
    assert np.isnan(by_model["failed_model"]["L1/L2 MAE"])
    assert np.isnan(by_model["failed_model"]["Dissoc MAE"])

    # Verify Dash app loads table/info and binds ordered structure lists to callbacks
    recorded_table_callbacks: list[dict] = []
    recorded_scatter_callbacks: list[dict] = []
    monkeypatch.setattr(app_mod, "DATA_PATH", ana_out)
    monkeypatch.setattr(app_mod, "INFO_PATH", ana_out / "info.json")
    monkeypatch.setattr(
        app_mod,
        "plot_from_table_column",
        lambda **kwargs: recorded_table_callbacks.append(kwargs),
    )
    monkeypatch.setattr(
        app_mod,
        "struct_from_scatter",
        lambda **kwargs: recorded_scatter_callbacks.append(kwargs),
    )

    app_instance = app_mod.get_app()
    app_instance.register_callbacks()

    assert len(recorded_table_callbacks) == 1
    assert set(recorded_table_callbacks[0]["column_to_plot"]) == {
        "L1/L2 MAE",
        "L1/L2 Abs Mean Bias",
        "Dissoc MAE",
        "Dissoc Abs Mean Bias",
    }
    assert len(recorded_scatter_callbacks) == 2

    l1l2_structs = recorded_scatter_callbacks[0]["structs"]
    dissoc_structs = recorded_scatter_callbacks[1]["structs"]
    assert l1l2_structs == {
        f"l1l2_u{i:03d}": f"/assets/surfaces/mgo_water_interface/mock/l1l2_u{i:03d}.xyz"
        for i in range(24)
    }
    assert dissoc_structs == {
        f"dissoc_d{i:03d}": (
            f"/assets/surfaces/mgo_water_interface/mock/dissoc_d{i:03d}.xyz"
        )
        for i in range(24)
    }

    # Removing a middle asset preserves ID-to-asset mapping without index shift
    (ana_out / "mock" / "l1l2_u001.xyz").unlink()
    recorded_scatter_callbacks.clear()
    app_instance.register_callbacks()
    sparse_l1l2 = recorded_scatter_callbacks[0]["structs"]
    assert "l1l2_u001" not in sparse_l1l2
    assert (
        sparse_l1l2["l1l2_u002"]
        == "/assets/surfaces/mgo_water_interface/mock/l1l2_u002.xyz"
    )

    # Verify parity plot hoverdata ordering matches the structure map keys
    l1l2_fig = json.loads(l1l2_fig_json.read_text(encoding="utf-8"))
    exact_trace = next(t for t in l1l2_fig["data"] if t.get("name") == "exact_model")
    assert [row[0] for row in exact_trace["customdata"]] == [
        f"l1l2_u{i:03d}" for i in range(24)
    ]
