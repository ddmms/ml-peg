"""Test NaCl water density inputs, sampling and structure selection."""

from __future__ import annotations

from inspect import unwrap
import json
from types import SimpleNamespace
from unittest.mock import Mock

from ase import Atoms, units
from ase.calculators.idealgas import IdealGas
from ase.io import Trajectory, write
import numpy as np
import pytest

from ml_peg.analysis.molecular_dynamics.nacl_water_density import (
    analyse_nacl_water_density as analysis,
)
from ml_peg.app.molecular_dynamics.nacl_water_density import (
    app_nacl_water_density as app,
)
from ml_peg.calcs.molecular_dynamics.nacl_water_density import (
    calc_nacl_water_density as calc,
)
from ml_peg.calcs.utils.run_log import end_run, start_run
from ml_peg.models.models import MockCalc


def solution(pairs):
    """Build a periodic test cell with the benchmark composition."""
    atoms = Atoms(f"H540O270Na{pairs}Cl{pairs}", cell=[25] * 3, pbc=True)
    atoms.info.update(
        n_water=270, n_nacl_pairs=pairs, molality_mol_per_kg=pairs / (270 * 0.01801528)
    )
    return atoms


def test_composition_metadata():
    """Reject mismatched labels, unbalanced ions and stale molalities."""
    atoms = solution(4)
    calc.validate_input(atoms, 4)
    with pytest.raises(ValueError, match="equal Na/Cl"):
        calc.validate_input(atoms, 8)
    atoms.info["molality_mol_per_kg"] = 4.0
    with pytest.raises(ValueError, match="metadata"):
        calc.validate_input(atoms, 4)
    del atoms[-1]
    with pytest.raises(ValueError, match="equal Na/Cl"):
        calc.validate_input(atoms, 4)


@pytest.mark.parametrize("stop, lost", [(0, None), (4, None), (4, "row"), (4, "tail")])
def test_npt_resume(tmp_path, monkeypatch, stop, lost):
    """Match uninterrupted MTK dynamics, including interrupted log writes."""
    monkeypatch.setattr(calc, "LOG_INTERVAL", 2)
    monkeypatch.setattr(calc, "NUM_MD_STEPS", 6)
    full = tmp_path / "full.traj"
    calc.run_npt(solution(4), IdealGas(), full)
    path = tmp_path / "conc-4.traj"
    log = path.with_suffix(".log")
    if stop:
        monkeypatch.setattr(calc, "NUM_MD_STEPS", stop)
    calc.run_npt(solution(4), IdealGas(), path, mock=stop == 0)
    if lost == "row":
        log.write_text("".join(log.read_text().splitlines(keepends=True)[:-1]))
    elif lost == "tail":
        log.write_text(log.read_text()[:-12])
    monkeypatch.setattr(calc, "NUM_MD_STEPS", 6)
    monkeypatch.setattr(analysis, "LOG_INTERVAL", 2)
    monkeypatch.setattr(analysis, "NUM_MD_STEPS", 6)
    calc.run_npt(solution(4), IdealGas(), path)
    with Trajectory(path) as traj, Trajectory(full) as uninterrupted:
        assert [frame.info["md_step"] for frame in traj] == [0, 2, 4, 6]
        for frame, expected in zip(traj, uninterrupted, strict=True):
            np.testing.assert_allclose(frame.positions, expected.positions, atol=1e-12)
            np.testing.assert_allclose(frame.cell, expected.cell, rtol=1e-12)
            np.testing.assert_allclose(
                frame.get_momenta(), expected.get_momenta(), atol=1e-12, rtol=1e-12
            )
    assert np.loadtxt(log)[:, 0].tolist() == [0, 2, 4, 6]
    density, atoms, samples, end = analysis.read_result(
        tmp_path, "conc-4", 4 / (270 * 0.01801528), 0.002, None
    )
    assert np.isfinite(density) and atoms.info["md_step"] == 6
    assert (samples, end) == (2, 0.006)
    saved = (path.read_bytes(), log.read_bytes())
    calc.run_npt(solution(4), IdealGas(), path)
    assert saved == (path.read_bytes(), log.read_bytes())
    log.write_text(log.read_text().splitlines(keepends=True)[0] + "0\n")
    with pytest.raises(ValueError, match="Inconsistent"):
        calc.run_npt(solution(4), IdealGas(), path)
    assert saved[0] == path.read_bytes()


def test_production_grid(tmp_path):
    """Require every 0.1 ps sample and exclude both equilibration and extra steps."""
    log = tmp_path / "conc-4.log"
    rows = [
        f"{i} {i / 1000} 0 298 -1 {200 if 500000 < i <= 1000000 else 100} 100 1\n"
        for i in range(0, 1_000_101, 100)
    ]
    log.write_text(calc.LOG_HEADER + "".join(rows))
    density, count, end = analysis.compute_density(log, 500, 1_000_100)
    assert density == pytest.approx(calc.AU_TO_G_CM3 / 2)
    assert (count, end) == (5000, 1000.1)
    for bad in (
        [rows[-2]],
        rows[:3] + rows[4:-1],
        [rows[1], *rows[1:-1]],
        [rows[0].replace("0.0 ", "0.01 ", 1), *rows[1:-1]],
    ):
        log.write_text(calc.LOG_HEADER + "".join(bad))
        with pytest.raises(ValueError, match="Inconsistent"):
            analysis.compute_density(log, 500)


def test_tagged_production_result(tmp_path, monkeypatch):
    """Use the 1 ns frame even if a tagged run has an extra off-grid endpoint."""
    monkeypatch.setattr(calc, "LOG_INTERVAL", 500_000)
    monkeypatch.setattr(analysis, "LOG_INTERVAL", 500_000)
    folder = tmp_path / "production" / "conc-4"
    folder.mkdir(parents=True)
    atoms = solution(4)
    molality = atoms.info["molality_mol_per_kg"]
    status = {
        "status": "passed",
        "molality_mol_per_kg": molality,
        "completed_steps": 1_000_001,
        "log_interval": 500_000,
        "timestep_fs": 1.0,
    }
    (folder / "status.json").write_text(json.dumps(status))
    with Trajectory(folder / "trajectory.traj", "w") as traj:
        for step in (0, 500_000, 1_000_000, 1_000_001):
            atoms.info["md_step"] = step
            traj.write(atoms)
    log = folder / "md.log"
    log.write_text(
        "# step time_ps walltime_s temperature_K potential_energy_eV "
        "volume_A3 mass_amu density_g_cm3\n"
        "0 0 0 298 -1 100 100 1.66\n"
        "500000 500 1 298 -1 100 100 1.66\n"
        "1000000 1000 2 298 -1 200 100 0.83\n"
        "1000001 1000.001 3 298 -1 400 100 0.42\n"
    )
    original = {p.name: p.read_bytes() for p in folder.iterdir()}
    args = (tmp_path, "conc-4", molality, 500, "production")
    density, frame, count, end = analysis.read_result(*args)
    assert density == pytest.approx((1e24 / units.mol) * 100 / 200)
    assert frame.info["md_step"] == 1_000_000
    assert (count, end) == (1, 1000.001)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == original
    status["completed_steps"] = 500_100
    (folder / "status.json").write_text(json.dumps(status))
    with pytest.raises(ValueError, match="before the required 1 ns"):
        analysis.read_result(*args)
    status["status"] = "failed"
    (folder / "status.json").write_text(json.dumps(status))
    with pytest.raises(ValueError, match="Failed"):
        analysis.read_result(*args)


@pytest.fixture
def mock_reference(tmp_path, monkeypatch):
    """Stage references using the actual mock calculation without downloading data."""
    out = tmp_path / "outputs"
    monkeypatch.setattr(calc, "OUT_PATH", out)
    monkeypatch.setattr(analysis, "CALC_PATH", out)
    inputs = tmp_path / "equilibrated_structures_xyz"
    inputs.mkdir()
    reference = tmp_path / "reference/experimental_densities.csv"
    reference.parent.mkdir()
    rows = [
        "filename,molality_mol_per_kg,temperature_K,pressure_bar,density_g_cm3,source"
    ]
    for pairs in (20, 16, 12, 8, 4, 2):
        atoms = solution(pairs)
        label = f"conc-{pairs}.extxyz"
        write(inputs / label, atoms)
        molality = atoms.info["molality_mol_per_kg"]
        rows.append(f"{label},{molality},298,1.01,{1 + pairs / 100},NIST")
    reference.write_text("\n".join(rows))
    local = SimpleNamespace(config=SimpleNamespace(getoption=lambda key: inputs))
    for pairs in calc.NACL_PAIRS:
        calc.test_nacl_water_density(("mock", MockCalc()), pairs, local)
    return out / "mock" / reference.name


def test_inputs_and_reference(mock_reference):
    """Read the mock outputs in numeric order alongside real model filenames."""
    model_dir = analysis.CALC_PATH / "mace-polar-1-m"
    model_dir.mkdir()
    for suffix in ("traj", "log"):
        (model_dir / f"conc-4.{suffix}").touch()
    with Trajectory(mock_reference.parent / "conc-4.traj") as traj:
        assert len(traj) == 1
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda key: None))
    info, values = analysis.info.__wrapped__(request)
    assert json.loads(json.dumps(info))["n_nacl_pairs"] == [4, 8, 12, 16, 20]
    assert info["n_water"] == [270] * 5
    assert values == pytest.approx([1.04, 1.08, 1.12, 1.16, 1.20])
    with pytest.raises(ValueError, match="molality"):
        analysis.load_reference(mock_reference, ["conc-4"], [4.0])


@pytest.mark.parametrize(
    "fault", ["absent", "missing", "blank", "temperature", "pressure"]
)
def test_bad_reference_skips(mock_reference, fault):
    """Invalid reference data cannot be scored or turned into a NaN reference."""
    text = mock_reference.read_text()
    if fault == "absent":
        mock_reference.unlink()
    elif fault == "missing":
        mock_reference.write_text(
            "\n".join(r for r in text.splitlines() if "conc-12" not in r)
        )
    else:
        changes = {
            "blank": (",1.04,", ",,"),
            "temperature": (",298,", ",293.15,"),
            "pressure": (",1.01,", ",10,"),
        }
        mock_reference.write_text(text.replace(*changes[fault]))
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda key: None))
    with pytest.raises(pytest.skip.Exception, match="Restore the experimental CSV"):
        analysis.info.__wrapped__(request)


def test_complete_mae(monkeypatch):
    """Never score a partial curve or a model excluded by the run log."""
    monkeypatch.setattr(analysis, "MODELS", ["model", "failed"])
    x = [0.8, 1.6, 2.4, 3.2, 4.0]
    curves = {"ref": [x, [1.0] * 5], "model": [x, [1.1] * 5]}
    assert analysis.get_mae.__wrapped__(curves) == {"model": pytest.approx(0.1)}
    curves["model"][1][2] = np.nan
    assert np.isnan(analysis.get_mae.__wrapped__(curves)["model"])


def test_completed_models(tmp_path, monkeypatch):
    """Skip old results from failed reruns and retain gaps in a completed curve."""
    monkeypatch.setattr(analysis, "OUT_PATH", tmp_path / "app")
    monkeypatch.setattr(analysis, "CALC_PATH", tmp_path)
    models = ["mace-polar-1-m", "mace-mp-0a"]
    monkeypatch.setattr(analysis, "MODELS", models)
    for model in models:
        (tmp_path / model).mkdir()
        (tmp_path / model / "conc-4.traj").touch()
    end_run(
        *start_run(tmp_path, models[1], "molecular_dynamics/nacl_water_density"),
        "failed",
    )
    read = Mock(side_effect=[(1.1, solution(4), 5000, 1000), ValueError("gap")])
    monkeypatch.setattr(analysis, "read_result", read)
    info = {"filenames": ["conc-4", "conc-8"], "molality_mol_per_kg": [0.8, 1.6]}
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda key: None))
    with pytest.warns(UserWarning, match="gap"):
        curves = unwrap(analysis.nacl_water_density)((info, [1, 1]), request)
    assert models[1] not in curves
    assert np.isnan(curves[models[0]][1][1])


def test_structure_selection(monkeypatch):
    """Map each curve in saved order and leave the reference without structures."""
    traces = [{"name": name} for name in ("B", "Reference", "A")]
    plot = SimpleNamespace(figure={"data": traces})
    monkeypatch.setattr(app, "read_plot", Mock(return_value=plot))
    monkeypatch.setattr(app, "plot_from_table_column", Mock())
    callback = Mock()
    monkeypatch.setattr(app, "struct_from_multi_scatters", callback)
    labels = [f"conc-{n}" for n in (4, 8, 12, 16, 20)]
    view = SimpleNamespace(info={"filenames": labels}, table_id="test")
    app.NaClWaterDensityApp.register_callbacks(view)
    structures = callback.call_args.kwargs["structs"]
    assert structures[0][1].endswith("/B/conc-8.xyz")
    assert structures[1] == []
    assert structures[2][-1].endswith("/A/conc-20.xyz")
