"""Test NaCl water density inputs, sampling and structure selection."""

from __future__ import annotations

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


def test_npt_resume(tmp_path, monkeypatch):
    """Resume from the saved frame without duplicating steps or replacing results."""
    monkeypatch.setattr(calc, "LOG_INTERVAL", 2)
    monkeypatch.setattr(calc, "NUM_MD_STEPS", 4)
    path = tmp_path / "conc-4.traj"
    calc.run_npt(solution(4), IdealGas(), path)
    monkeypatch.setattr(calc, "NUM_MD_STEPS", 6)
    monkeypatch.setattr(analysis, "LOG_INTERVAL", 2)
    monkeypatch.setattr(analysis, "NUM_MD_STEPS", 6)
    calc.run_npt(solution(4), IdealGas(), path)
    with Trajectory(path) as traj:
        assert [frame.info["md_step"] for frame in traj] == [0, 2, 4, 6]
        assert traj[-1].get_momenta().any()
    log = path.with_suffix(".log")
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


def test_tagged_production_result(tmp_path):
    """Exclude 500 ps, retain an off-interval endpoint and leave raw files untouched."""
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
    assert density == pytest.approx((1e24 / units.mol) * (100 / 200 + 100 / 400) / 2)
    assert frame.info["md_step"] == 1_000_001
    assert (count, end) == (2, 1000.001)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == original
    status["status"] = "failed"
    (folder / "status.json").write_text(json.dumps(status))
    with pytest.raises(ValueError, match="Failed"):
        analysis.read_result(*args)


def test_inputs_and_reference(tmp_path, monkeypatch):
    """Load references once in numeric order, ignoring unrelated concentrations."""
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
    download = Mock(return_value=tmp_path)
    monkeypatch.setattr(analysis, "get_data_dir", download)
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda key: None))
    info, values = analysis.info.__wrapped__(request)
    download.assert_called_once_with()
    assert json.loads(json.dumps(info))["n_nacl_pairs"] == [4, 8, 12, 16, 20]
    assert info["n_water"] == [270] * 5
    assert values == pytest.approx([1.04, 1.08, 1.12, 1.16, 1.20])
    with pytest.raises(ValueError, match="molality"):
        analysis.load_reference(reference, ["conc-4"], [4.0])
    reference.write_text("\n".join(row for row in rows if "conc-12" not in row))
    values = analysis.load_reference(
        reference, info["filenames"], info["molality_mol_per_kg"]
    )
    assert np.isnan(values[2]) and values[3] == pytest.approx(1.16)


def test_complete_mae(monkeypatch):
    """Never score a partial curve, whether the model or reference is missing."""
    monkeypatch.setattr(analysis, "MODELS", ["model"])
    x = [0.8, 1.6, 2.4, 3.2, 4.0]
    curves = {"ref": [x, [1.0] * 5], "model": [x, [1.1] * 5]}
    assert analysis.get_mae.__wrapped__(curves)["model"] == pytest.approx(0.1)
    curves["model"][1][2] = np.nan
    assert np.isnan(analysis.get_mae.__wrapped__(curves)["model"])
    curves["model"][1][2] = 1.1
    curves["ref"][1][2] = np.nan
    assert np.isnan(analysis.get_mae.__wrapped__(curves)["model"])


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
