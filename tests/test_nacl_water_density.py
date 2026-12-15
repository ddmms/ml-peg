"""Test NaCl density calculations and analysis."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import Trajectory, read
import numpy as np
import pytest

from ml_peg.analysis.molecular_dynamics.nacl_water_density import (
    analyse_nacl_water_density as analysis,
)
from ml_peg.calcs.molecular_dynamics.nacl_water_density.calc_nacl_water_density import (
    run_npt,
    validate_input,
)


def test_composition_metadata() -> None:
    """Distinguish ion-pair counts from molality and reject unbalanced salt."""
    atoms = Atoms("H4O2NaCl", positions=np.zeros((8, 3)), cell=[10, 10, 10], pbc=True)
    atoms.info.update(
        n_water=2, n_nacl_pairs=1, molality_mol_per_kg=1 / (2 * 0.01801528)
    )
    metadata = validate_input(atoms)
    assert metadata["n_nacl_pairs"] == 1
    assert metadata["molality_mol_per_kg"] == pytest.approx(27.75421753089599)
    del atoms[-1]
    with pytest.raises(ValueError, match="equal Na/Cl"):
        validate_input(atoms)


def test_stale_composition_metadata() -> None:
    """Reject old inputs whose labels have been confused with molality."""
    atoms = Atoms("H4O2NaCl", positions=np.zeros((8, 3)), cell=[10, 10, 10], pbc=True)
    atoms.info.update(n_water=2, n_nacl_pairs=1, molality_mol_per_kg=1.0)
    with pytest.raises(ValueError, match="metadata"):
        validate_input(atoms)


def test_ten_step_npt(tmp_path: Path) -> None:
    """
    Save exactly ten integration steps and preserve periodic output configurations.

    Parameters
    ----------
    tmp_path
        Temporary calculation directory.
    """
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    out_dir = tmp_path / "smoke"
    assert run_npt(atoms, EMT(), out_dir, steps=10, log_interval=1, seed=12345) == 10
    with Trajectory(str(out_dir / "trajectory.traj")) as trajectory:
        assert len(trajectory) == 11
        assert [frame.info["md_step"] for frame in trajectory] == list(range(11))
        assert trajectory[-1].info["md_time_fs"] == pytest.approx(10.0)
        assert np.isfinite(trajectory[-1].get_forces()).all()
        assert np.isfinite(trajectory[-1].get_stress()).all()
    log = np.loadtxt(out_dir / "md.log")
    assert log.shape == (11, 8)
    assert np.isfinite(log).all()
    final = read(out_dir / "final.extxyz")
    assert final.pbc.all()
    assert final.info["md_step"] == 10
    with pytest.raises(FileExistsError):
        run_npt(atoms, EMT(), out_dir, steps=10, log_interval=1, seed=12345)


def test_final_frame_between_log_intervals(tmp_path: Path) -> None:
    """
    Save the requested endpoint when it falls between regular log intervals.

    Parameters
    ----------
    tmp_path
        Temporary calculation directory.
    """
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    out_dir = tmp_path / "endpoint"
    run_npt(atoms, EMT(), out_dir, steps=3, log_interval=2, seed=12345)
    with Trajectory(str(out_dir / "trajectory.traj")) as trajectory:
        assert [frame.info["md_step"] for frame in trajectory] == [0, 2, 3]


def test_walltime_saves_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Stop at the wall-clock limit and save the actual final step between intervals.

    Parameters
    ----------
    tmp_path
        Temporary calculation directory.
    monkeypatch
        Replace the MD timer with a predictable clock.
    """
    clock = iter(range(20))
    monkeypatch.setattr(
        "ml_peg.calcs.molecular_dynamics.nacl_water_density.calc_nacl_water_density.time.monotonic",
        lambda: next(clock),
    )
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    out_dir = tmp_path / "walltime"
    completed = run_npt(
        atoms, EMT(), out_dir, steps=100, log_interval=2, seed=42, max_walltime_s=4
    )
    assert completed == 3
    with Trajectory(str(out_dir / "trajectory.traj")) as trajectory:
        assert [frame.info["md_step"] for frame in trajectory] == [0, 2, 3]
    assert np.loadtxt(out_dir / "md.log")[:, 0].tolist() == [0, 2, 3]
    final = read(out_dir / "final.extxyz")
    assert final.info["md_step"] == 3
    assert final.info["md_time_fs"] == pytest.approx(3.0)


def test_actual_time_cutoff(tmp_path: Path) -> None:
    """
    Use logged timestamps rather than assuming the liquid example's output interval.

    Parameters
    ----------
    tmp_path
        Temporary log directory.
    """
    log = tmp_path / "md.log"
    log.write_text(
        "# step time_ps walltime_s temperature_K potential_energy_eV "
        "volume_A3 mass_amu density_g_cm3\n"
        "0 0 0 298 -1 100 100 1\n"
        "1 0.001 1 298 -1 200 100 0.5\n"
        "2 0.002 2 298 -1 400 100 0.25\n"
    )
    density, samples, last_time = analysis.compute_density(log, 0.001)
    from ase import units

    assert density == pytest.approx((1e24 / units.mol) * 100 / 400)
    assert samples == 1 and last_time == 0.002
    density, samples, _ = analysis.compute_density(log, 500)
    assert np.isnan(density) and samples == 0


def test_incomplete_results_propagate() -> None:
    """Prevent scoring only the successful subset of concentrations."""
    assert analysis.complete_mae([1, 2], [1.1, 1.8]) == pytest.approx(0.15)
    assert np.isnan(analysis.complete_mae([1, 2], [1.1, np.nan]))
    assert np.isnan(analysis.complete_mae([1, np.nan], [1.1, 1.8]))


def test_blank_reference_template(tmp_path: Path) -> None:
    """
    Keep missing experiments as NaN and validate the concentration basis.

    Parameters
    ----------
    tmp_path
        Temporary reference directory.
    """
    reference = tmp_path / "reference.csv"
    reference.write_text(
        "filename,molality_mol_per_kg,temperature_K,pressure_bar,density_g_cm3,source\n"
        "conc-0.extxyz,0,298,1.01325,,\n"
        "conc-2.extxyz,0.411173593050311,298,1.01325,,\n"
    )
    values = analysis.load_reference(
        reference, ["conc-0", "conc-2"], [0, 0.411173593050311]
    )
    assert np.isnan(values).all()
    with pytest.raises(ValueError, match="molality"):
        analysis.load_reference(reference, ["conc-0", "conc-2"], [0, 2])


def test_provisional_reference(tmp_path: Path) -> None:
    """
    Read provisional values without silently changing their recorded conditions.

    Parameters
    ----------
    tmp_path
        Temporary reference directory.
    """
    reference = tmp_path / "reference.csv"
    reference.write_text(
        "filename,molality_mol_per_kg,temperature_K,pressure_bar,"
        "density_g_cm3,source,provisional\n"
        "conc-0.extxyz,0,298.15,1.01,0.9970474901,NIST,true\n"
    )
    assert analysis.load_reference(reference, ["conc-0"], [0]) == [0.9970474901]


def test_reference_subset_preserves_missing_points(tmp_path: Path) -> None:
    """
    Select the declared benchmark concentrations, retaining missing values as NaN.

    Parameters
    ----------
    tmp_path
        Temporary reference directory.
    """
    reference = tmp_path / "reference.csv"
    reference.write_text(
        "filename,molality_mol_per_kg,temperature_K,pressure_bar,density_g_cm3,source\n"
        "conc-0.extxyz,0,298,1.01325,0.997,NIST\n"
        "conc-4.extxyz,0.822347186100622,298,1.01325,1.03,NIST\n"
        "conc-8.extxyz,1.644694372201244,298,1.01325,1.06,NIST\n"
    )
    values = analysis.load_reference(
        reference,
        ["conc-4", "conc-8", "conc-12"],
        [0.822347186100622, 1.644694372201244, 2.467041558301866],
    )
    assert values[:2] == [1.03, 1.06]
    assert np.isnan(values[2])
    assert np.isnan(analysis.complete_mae(values, [1.1, 1.2, 1.3]))


def test_benchmark_selection_and_metadata_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Select all five required inputs and serialize ASE's NumPy composition metadata.

    Parameters
    ----------
    tmp_path
        Temporary starting-configuration directory.
    monkeypatch
        Provide an offline copy of the downloadable input dataset.
    """
    from ase import Atoms
    from ase.io import write

    for pairs in (0, 4, 8, 12, 16, 20):
        atoms = Atoms(
            "H540O270" + "Na" * pairs + "Cl" * pairs,
            positions=np.zeros((810 + 2 * pairs, 3)),
            cell=[25, 25, 25],
            pbc=True,
        )
        atoms.info.update(
            n_water=np.int64(270),
            n_nacl_pairs=np.int64(pairs),
            molality_mol_per_kg=pairs / (270 * 0.01801528),
        )
        write(tmp_path / f"conc-{pairs}.extxyz", atoms, format="extxyz")
    request = SimpleNamespace(
        config=SimpleNamespace(getoption=lambda key: str(tmp_path))
    )
    metadata = analysis.info.__wrapped__(request)
    assert metadata["filenames"] == [f"conc-{n}" for n in (4, 8, 12, 16, 20)]
    assert metadata["n_water"] == [270] * 5
    assert json.loads(json.dumps(metadata))["n_nacl_pairs"] == [4, 8, 12, 16, 20]
    packaged_inputs = tmp_path / "equilibrated_structures_xyz"
    packaged_inputs.mkdir()
    for path in tmp_path.glob("conc-*.extxyz"):
        path.rename(packaged_inputs / path.name)
    monkeypatch.setattr(analysis, "get_data_dir", lambda: tmp_path)
    request.config.getoption = lambda key: None
    assert analysis.info.__wrapped__(request) == metadata
