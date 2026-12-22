"""Regression checks for water benchmark failure handling and interactions."""

from __future__ import annotations

from pathlib import Path

from ase import Atoms
import numpy as np
import pytest

from ml_peg.analysis.utils import aml_md_analysis as aml
from ml_peg.analysis.utils import md_water_analysis as md
from ml_peg.analysis.utils.dipoles import get_z_dipoles_frames


def test_signed_score_and_comparison_data():
    """Signed cancellation is bounded and comparison data retains the curves."""
    ref = {"dipole": (np.array([0, 1]), np.array([-1.0, 1.0]))}
    pred = {"dipole": (np.array([0, 1]), np.array([1.0, -1.0]))}
    error = aml.compute_all_errors_vacf(ref, pred)["dipole"][2]
    assert aml.error_score_percentage(error) == 0
    zero = {"dipole": (np.array([0, 1]), np.zeros(2))}
    assert aml.compute_all_errors_vacf(zero, zero)["dipole"][2] == 0
    bundle = md.build_bar_data(
        {"m": [0]},
        {"ref": ref, "m": pred},
        ["m"],
        metric_key="dipole",
        metric_label="Dipole",
        ylabel="Dipole",
        xlabel="z",
        errors_fn=aml.compute_all_errors_vacf,
        ref_key=lambda _: "ref",
    )
    point = bundle["models"]["m"]["metrics"]["dipole"][0]
    assert point["data"]["ref"] == [-1.0, 1.0]
    assert point["data"]["pred"] == [1.0, -1.0]
    assert "figure" not in point["data"]


def test_truncate_curves_keeps_lags_up_to_limit():
    """Truncation keeps the limit itself and every curve, in order."""
    lags = np.arange(0.0, 10.0, 2.0)
    curves = {"O": (lags, lags + 1), "H": (list(lags), list(-lags))}
    truncated = md.truncate_curves(curves, 4.0)
    assert list(truncated) == ["O", "H"]
    np.testing.assert_array_equal(truncated["O"][0], [0.0, 2.0, 4.0])
    np.testing.assert_array_equal(truncated["O"][1], [1.0, 3.0, 5.0])
    np.testing.assert_array_equal(truncated["H"][1], [0.0, -2.0, -4.0])


def test_vacf_score_ignores_noise_beyond_max_lag():
    """A model exact up to the maximum lag scores 100 despite a different tail."""
    rng = np.random.default_rng(0)
    signal_lags = np.arange(0.0, md.VACF_MAX_LAG + 1, 2.0)
    signal = np.exp(-signal_lags / 100) * np.cos(signal_lags / 20)

    def with_noise_tail(end: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """
        Build a VACF whose tail beyond the maximum lag is independent noise.

        Parameters
        ----------
        end
            Last lag of the curve, in fs.

        Returns
        -------
        dict[str, tuple[np.ndarray, np.ndarray]]
            Curve for one species.
        """
        tail_lags = np.arange(signal_lags[-1] + 2, end + 1, 2.0)
        noise = rng.normal(scale=0.01, size=tail_lags.size)
        return {
            "O": (
                np.concatenate([signal_lags, tail_lags]),
                np.concatenate([signal, noise]),
            )
        }

    ref, pred = with_noise_tail(100_000.0), with_noise_tail(300_000.0)
    full = aml.compute_all_errors_vacf(ref, pred)["O"][2]
    windowed = aml.compute_all_errors_vacf(
        md.truncate_curves(ref, md.VACF_MAX_LAG),
        md.truncate_curves(pred, md.VACF_MAX_LAG),
    )["O"][2]
    assert aml.error_score_percentage(full) < 80
    assert aml.error_score_percentage(windowed) == pytest.approx(100)


def test_periodic_water_neighbours():
    """Neighbour lists recover O-H bonds across the periodic boundary."""
    atoms = Atoms(
        "OH2",
        positions=[[0.1, 0, 1], [3.2, 0, 1], [0.1, 0.9, 1]],
        cell=[4, 4, 4],
        pbc=True,
    )
    totals, points = get_z_dipoles_frames([atoms], surface_idx_1=0, surface_idx_2=1)
    assert len(points) == 1
    assert np.all(np.isfinite(totals))


def test_density_profile_accepts_validated_frames():
    """The density computation accepts the trajectory returned by validation."""
    from ml_peg.analysis.surfaces.copper_water_interface.density_profile import (
        compute_density_profiles,
    )

    atoms = Atoms("CuOH", positions=[[0, 0, 0], [0, 0, 1], [0, 0, 2]])
    profiles = compute_density_profiles([atoms], surface_idx_1=0, surface_idx_2=1)
    assert profiles["O"][1].sum() == pytest.approx(1)
    assert profiles["H"][1].sum() == pytest.approx(1)


@pytest.mark.parametrize("metric", ["rdf", "vdos", "vacf", "density"])
def test_cell_to_bar_preserves_click_payload(tmp_path, metric):
    """Correct hover labels without changing scores or comparison click payloads."""
    import json

    from ml_peg.analysis.utils.decorators import cell_to_bar

    path = tmp_path / "bar.json"
    payload = {"figure": {"data": []}, "reference": [1, 2]}

    @cell_to_bar(filename=path, x_label="Species", y_label="Score")
    def build():
        return {
            "models": {
                "model": {
                    "metrics": {
                        metric: [{"label": "O-H", "value": 87.5, "data": payload}]
                    }
                }
            }
        }

    build()
    result = json.loads(path.read_text())
    trace = result["models"]["model"]["figures"][metric]["data"][0]
    assert trace["x"] == ["O-H"]
    assert trace["y"] == [87.5]
    assert trace["customdata"] == [["O-H", payload]]
    assert trace["hovertemplate"] == "<b>Label: </b>%{x}<br><b>Score: </b>%{y}<br>"


def test_water_slab_dipole_normalisation():
    """Keep the slab benchmark's charge, sign and area normalisation unchanged."""
    from ml_peg.analysis.utils.dipoles import get_z_dipoles

    atoms = Atoms(
        "OH2",
        positions=[[1, 1, 5], [1.8, 1, 5.5], [1, 1.8, 5.5]],
        cell=[4, 5, 12],
        pbc=True,
    )
    translated = atoms.copy()
    translated.translate([0, 0, 3])
    np.testing.assert_allclose(
        get_z_dipoles([atoms, translated], q=0.6), [0.015, 0.015]
    )


def test_molecular_dipole_profile_with_periodic_bond():
    """Check signed bond vectors, area and surface-relative oxygen height."""
    atoms = Atoms(
        "CuOH2",
        positions=[[2, 2, 2], [0.1, 1, 5], [7.2, 1, 5.2], [0.1, 1.8, 5.5]],
        cell=[8, 8, 12],
        pbc=True,
    )
    total, profile = get_z_dipoles_frames(
        [atoms], q=0.6, surface_idx_1=0, surface_idx_2=1
    )
    expected = 0.3 * (0.2 + 0.5) / 64
    np.testing.assert_allclose(total, [expected])
    np.testing.assert_allclose(profile, [[3, expected]])


@pytest.mark.parametrize(
    "module_name",
    [
        "ml_peg.app.aqueous_solutions.bulk_water.app_bulk_water",
        "ml_peg.app.aqueous_solutions.ice_ih.app_ice_ih",
        "ml_peg.app.surfaces.copper_water_interface.app_copper_water_interface",
        "ml_peg.app.surfaces.metal_water_interfaces.app_metal_water_interfaces",
    ],
)
def test_restored_comparison_renderers(module_name):
    """Each restored callback renders the curve payload without a shared helper."""
    from importlib import import_module

    module = import_module(module_name)
    data = {
        "x_values": [0, 1],
        "ref": [1, 2],
        "pred": [1, 1.5],
        "error": [0, 0.5],
        "xlabel": "Distance (nm)",
        "ylabel": "g(r)",
    }
    result = module.render_subplot_component(
        {"points": [{"customdata": ["O-H", data]}]}
    )
    assert result.children[1].src.startswith("data:image/png;base64,")


@pytest.mark.parametrize(
    ("module_name", "benchmark", "system"),
    [
        ("aqueous_solutions.bulk_water.calc_bulk_water", "bulk_water", ()),
        ("aqueous_solutions.ice_ih.calc_ice_ih", "ice_ih", ()),
        (
            "surfaces.copper_water_interface.calc_copper_water_interface",
            "copper_water_interface",
            (),
        ),
    ],
)
def test_failed_md_then_successful_retry(
    module_name, benchmark, system, tmp_path, monkeypatch
):
    """Keep the failure marker during each attempt and clear it after success."""
    from importlib import import_module
    from unittest.mock import Mock

    calc = import_module(f"ml_peg.calcs.{module_name}")
    marker = tmp_path.joinpath(*system, "model", "md-failed")
    atoms = Atoms(
        "CuOH", cell=[10, 10, 10], info={"fix_indices": [0], "ref_h_mass": 2.0}
    )
    monkeypatch.setattr(calc, "OUT_PATH", tmp_path)
    monkeypatch.setattr(calc, "download_s3_data", lambda **kwargs: tmp_path)
    monkeypatch.setattr(calc, "stage_reference_data", lambda *args, **kwargs: None)
    monkeypatch.setattr(calc, "read", lambda path: atoms.copy())
    dynamics = Mock(struct=atoms)
    monkeypatch.setattr(calc, "NVT", lambda **kwargs: dynamics)
    outcomes = iter([RuntimeError("interrupted MD"), None])

    def run():
        assert marker.exists()
        if error := next(outcomes):
            raise error

    dynamics.run.side_effect = run
    calculate = getattr(calc, f"test_{benchmark}")
    mlip = ("model", Mock())
    with pytest.warns(UserWarning, match="interrupted MD"):
        calculate(mlip, *system)
    assert marker.exists()
    calculate(mlip, *system)
    assert not marker.exists()


def test_metal_water_failed_md_raises_then_retries(tmp_path, monkeypatch):
    """Failed MD raises and keeps its marker; setup errors and the mock leave none."""
    from unittest.mock import Mock

    from ml_peg.calcs.surfaces.metal_water_interfaces import (
        calc_metal_water_interfaces as calc,
    )

    atoms = Atoms("CuOH", cell=[10, 10, 10], info={"fix_indices": [0]})
    staged = Mock()
    monkeypatch.setattr(calc, "OUT_PATH", tmp_path)
    monkeypatch.setattr(calc, "download_s3_data", lambda **kwargs: tmp_path)
    monkeypatch.setattr(calc, "stage_reference_data", staged)
    monkeypatch.setattr(calc, "read", lambda path: atoms.copy())
    dynamics = Mock(struct=atoms)
    dynamics.run.side_effect = [RuntimeError("interrupted MD"), None]
    monkeypatch.setattr(calc, "NVT", lambda **kwargs: dynamics)

    marker = tmp_path / "Pt111" / "model" / "md-failed"
    with pytest.raises(RuntimeError, match="interrupted MD"):
        calc.test_metal_water_interfaces(("model", Mock()), "Pt111")
    assert marker.exists()
    calc.test_metal_water_interfaces(("model", Mock()), "Pt111")
    assert not marker.exists()

    broken = Mock()
    broken.get_calculator.side_effect = ValueError("no weights")
    # A marker left by an earlier failed MD must not survive a setup error
    (tmp_path / "Pt111" / "broken").mkdir()
    (tmp_path / "Pt111" / "broken" / "md-failed").touch()
    with pytest.raises(ValueError, match="no weights"):
        calc.test_metal_water_interfaces(("broken", broken), "Pt111")
    assert not (tmp_path / "Pt111" / "broken" / "md-failed").exists()

    calc.test_metal_water_interfaces(("mock", Mock()), "Pt111")
    staged.assert_called_once()
    assert dynamics.run.call_count == 2

    # Setup failing after the calculator, before MD starts, leaves no marker either
    monkeypatch.setattr(calc, "NVT", Mock(side_effect=OSError("bad restart")))
    with pytest.raises(OSError, match="bad restart"):
        calc.test_metal_water_interfaces(("late", Mock()), "Pt111")
    assert not (tmp_path / "Pt111" / "late" / "md-failed").exists()


@pytest.mark.parametrize("bad", ["nan", "escaped"])
def test_metal_water_unphysical_md_raises(bad, tmp_path, monkeypatch):
    """MD ending with non-finite or escaped atoms raises and keeps its marker."""
    from unittest.mock import Mock

    from ml_peg.calcs.surfaces.metal_water_interfaces import (
        calc_metal_water_interfaces as calc,
    )

    atoms = Atoms("CuOH", cell=[10, 10, 10], info={"fix_indices": [0]})
    final = atoms.copy()
    final.positions[2, 2] = np.nan if bad == "nan" else 25.0
    monkeypatch.setattr(calc, "OUT_PATH", tmp_path)
    monkeypatch.setattr(calc, "download_s3_data", lambda **kwargs: tmp_path)
    monkeypatch.setattr(calc, "read", lambda path: atoms.copy())
    monkeypatch.setattr(calc, "NVT", lambda **kwargs: Mock(struct=final))
    with pytest.raises(RuntimeError, match="non-finite positions or atoms left"):
        calc.test_metal_water_interfaces(("model", Mock()), "Pt111")
    assert (tmp_path / "Pt111" / "model" / "md-failed").exists()


def test_staging_failure_keeps_existing_reference(tmp_path, monkeypatch):
    """A failed copy leaves the staged reference unchanged and no temporary file."""
    from ml_peg.calcs.utils import water_md

    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "ref.pkl").write_bytes(b"new")
    (destination / "ref.pkl").write_bytes(b"old")

    def broken_copy(src, dst):
        Path(dst).write_bytes(b"ne")
        raise OSError("disk full")

    monkeypatch.setattr(water_md.shutil, "copy", broken_copy)
    with pytest.raises(OSError, match="disk full"):
        water_md.stage_reference_data(source, destination, ["ref.pkl"])
    assert [path.name for path in destination.iterdir()] == ["ref.pkl"]
    assert (destination / "ref.pkl").read_bytes() == b"old"


def test_metal_water_run_statuses(tmp_path, monkeypatch):
    """Only logged, complete runs are stable; failures before MD are not scored."""
    from ml_peg.analysis.surfaces.metal_water_interfaces import (
        analyse_metal_water_interfaces as analysis,
    )

    states = {
        "ok": {"A": "completed", "B": "missing"},
        "dup": {"A": "completed", "B": "completed"},
        "trunc": {"A": "completed", "B": "completed"},
        "corrupt": {"A": "completed", "B": "completed"},
        "boom": {"A": "completed", "B": "failed"},
        "nocalc": {"A": "completed", "B": "failed"},
        "running": {"A": "completed", "B": "incomplete"},
        "legacy": {"A": "completed", "B": "missing"},
        "mixed": {"A": "failed", "B": "stale"},
    }
    monkeypatch.setattr(analysis, "MODELS", list(states))
    monkeypatch.setattr(analysis, "CALC_PATH", tmp_path)
    monkeypatch.setattr(analysis, "PRODUCTION_STEPS", [0, 10, 20])
    monkeypatch.setattr(analysis, "case_states", lambda model: states[model])

    def write(system, model, steps, failed=False):
        model_dir = tmp_path / system / model
        model_dir.mkdir(parents=True)
        frames = "".join(f"1\n step={step}\nH 0 0 0\n" for step in steps)
        (model_dir / "md-traj.extxyz").write_text(frames)
        if failed:
            (model_dir / "md-failed").touch()

    for model in states:
        write("A", model, [0, 10, 20], failed=model == "mixed")
    write("B", "ok", [0, 10, 20])
    write("B", "dup", [0, 10, 0])
    write("B", "trunc", [0, 10, 20])
    with (tmp_path / "B" / "trunc" / "md-traj.extxyz").open("rb+") as traj:
        traj.truncate(traj.seek(0, 2) - len(b"H 0 0 0\n"))
    write("B", "corrupt", [0, 10, 20])
    corrupt = tmp_path / "B" / "corrupt" / "md-traj.extxyz"
    corrupt.write_text(corrupt.read_text().replace("H 0 0 0", "H 0 0- 0", 1))
    write("B", "boom", [0, 10], failed=True)
    write("B", "running", [0], failed=True)
    write("B", "legacy", [0], failed=True)
    write("B", "mixed", [0, 10, 20])

    with pytest.warns(UserWarning, match="boom on B failed"):
        statuses = analysis.run_statuses()
    assert {model: status["B"] for model, status in statuses.items()} == {
        "ok": "stable",
        "dup": "unavailable",
        "trunc": "unavailable",
        "corrupt": "unavailable",
        "boom": "unstable",
        "nocalc": "unavailable",
        "running": "unavailable",
        "legacy": "unavailable",
        "mixed": "unavailable",
    }
    assert statuses["mixed"]["A"] == "unstable"
    assert analysis.stable_runs(statuses) == {
        "ok": 100.0,
        "dup": None,
        "trunc": None,
        "corrupt": None,
        "boom": 50.0,
        "nocalc": None,
        "running": None,
        "legacy": None,
        "mixed": None,
    }
    curve = {"O": (np.arange(3.0), np.ones(3))}
    merged = analysis.merge_systems(
        {
            "A": {"ref": curve, "ok": curve, "boom": curve, "dup": curve},
            "B": {"ref": curve, "ok": curve, "boom": md.FAILED, "dup": None},
        }
    )
    assert set(merged["ok"]) == {"A O", "B O"}
    assert merged["boom"] == md.FAILED
    assert merged["dup"] is None


def test_metal_water_case_states_read_system_from_log(monkeypatch):
    """Each logged case is matched to its surface through its parameters."""
    from ml_peg.analysis.surfaces.metal_water_interfaces import (
        analyse_metal_water_interfaces as analysis,
    )

    cases = {
        "a": {"params": {"system": "Pt111"}, "status": "completed"},
        "b": {"params": {"system": "Rh111"}, "status": "failed"},
        "c": {"params": {}, "status": "completed"},
    }
    monkeypatch.setattr(analysis, "read_cases", lambda path, model: cases)
    monkeypatch.setattr(analysis, "case_state", lambda run: run["status"])
    states = analysis.case_states("model")
    assert states["Pt111"] == "completed"
    assert states["Rh111"] == "failed"
    assert states["Ag111"] == "missing"


def test_metal_water_references_checked_before_loading(tmp_path, monkeypatch):
    """References need a completed mock run, every file, and the published hashes."""
    from ml_peg.analysis.surfaces.metal_water_interfaces import (
        analyse_metal_water_interfaces as analysis,
    )

    state = {"Pt111": "incomplete"}
    monkeypatch.setattr(analysis, "CALC_PATH", tmp_path)
    monkeypatch.setattr(analysis, "case_states", lambda model: state)
    with pytest.raises(pytest.skip.Exception, match="mock calculation for Pt111"):
        analysis.require_references("Pt111")
    state["Pt111"] = "completed"
    with pytest.raises(pytest.skip.Exception, match="init.xyz is missing"):
        analysis.require_references("Pt111")
    for name in analysis.REFERENCE_FILES:
        (tmp_path / "Pt111" / "mock").mkdir(parents=True, exist_ok=True)
        (tmp_path / "Pt111" / "mock" / name).write_bytes(b"not the published file")
    with pytest.raises(ValueError, match="does not match the published reference"):
        analysis.require_references("Pt111")


@pytest.mark.parametrize(
    "corrupt",
    ["init.xyz", "init.pdb", "rdf_reference.pkl", "density_profile_reference.pkl"],
)
def test_metal_water_each_reference_hash_is_checked(tmp_path, monkeypatch, corrupt):
    """Corrupting any one reference file, the others valid, is caught by name."""
    import hashlib

    from ml_peg.analysis.surfaces.metal_water_interfaces import (
        analyse_metal_water_interfaces as analysis,
    )

    monkeypatch.setattr(analysis, "CALC_PATH", tmp_path)
    monkeypatch.setattr(analysis, "case_states", lambda model: {"Pt111": "completed"})
    mock = tmp_path / "Pt111" / "mock"
    mock.mkdir(parents=True)
    hashes = {}
    for name in analysis.REFERENCE_FILES:
        (mock / name).write_bytes(name.encode())
        hashes[f"Pt111/{name}"] = hashlib.sha256(name.encode()).hexdigest()[:32]
    monkeypatch.setattr(analysis, "REFERENCE_SHA256", hashes)
    analysis.require_references("Pt111")
    (mock / corrupt).write_bytes(b"changed")
    with pytest.raises(ValueError, match=corrupt):
        analysis.require_references("Pt111")


def test_staged_references_cover_what_the_analyses_read(tmp_path):
    """The calc stages every reference file the analyses open."""
    from ml_peg.calcs.surfaces.copper_water_interface.calc_copper_water_interface import (  # noqa: E501
        DIPOLE_REFERENCE_FILES,
    )
    from ml_peg.calcs.utils.water_md import REFERENCE_FILES, stage_reference_data

    # Files opened by md_water_analysis, analyse_copper_water_interface and
    # density_profile. Keep in step with those modules.
    read_by_analyses = {
        "init.xyz",
        "init.pdb",
        "rdf_reference.pkl",
        "vdos_reference.pkl",
        "vacf_reference.pkl",
        "ref_dipole_data.npy",
        "dipole_profile_reference.pkl",
        "density_profile_reference.pkl",
    }
    staged = set(REFERENCE_FILES) | set(DIPOLE_REFERENCE_FILES)
    assert read_by_analyses <= staged

    source = tmp_path / "input"
    source.mkdir()
    for name in staged:
        (source / name).write_text(name)
    destination = tmp_path / "outputs" / "references"
    stage_reference_data(source, destination, staged)
    assert {path.name for path in destination.iterdir()} == staged
    # Re-running for the next model must not fail.
    stage_reference_data(source, destination, staged)


def test_analysis_skips_without_staged_references(tmp_path):
    """Analysis skips rather than raising when no calculation has run."""
    from ml_peg.analysis.utils.md_water_analysis import require_reference_data

    with pytest.raises(pytest.skip.Exception):
        require_reference_data(tmp_path / "missing")
    (tmp_path / "present").mkdir()
    require_reference_data(tmp_path / "present")


def test_corrupt_and_valid_production_frames(tmp_path):
    """A malformed frame is skipped and the next model is readable."""
    from ase.io import write

    from ml_peg.analysis.surfaces.copper_water_interface.density_profile import (
        read_production_frames,
    )

    bad, good = tmp_path / "bad", tmp_path / "good"
    bad.mkdir()
    good.mkdir()
    (bad / "md-traj.extxyz").write_text("2\n\nO 0 0 0\n")
    write(good / "md-traj.extxyz", Atoms("OH2"))
    with pytest.warns(UserWarning, match="Unable to read"):
        assert not read_production_frames(bad, 1)
    assert len(read_production_frames(good, 1)) == 1
    assert not read_production_frames(good, 2)


def test_incremental_bar_preserves_other_model(tmp_path, monkeypatch):
    """Update one model's bar while keeping another model's saved figure."""
    import json

    from ml_peg.analysis.utils import decorators

    filename = tmp_path / "bars.json"
    monkeypatch.setattr(decorators.analysis, "update_results", True)
    monkeypatch.setattr(decorators, "get_model_names", lambda: ["a", "b"])
    selected = "a"
    monkeypatch.setattr(decorators, "get_updated_models", lambda: {selected})

    @decorators.cell_to_bar(filename=filename)
    def build(score):
        point = {"label": "O-H", "value": score, "data": {}}
        return {"models": {selected: {"metrics": {"rdf": [point]}}}}

    build(10)
    selected = "b"
    saved_b = build(20)["models"]["b"]
    selected = "a"
    build(30)
    saved = json.loads(filename.read_text())["models"]
    assert saved["b"] == saved_b
    assert saved["a"]["figures"]["rdf"]["data"][0]["y"] == [30]


@pytest.mark.parametrize(("stop_step", "damage"), [(6, False), (14, False), (14, True)])
def test_resume_water_md_across_walltime(tmp_path, stop_step, damage):
    """Resume before or after equilibration with continuous production sampling."""
    from ase.calculators.emt import EMT
    from ase.io import read
    from janus_core.calculations.md import NVT

    from ml_peg.calcs.utils.water_md import water_md_restart

    def dynamics(directory, target):
        directory.mkdir(exist_ok=True)
        atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10] * 3)
        atoms.calc = EMT()
        return NVT(
            **water_md_restart(atoms, directory, 8, target),
            steps=target,
            temp=330,
            timestep=0.5,
            stats_every=1,
            traj_every=2,
            restart_every=4,
            file_prefix=directory / "md",
            track_carbon=False,
        )

    complete, resumed = tmp_path / "complete", tmp_path / "resumed"
    dynamics(complete, 20).run()
    dynamics(resumed, stop_step).run()
    # Also exercise recovery from a partially written next frame.
    if stop_step >= 8:
        with (resumed / "md-traj.extxyz").open("a") as stream:
            stream.write("2\n")
    if damage:
        broken = resumed / "md-res-12.extxyz"
        broken.write_bytes(broken.read_bytes()[:200])
        with pytest.warns(UserWarning, match="Skipping unreadable checkpoint"):
            replay = dynamics(resumed, stop_step)
        assert replay.offset == 8
        replay.run()
        assert read(broken).info["step"] == 12

    restart = dynamics(resumed, 20)
    assert restart.offset == stop_step - 2
    checkpoint = read(resumed / f"md-res-{restart.offset}.extxyz")
    np.testing.assert_allclose(restart.struct.get_momenta(), checkpoint.get_momenta())
    restart.run()

    def saved_steps(directory):
        return [frame.info["step"] for frame in read(directory / "md-traj.extxyz", ":")]

    assert saved_steps(resumed) == saved_steps(complete) == list(range(8, 21, 2))
    assert np.loadtxt(resumed / "md-stats.dat")[:, 0].tolist() == list(range(21))


def test_restart_quarantines_checkpoint_truncated_mid_frame(tmp_path):
    """A checkpoint cut mid-frame falls back instead of aborting the run."""
    from ase.calculators.emt import EMT
    from ase.io import read
    from ase.io.extxyz import XYZError
    from janus_core.calculations.md import NVT

    from ml_peg.calcs.utils.water_md import water_md_restart

    def dynamics(directory, target):
        directory.mkdir(exist_ok=True)
        atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10] * 3)
        atoms.calc = EMT()
        return NVT(
            **water_md_restart(atoms, directory, 8, target),
            steps=target,
            temp=330,
            timestep=0.5,
            stats_every=1,
            traj_every=2,
            restart_every=4,
            file_prefix=directory / "md",
            track_carbon=False,
        )

    directory = tmp_path / "resumed"
    dynamics(directory, 14).run()

    # Drop the final atom record, as a job killed part way through a write would.
    broken = directory / "md-res-12.extxyz"
    lines = broken.read_text().splitlines(keepends=True)
    broken.write_text("".join(lines[:-1]))

    # ase reports this as XYZError, which is an OSError subclass.
    with pytest.raises(XYZError):
        read(broken)

    with pytest.warns(UserWarning, match="Skipping unreadable checkpoint"):
        replay = dynamics(directory, 14)
    assert replay.offset == 8


def test_dipole_extraction_failure_is_per_model(tmp_path):
    """A model can fail dipole extraction even when its trajectory is readable."""
    import pickle
    from runpy import run_module

    from ase.io import write

    from ml_peg.calcs.utils.water_md import VERSION_FILE

    # Reference data as the calc stages it, rather than downloaded by the analysis.
    data = tmp_path / "references"
    data.mkdir()
    np.save(data / "ref_dipole_data.npy", [0.0])
    (data / "dipole_profile_reference.pkl").write_bytes(pickle.dumps({}))
    module = run_module(
        "ml_peg.analysis.surfaces.copper_water_interface.analyse_copper_water_interface"
    )
    # No cell, so "bad" fails on the zero surface area rather than missing water.
    slab = Atoms("Cu120", positions=np.indices((6, 5, 4)).reshape(3, -1).T * 3)
    water = Atoms("OH2", positions=[[1, 1, 13], [1.8, 1, 13.4], [1, 1.8, 13.4]])
    good = slab + water
    good.set_cell([20, 20, 30])
    for model, atoms in (("bad", slab), ("good", good)):
        (tmp_path / model).mkdir()
        write(tmp_path / model / "md-traj.extxyz", atoms)
        (tmp_path / model / VERSION_FILE).write_text(str(module["CALC_VERSION"]))

    stdev = module["stdev_dipole_z_deviation"].__wrapped__
    profile = module["created_dipole_profile"].__wrapped__
    stdev.__globals__.update(
        MODELS=["bad", "good"],
        CALC_PATH=tmp_path,
        DATA_PATH=data,
        REF_DIPOLE_PATH=data / "ref_dipole_data.npy",
        RUN_STEPS=1,
        TRAJ_EVERY=1,
    )
    with pytest.warns(UserWarning, match="z-dipoles for bad"):
        result = stdev()
    assert np.isnan(result["stdev_dipole_z_deviation"]["bad"])
    assert result["stdev_dipole_z_deviation"]["good"] == 0.0
    assert set(result["raw_dipoles"]) == {"ref", "good"}
    assert np.isfinite(result["raw_dipoles"]["good"]).all()
    with pytest.warns(UserWarning, match="dipole profile for bad"):
        profiles = profile()
    assert profiles["bad"] is md.FAILED
    z, integrated = profiles["good"]["dipole"]
    assert len(z) == len(integrated) > 0
    assert np.isfinite(integrated).all()


def _interrupted_md(directory):
    """Write the MD files an interrupted run leaves behind."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("md-res-12.extxyz", "md-stats.dat", "md-traj.extxyz", "md-failed"):
        (directory / name).write_text(name)


@pytest.mark.parametrize("recorded", [None, 1])
def test_restart_sets_aside_other_protocol(tmp_path, recorded):
    """A run never resumes another version's checkpoint, and keeps its files."""
    from ml_peg.calcs.utils.water_md import VERSION_FILE, water_md_restart

    _interrupted_md(tmp_path)
    if recorded is not None:
        (tmp_path / VERSION_FILE).write_text(str(recorded))
    with pytest.warns(UserWarning, match="Moved MD outputs of protocol v1"):
        arguments = water_md_restart(Atoms("Cu"), tmp_path, 8, 20, calc_version=2)

    assert "restart" not in arguments
    assert arguments["traj_start"] == 8
    # The marker of the attempt in progress stays where the calculation put it
    assert {path.name for path in tmp_path.glob("md-*")} == {"md-failed", VERSION_FILE}
    assert (tmp_path / VERSION_FILE).read_text().strip() == "2"
    archived = tmp_path / "outdated-v1-1"
    assert (archived / "md-traj.extxyz").read_text() == "md-traj.extxyz"
    assert (archived / "md-res-12.extxyz").is_file()


def test_restart_resumes_same_protocol(tmp_path):
    """An interrupted run of the same version still resumes from its checkpoint."""
    from ase.calculators.emt import EMT
    from janus_core.calculations.md import NVT

    from ml_peg.calcs.utils.water_md import water_md_restart

    def dynamics(target):
        atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10] * 3)
        atoms.calc = EMT()
        return NVT(
            **water_md_restart(atoms, tmp_path, 8, target, calc_version=2),
            steps=target,
            temp=330,
            timestep=0.5,
            stats_every=1,
            traj_every=2,
            restart_every=4,
            file_prefix=tmp_path / "md",
            track_carbon=False,
        )

    dynamics(14).run()
    assert dynamics(20).offset == 12
    assert not list(tmp_path.glob("outdated-*"))


@pytest.mark.parametrize("recorded", [None, 1, 2])
def test_outdated_trajectory_is_not_scored(tmp_path, monkeypatch, recorded):
    """Only trajectories of the current protocol version reach the curves."""
    import pickle

    from ml_peg.analysis.surfaces.copper_water_interface import density_profile
    from ml_peg.calcs.utils.water_md import VERSION_FILE

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "md-traj.extxyz").touch()
    if recorded is not None:
        (model_dir / VERSION_FILE).write_text(str(recorded))
    for name in ("rdf", "vdos", "vacf"):
        (tmp_path / f"{name}_reference.pkl").write_bytes(pickle.dumps({}))

    monkeypatch.setattr(md, "require_reference_data", lambda path: None)
    monkeypatch.setattr(md, "_load_positions", lambda *args: [0])
    monkeypatch.setattr(md, "_load_velocities", lambda *args: [0])
    curves = {"O-O": (np.arange(2.0), np.ones(2))}
    for name in ("rdfs", "vdos", "vacfs"):
        monkeypatch.setattr(aml, f"compute_all_{name}", lambda *args: dict(curves))
    monkeypatch.setattr(density_profile, "read", lambda *args: [Atoms("O")])

    def analyse():
        results = [
            create(
                ["model"],
                tmp_path,
                tmp_path,
                tmp_path / "curves",
                expected_frames=1,
                calc_version=2,
            )["model"]
            for create in (md.create_rdfs, md.create_vdos, md.create_vacf)
        ]
        return results, density_profile.read_production_frames(model_dir, 1, 2)

    if recorded == 2:
        results, frames = analyse()
        assert all(list(result) == ["O-O"] for result in results)
        assert len(frames) == 1
    else:
        with pytest.warns(UserWarning, match="model must be rerun: .* v1, not v2"):
            results, frames = analyse()
        assert results == [md.FAILED] * 3
        assert frames == []
