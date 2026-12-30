"""Regression tests for interrupted SSEMD trajectories."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
import inspect
import json
from pathlib import Path
import pickle

from ase import Atoms
from ase.io import write
import numpy as np
import pytest

from ml_peg import app, calcs, models


@pytest.mark.parametrize("with_manifest", [True, False])
def test_analysis_without_mock(tmp_path, monkeypatch, with_manifest):
    """Use the full reference domain with missing and interrupted model trajectories."""
    script = (
        Path(calcs.CALCS_ROOT).parents[1]
        / "ml_peg/analysis/electrolytes/SSEMD/analyse_SSEMD.py"
    )
    monkeypatch.setattr(models, "mock_only", True)
    monkeypatch.setattr(models, "run_mock", True)
    from ml_peg.calcs.electrolytes.SSEMD import calc_SSEMD as calc

    monkeypatch.setattr(calc, "N_SYSTEMS", 3)
    inputs = tmp_path / "inputs"
    for name in ("A", "B", "Li10GeS2P12"):
        directory = inputs / name / "stoichiometric" / "500K"
        directory.mkdir(parents=True)
        write(directory / "POSCAR", Atoms("Li2", cell=[4] * 3), format="vasp")
    monkeypatch.setattr(
        calc, "ssemd_input_dir", lambda: pytest.fail("unexpected input download")
    )
    monkeypatch.setattr(calcs, "CALCS_ROOT", tmp_path)
    monkeypatch.setattr(app, "APP_ROOT", tmp_path / "app")
    outputs = tmp_path / "electrolytes/SSEMD/outputs"
    outputs.mkdir(parents=True)
    if with_manifest:
        (outputs / "systems.json").write_text(
            json.dumps(calc.system_info(calc.get_systems(inputs)))
        )
    for system in ("A_stoichiometric_500K", "B_stoichiometric_500K"):
        folder = outputs / "example" / system
        folder.mkdir(parents=True)
        path = folder / f"{system}_example.traj"
        if system == "A_stoichiometric_500K":
            path.write_bytes(b"truncated")
        else:
            write(
                path,
                Atoms(
                    "Li2",
                    positions=[[0, 0, 0], [1, 0, 0]],
                    cell=[4] * 3,
                    pbc=True,
                    info={"system": system},
                ),
            )
        path.with_name(f"{path.stem}_status.json").write_text(
            json.dumps({"stable": True})
        )

    spec = spec_from_file_location("ssemd_analysis", script)
    analysis = module_from_spec(spec)
    if not with_manifest:
        with pytest.raises(pytest.skip.Exception, match="systems.json"):
            spec.loader.exec_module(analysis)
        return
    spec.loader.exec_module(analysis)
    names = [f"{name}_stoichiometric_500K" for name in ("A", "B", "Li10GeS2P12")]
    assert analysis.SYSTEM_NAMES == names
    # Files keep the reference dataset's misspelt name, but the app shows the right one.
    info = json.loads((analysis.OUT_PATH / "info.json").read_text())
    assert info["system"] == names[:2] + ["Li10GeP2S12_stoichiometric_500K"]
    assert analysis.INFO["elements"] == [["Li"]] * 3

    monkeypatch.setattr(analysis, "MODELS", ["example"])
    monkeypatch.setattr(analysis, "N_EQUI_FRAMES", 0)
    reference = {"Li-Li": ([], np.ones(40))}
    ref_dir = outputs / "AIMD_ref"
    ref_dir.mkdir()
    for system in analysis.SYSTEM_NAMES[:2]:
        (ref_dir / f"{system}_rdf_aimd.pkl").write_bytes(pickle.dumps(reference))

    # Flat files must not contribute references, stability or RDF scores.
    legacy = "Li10GeS2P12_stoichiometric_500K"
    (outputs / f"{legacy}_rdf_aimd.pkl").write_bytes(b"invalid")
    (outputs / "example" / f"{legacy}_example_status.json").write_text(
        '{"stable": true}'
    )
    assert legacy not in analysis.load_reference_rdfs()
    source = (
        outputs / "example/B_stoichiometric_500K/B_stoichiometric_500K_example.traj"
    )
    (outputs / "example" / f"{legacy}_example.traj").write_bytes(source.read_bytes())
    assert legacy not in analysis.load_status("example")
    assert np.isnan(analysis.stable_percentage(analysis.load_status("example")))
    with pytest.warns(
        UserWarning, match="Could not read .*A_stoichiometric_500K_example.traj"
    ):
        scores = inspect.unwrap(analysis.rdf_scores)()["example"]
    assert np.isnan(scores[0])
    assert np.isfinite(scores[1])
    assert np.isnan(scores[2])
