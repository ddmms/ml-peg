"""Regression tests for interrupted SSEMD trajectories."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
import inspect
import json
from pathlib import Path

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
    for name in ("A", "B", "C"):
        directory = inputs / name / "stoichiometric" / "500K"
        directory.mkdir(parents=True)
        write(directory / "POSCAR", Atoms("Li2", cell=[4] * 3), format="vasp")
    if with_manifest:
        out = tmp_path / "electrolytes/SSEMD/outputs"
        out.mkdir(parents=True)
        (out / "systems.json").write_text(
            json.dumps(calc.system_info(calc.get_systems(inputs)))
        )
        monkeypatch.setattr(
            calc, "ssemd_input_dir", lambda: pytest.fail("unexpected input download")
        )
    else:
        monkeypatch.setattr(calc, "ssemd_input_dir", lambda: inputs)
    monkeypatch.setattr(calcs, "CALCS_ROOT", tmp_path)
    monkeypatch.setattr(app, "APP_ROOT", tmp_path / "app")
    outputs = tmp_path / "electrolytes/SSEMD/outputs"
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
    spec.loader.exec_module(analysis)
    assert analysis.SYSTEM_NAMES == [f"{name}_stoichiometric_500K" for name in "ABC"]
    assert analysis.INFO["elements"] == [["Li"]] * 3

    monkeypatch.setattr(analysis, "MODELS", ["example"])
    monkeypatch.setattr(analysis, "N_EQUI_FRAMES", 0)
    reference = {"Li-Li": ([], np.ones(40))}
    monkeypatch.setattr(
        analysis,
        "load_reference_rdfs",
        lambda: dict.fromkeys(analysis.SYSTEM_NAMES, reference),
    )
    with pytest.warns(
        UserWarning, match="Could not read .*A_stoichiometric_500K_example.traj"
    ):
        scores = inspect.unwrap(analysis.rdf_scores)()["example"]
    assert np.isnan(scores[0])
    assert np.isfinite(scores[1])
    assert np.isnan(scores[2])
