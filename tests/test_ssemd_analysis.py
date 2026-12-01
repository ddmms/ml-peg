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


def test_unreadable_mock_preserves_system(tmp_path, monkeypatch):
    """Collect SSEMD and score other trajectories when a mock frame is unreadable."""
    script = (
        Path(calcs.CALCS_ROOT).parents[1]
        / "ml_peg/analysis/electrolytes/SSEMD/analyse_SSEMD.py"
    )
    monkeypatch.setattr(models, "mock_only", True)
    monkeypatch.setattr(models, "run_mock", True)
    monkeypatch.setattr(calcs, "CALCS_ROOT", tmp_path)
    monkeypatch.setattr(app, "APP_ROOT", tmp_path / "app")
    outputs = tmp_path / "electrolytes/SSEMD/outputs"
    for system in ("A_500K", "B_700K"):
        folder = outputs / "mock" / system
        folder.mkdir(parents=True)
        path = folder / f"{system}_mock.traj"
        if system == "A_500K":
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
    with pytest.warns(UserWarning, match="Could not read .*A_500K_mock.traj"):
        spec.loader.exec_module(analysis)
    assert analysis.SYSTEM_NAMES == ["A_500K", "B_700K"]
    assert analysis.INFO["elements"] == [[], ["Li"]]

    monkeypatch.setattr(analysis, "MODELS", ["mock"])
    monkeypatch.setattr(analysis, "N_EQUI_FRAMES", 0)
    reference = {"Li-Li": ([], np.ones(40))}
    monkeypatch.setattr(
        analysis,
        "load_reference_rdfs",
        lambda: dict.fromkeys(analysis.SYSTEM_NAMES, reference),
    )
    with pytest.warns(UserWarning, match="Could not read .*A_500K_mock.traj"):
        scores = inspect.unwrap(analysis.rdf_scores)()["mock"]
    assert np.isnan(scores[0])
    assert np.isfinite(scores[1])
