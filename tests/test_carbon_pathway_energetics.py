"""Test the carbon pathway energy metrics with synthetic cell energies."""

from __future__ import annotations

from inspect import unwrap
import json

from ase import Atoms
from ase.io import write
import pytest

from ml_peg.analysis.carbon.pathway_energetics import analyse_pathway_energetics as pe


@pytest.mark.parametrize(
    ("structure", "shift", "last_step", "step_mae"),
    [
        pytest.param("M17", -0.12, 150.0, 0.0, id="diamond"),
        pytest.param("M119", 0.12, 135.0, 5.0, id="intermediate"),
    ],
)
def test_pathway_metrics(tmp_path, monkeypatch, structure, shift, last_step, step_mae):
    """Count diamond once and use the intermediate as the last step's origin."""
    # Synthetic energies in eV per eight-atom cell.
    reference = {
        "M121": -80.0,
        "TS251": -76.0,
        "M17": -79.2,
        "TS253": -76.8,
        "M119": -77.6,
        "TS133": -76.4,
    }
    data = tmp_path / "pathway_energetics"
    data.mkdir()
    (data / "reference_1280.json").write_text(json.dumps(reference))
    model = tmp_path / "model"
    model.mkdir()

    frames = [Atoms("C8", info={"structure_id": name}) for name in reference]
    write(data / "structures.extxyz", frames)
    for atoms in frames:
        name = atoms.info["structure_id"]
        atoms.info["pred_energy"] = reference[name] + 8.0
        if name == structure:
            atoms.info["pred_energy"] += shift
        write(model / f"{name}.extxyz", atoms)

    monkeypatch.setattr(pe, "download_s3_data", lambda **kwargs: tmp_path)
    monkeypatch.setattr(pe, "completed_models", lambda *_: ["model"])
    monkeypatch.setattr(pe, "CALC_PATH", tmp_path)
    monkeypatch.setattr(pe, "OUT_PATH", tmp_path / "app")

    energies = unwrap(pe.energies)()
    steps = unwrap(pe.steps)(energies)

    assert unwrap(pe.metric_1)(energies)["model"] == pytest.approx(3.0)
    assert steps["ref"] == pytest.approx([500.0, 400.0, 150.0])
    assert steps["model"] == pytest.approx([500.0, 400.0, last_step])
    assert unwrap(pe.metric_2)(steps)["model"] == pytest.approx(step_mae, abs=1e-9)
