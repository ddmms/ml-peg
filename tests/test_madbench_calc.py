"""Test the MADBench calculations with synthetic calculators and datasets."""

from __future__ import annotations

import json
from pathlib import Path

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import write
import numpy as np
import pytest

from ml_peg.calcs.madbench.errors import calc_errors
from ml_peg.models.get_models import load_models


class FakeCalc(Calculator):
    """Calculator that logs its calls, broken for fluorine and oxygen."""

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, calls, **kwargs):
        """Keep the list that logs the number of atoms of each call."""
        super().__init__(**kwargs)
        self.calls = calls

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        """Set an energy from the positions, NaN energy for F and NaN forces for O."""
        super().calculate(atoms, properties, system_changes)
        self.calls.append(len(self.atoms))
        natoms = len(self.atoms)
        energy = float(self.atoms.positions.sum())
        forces = np.zeros((natoms, 3))

        if 9 in self.atoms.numbers:
            energy = np.nan
        if 8 in self.atoms.numbers:
            forces = np.full((natoms, 3), np.nan)

        self.results = {"energy": energy, "forces": forces, "stress": np.ones(6)}


class FakeModel:
    """Registry model that logs the calls of its calculator."""

    def __init__(self):
        """Start the call log."""
        self.calls = []

    def get_calculator(self, precision="high"):
        """Get a new fake calculator."""
        return FakeCalc(self.calls)


def frame(numbers, bulk=False, **info):
    """Build a labelled frame along x."""
    positions = [[1.5 * index, 0.0, 0.0] for index in range(len(numbers))]
    atoms = Atoms(
        numbers=numbers,
        positions=positions,
        cell=np.eye(3) * 6.0 if bulk else None,
        pbc=bulk,
    )
    atoms.info.update({"class": "bulk" if bulk else "molecule", **info})
    return atoms


def add_dataset(root: Path, dataset_id, labels):
    """Write the label files of a dataset and the datasets.json listing it."""
    folder = root / dataset_id
    folder.mkdir(parents=True, exist_ok=True)

    for stem, frames in labels.items():
        write(folder / f"{stem}.xyz", frames, format="extxyz")

    datasets = [{"id": dataset_id, "label": dataset_id}]
    (root / "datasets.json").write_text(json.dumps({"datasets": datasets}))


def run(tmp_path: Path, model):
    """Run the benchmark on the synthetic archive."""
    calc_errors.run_benchmark("fake", model, tmp_path / "data", tmp_path / "out")


def rows(tmp_path: Path, dataset_id):
    """Read the saved predictions of a dataset."""
    path = tmp_path / "out" / "fake" / dataset_id / "predictions.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_reads_state():
    """Only models that read a charge or spin are skipped."""
    expected = {
        "uma-s-1p1-omat": False,
        "aimnet2": True,
        "uma-s-1p2p1-omol": True,
        "orb-v3-consv-omol": True,
    }
    models = load_models(list(expected))

    for name, reads in expected.items():
        assert calc_errors.reads_state(models[name]) == reads

    # a calculator not on the list runs
    assert not calc_errors.reads_state(FakeModel())


def test_shared_inputs(tmp_path):
    """Identical inputs are predicted once."""
    data = tmp_path / "data"
    add_dataset(
        data,
        "matpes",
        {
            "matpes_pbe": [frame([14, 14], bulk=True, id=1), frame([6], id=2)],
            "matpes_r2scan": [frame([14, 14], bulk=True, id=1), frame([6], id=2)],
        },
    )
    model = FakeModel()
    run(tmp_path, model)

    saved = rows(tmp_path, "matpes")
    assert len(saved) == 2
    assert saved[0]["frames"] == [["matpes_r2scan", 1], ["matpes_pbe", 1]]
    assert saved[0]["stress"] == [1.0] * 6
    assert "stress" not in saved[1]
    assert len(model.calls) == 2


def test_failures_keep_successful_properties(tmp_path):
    """Bad values are errors and valid properties are kept."""
    add_dataset(
        tmp_path / "data",
        "mad2",
        {"mad2_r2scan": [frame([9], id=1), frame([8], bulk=True, id=2)]},
    )

    with pytest.warns(UserWarning, match="2 of 2 structures"):
        run(tmp_path, FakeModel())

    nan_energy, bad_forces = rows(tmp_path, "mad2")
    assert "energy is not finite" in nan_energy["error"]
    assert "energy" not in nan_energy
    assert nan_energy["forces"] == [[0.0, 0.0, 0.0]]
    assert "forces is not finite" in bad_forces["forces_error"]
    assert "energy" in bad_forces
    assert bad_forces["stress"] == [1.0] * 6


def test_mock_keeps_labels(tmp_path, monkeypatch):
    """The mock run predicts every input like a model and keeps the labels."""
    cache = tmp_path / "cache"
    add_dataset(cache / "madbench", "d", {"omat24": [frame([6], id=1)]})
    monkeypatch.setattr(calc_errors, "download_s3_data", lambda **kwargs: cache)
    monkeypatch.setattr(calc_errors, "OUT_PATH", tmp_path / "out")

    mock = tmp_path / "out" / "mock"
    mock_model = load_models(run_mock=True, mock_only=True)["mock"]
    calc_errors.test_madbench_predictions(("mock", mock_model))

    assert (mock / "madbench" / "d" / "omat24.xyz").is_file()
    assert (mock / "d" / "predictions.jsonl").is_file()
