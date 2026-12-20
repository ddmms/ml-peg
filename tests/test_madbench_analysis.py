"""Test the MADBench analysis with synthetic labels and predictions."""

from __future__ import annotations

import json

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
import numpy as np
import pytest
from test_madbench_calc import FakeModel, add_dataset, run

from ml_peg.analysis.madbench.errors import analyse_errors as analysis

STEMS = list(analysis.REFERENCES)


def label(identity, force, bulk, natoms=2, spacing=1.5, cell=6.0):
    """Build a Si frame whose force and stress components all equal force in meV."""
    atoms = Atoms(
        numbers=[14] * natoms,
        positions=[[spacing * index, 0.0, 0.0] for index in range(natoms)],
        cell=np.eye(3) * cell if bulk else None,
        pbc=bulk,
    )
    atoms.info.update({"id": identity, "class": "bulk" if bulk else "molecule"})
    results = {"forces": np.full((natoms, 3), force / 1000)}

    if bulk:
        results["stress"] = np.full(6, force / 1000)

    atoms.calc = SinglePointCalculator(atoms, **results)
    return atoms


def labels():
    """Label four structures, two with another geometry or cell in one reference."""
    return {
        stem: [
            label(1, k, bulk=True),
            label(2, 4 * k, bulk=False, natoms=1),
            label(3, k, bulk=True, spacing=1.7 if stem == "mptrj" else 1.5),
            label(4, k, bulk=True, cell=7.0 if stem == "omat24" else 6.0),
        ]
        for k, stem in enumerate(STEMS)
    }


def test_pooled_scores_on_shared_structures():
    """Errors pool all components, only on structures with six matching labels."""
    frames = {
        stem: {a.info["id"]: a for a in found} for stem, found in labels().items()
    }
    bulk = {"forces": [[0.0, 0.0, 0.0]] * 2, "stress": [0.0] * 6}
    molecule = {"forces": [[0.0, 0.0, 0.0]]}
    zero = {1: bulk, 2: molecule, 4: bulk}
    predictions = {
        "zero": {(stem, i): row for stem in STEMS for i, row in zero.items()},
        "partial": {(stem, 1): bulk for stem in STEMS},
    }
    sample = analysis.score_sample(frames, predictions)
    forces = sample["forces"]

    # 12 components of k and 3 of 4k pool to 1.6k, a mean per structure gives 2k
    assert forces["structures"] == 3
    assert forces["references"]["mad2_r2scan"]["mptrj"]["mae"] == pytest.approx(8)
    assert forces["references"]["mptrj"]["mad2_r2scan"]["count"] == 3
    assert forces["models"]["zero"]["omat24"]["mae"] == pytest.approx(4.8)
    assert forces["models"]["zero"]["omat24"]["max"] == pytest.approx(12)

    # an incomplete model keeps only its count
    assert forces["models"]["partial"]["omat24"] == {"count": 1}

    # the cell of structure 4 differs in OMat24
    stress = sample["stress"]
    assert stress["structures"] == 1
    assert stress["models"]["zero"]["mptrj"]["mae"] == pytest.approx(5)
    assert sample["elements"] == ["Si"]


def test_same_geometry_either_cell():
    """Atoms shifted by vectors of different cells match in both argument orders."""
    small = Atoms(
        "H3", positions=[[1, 0, 0], [13, 0, 0], [5, 0, 0]], cell=[10, 10, 10], pbc=True
    )
    large = Atoms(
        "H3", positions=[[1, 0, 0], [3, 0, 0], [16, 0, 0]], cell=[11, 10, 10], pbc=True
    )

    assert analysis.same_geometry(small, large)
    assert analysis.same_geometry(large, small)


def test_prediction_to_app(tmp_path):
    """Calculation and analysis run end to end."""
    data = tmp_path / "data"
    add_dataset(data, "d", labels())
    run(tmp_path, FakeModel())

    app = tmp_path / "app"
    analysis.write_app_data(data, tmp_path / "out", app, ["fake", "none"])
    content = json.loads((app / "madbench.json").read_text())
    sample = content["samples"]["d"]

    assert content["models"] == ["fake"]
    assert sample["forces"]["models"]["fake"]["omat24"]["mae"] == pytest.approx(4.8)
    assert sample["stress"]["models"]["fake"]["mad2_r2scan"]["mae"] == 1000
    assert json.loads((app / "info.json").read_text()) == {"elements": ["Si"]}
