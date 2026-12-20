"""Test the MADBench calculations with synthetic calculators and datasets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read, write
import numpy as np
import pytest

from ml_peg.calcs.madbench.errors import calc_errors
from ml_peg.calcs.madbench.errors.inputs import structure_key
from ml_peg.models.get_models import load_models

CLASSES = ["bulk", "surface", "2D", "cluster", "molecule"]


class FakeCalc(Calculator):
    """Calculator with an energy set by the geometry."""

    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, calls: list[int], **kwargs: Any) -> None:
        """
        Set up the calculator.

        Parameters
        ----------
        calls
            List the number of atoms of each calculation is appended to.
        **kwargs
            Passed to the ASE calculator.
        """
        super().__init__(**kwargs)
        self.calls = calls

    def calculate(
        self, atoms=None, properties=None, system_changes=all_changes
    ) -> None:
        """
        Calculate fake properties, broken for fluorine and oxygen.

        Parameters
        ----------
        atoms
            Structure.
        properties
            Requested properties.
        system_changes
            Changes since the last calculation.
        """
        super().calculate(atoms, properties, system_changes)
        self.calls.append(len(self.atoms))
        natoms = len(self.atoms)
        energy = float(self.atoms.positions.sum())
        forces = np.zeros((natoms, 3))

        if 9 in self.atoms.numbers:
            energy = np.nan
        if 8 in self.atoms.numbers:
            forces = np.zeros((natoms, 2))

        self.results = {"energy": energy, "forces": forces, "stress": np.ones(6)}


class FakeModel:
    """Model of the registry with a lazily created fake calculator."""

    def __init__(self, class_name: str = "fake", **kwargs: Any) -> None:
        """
        Set up the model.

        Parameters
        ----------
        class_name
            Registry class name.
        **kwargs
            Model keyword arguments.
        """
        self.class_name = class_name
        self.kwargs = kwargs
        self.loads = 0
        self.calls: list[int] = []

    def get_calculator(self, precision: str = "high") -> FakeCalc:
        """
        Get a new fake calculator.

        Parameters
        ----------
        precision
            Precision of the calculator.

        Returns
        -------
        FakeCalc
            Calculator logging its calls to the model.
        """
        self.loads += 1
        return FakeCalc(self.calls)


def frame(numbers: list[int], x: float = 0.0, bulk: bool = False, **info) -> Atoms:
    """
    Build a labelled frame.

    Parameters
    ----------
    numbers
        Atomic numbers.
    x
        Shift of all atoms along x.
    bulk
        Whether the frame is periodic.
    **info
        Frame fields.

    Returns
    -------
    Atoms
        Frame with fields id, class and protocol.
    """
    positions = [[x + 1.5 * index, 0.0, 0.0] for index in range(len(numbers))]
    atoms = Atoms(
        numbers=numbers,
        positions=positions,
        cell=np.eye(3) * 6.0 if bulk else None,
        pbc=bulk,
    )
    atoms.info.update({"class": "bulk" if bulk else "molecule", "protocol": "p"})
    atoms.info.update(info)
    return atoms


def add_dataset(root: Path, dataset_id: str, labels: dict[str, list[Atoms]]) -> None:
    """
    Write a dataset folder and list it in datasets.json.

    Parameters
    ----------
    root
        Archive root.
    dataset_id
        Dataset id.
    labels
        Frames of each label file stem.
    """
    folder = root / dataset_id
    folder.mkdir(parents=True, exist_ok=True)

    for stem, frames in labels.items():
        write(folder / f"{stem}.xyz", frames, format="extxyz")

    index = root / "datasets.json"
    datasets = json.loads(index.read_text())["datasets"] if index.exists() else []
    datasets = [entry for entry in datasets if entry["id"] != dataset_id]
    datasets.append({"id": dataset_id, "label": dataset_id, "classes": CLASSES})
    index.write_text(json.dumps({"datasets": datasets}))


def run(tmp_path: Path, model: FakeModel) -> None:
    """
    Run the benchmark on the synthetic archive.

    Parameters
    ----------
    tmp_path
        Test directory.
    model
        Fake model.
    """
    calc_errors.run_benchmark("fake", model, tmp_path / "data", tmp_path / "out")


def rows(tmp_path: Path, dataset_id: str) -> list[dict[str, Any]]:
    """
    Read the saved predictions of a dataset.

    Parameters
    ----------
    tmp_path
        Test directory.
    dataset_id
        Dataset id.

    Returns
    -------
    list[dict[str, Any]]
        Saved rows.
    """
    path = tmp_path / "out" / "fake" / dataset_id / "predictions.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_model_fingerprint():
    """The fingerprint follows the model configuration."""
    first = calc_errors.model_fingerprint(FakeModel(head="a"))

    assert len(first) == 64
    assert first == calc_errors.model_fingerprint(FakeModel(head="a"))
    assert first != calc_errors.model_fingerprint(FakeModel(head="b"))


def test_structure_key_unchanged():
    """The input key of a structure keeps the value of the saved predictions."""
    atoms = Atoms(
        "H2O",
        positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]],
        cell=[5, 6, 7],
        pbc=[True, True, False],
    )
    key = hashlib.sha256(structure_key(atoms)).hexdigest()

    assert key == "799c5419a04d79d44776bd34e828c05f680bad42ed2318743d2b7dbf1c765adc"

    # 32 bit atomic numbers, as on Windows, give the same key
    atoms.arrays["numbers"] = atoms.numbers.astype(np.int32)
    assert hashlib.sha256(structure_key(atoms)).hexdigest() == key


def test_state_skip_reason():
    """Only models that predict from the geometry alone are run."""
    expected = {
        "uma-s-1p1-omat": None,
        "mace-mh-1-omat": None,
        "nequip-oam-l-0p2": None,
        "uma-s-1p2p1-omol": calc_errors.READS_STATE,
        "aimnet2": calc_errors.READS_STATE,
        "mace-mh-1-omol": calc_errors.SINGLET_ONLY,
        "mace-off-23-L": calc_errors.SINGLET_ONLY,
        "aceff-2p0": calc_errors.UNVERIFIED,
    }
    models = load_models(list(expected))

    for name, reason in expected.items():
        assert calc_errors.state_skip_reason(models[name]) == reason


def test_shared_inputs_restart_and_new_links(tmp_path):
    """Identical inputs are predicted once and reused after the links change."""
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
    assert saved[0]["frames"] == [["matpes_pbe", 1], ["matpes_r2scan", 1]]
    assert saved[0]["stress"] == [1.0] * 6
    assert "stress" not in saved[1]
    assert saved[0]["model_sha256"] == calc_errors.model_fingerprint(model)
    assert len(model.calls) == 2

    # same inputs, new frame ids and a cut last line
    (data / "matpes" / "matpes_r2scan.xyz").unlink()
    add_dataset(
        data,
        "matpes",
        {"matpes_pbe": [frame([14, 14], bulk=True, id=7), frame([6], id=8)]},
    )
    path = tmp_path / "out" / "fake" / "matpes" / "predictions.jsonl"
    path.write_text(path.read_text() + '{"input_sha')

    model = FakeModel()
    run(tmp_path, model)

    saved = rows(tmp_path, "matpes")
    assert model.loads == 0
    assert [row["frames"] for row in saved] == [
        [["matpes_pbe", 7]],
        [["matpes_pbe", 8]],
    ]

    images = read(path.with_name("predictions.xyz"), ":")
    assert len(images) == 2
    assert images[0].get_potential_energy() == pytest.approx(saved[0]["energy"])


def test_restart_rejects_malformed_interior_line(tmp_path):
    """Corruption in a completed line must be visible on restart."""
    add_dataset(tmp_path / "data", "d", {"omat24": [frame([6], id=1)]})
    run(tmp_path, FakeModel())

    path = tmp_path / "out" / "fake" / "d" / "predictions.jsonl"
    path.write_text("bad row\n" + path.read_text())

    with pytest.raises(json.JSONDecodeError):
        run(tmp_path, FakeModel())


def test_stale_model_and_new_stress(tmp_path):
    """Rows of another configuration, or made without requested stress, are redone."""
    data = tmp_path / "data"
    add_dataset(data, "mad2", {"mad2_r2scan": [frame([14], x=1.0, id=1)]})
    run(tmp_path, FakeModel())

    # same geometry as a periodic bulk frame
    bulk = frame([14], x=1.0, id=1)
    bulk.info["class"] = "bulk"
    add_dataset(data, "mad2", {"mad2_r2scan": [bulk]})
    model = FakeModel()
    run(tmp_path, model)

    assert model.loads == 1
    assert rows(tmp_path, "mad2")[0]["stress"] == [1.0] * 6

    model = FakeModel(head="other")
    run(tmp_path, model)
    assert model.loads == 1
    assert rows(tmp_path, "mad2")[0]["model_sha256"] == calc_errors.model_fingerprint(
        model
    )


def test_dataset_addition_loads_calculator_lazily(tmp_path):
    """Adding a dataset predicts only its structures."""
    data = tmp_path / "data"
    add_dataset(data, "mad2", {"mad2_r2scan": [frame([6], id=1)]})
    run(tmp_path, FakeModel())

    add_dataset(data, "matpes", {"matpes_pbe": [frame([14], bulk=True, id=1)]})
    model = FakeModel()
    run(tmp_path, model)
    assert model.loads == 1
    assert model.calls == [1]
    assert len(rows(tmp_path, "matpes")) == 1

    model = FakeModel()
    run(tmp_path, model)
    assert model.loads == 0


def test_failures_keep_successful_properties(tmp_path):
    """Bad values are errors, valid properties are kept, and a warning is raised."""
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
    assert "shape" in bad_forces["forces_error"]
    assert "energy" in bad_forces
    assert bad_forces["stress"] == [1.0] * 6

    path = tmp_path / "out" / "fake" / "mad2" / "predictions.xyz"
    assert len(read(path, ":")) == 2

    # failed properties are retried on the next run
    model = FakeModel()
    with pytest.warns(UserWarning, match="2 of 2 structures"):
        run(tmp_path, model)

    assert model.calls == [1, 1]
    assert len(rows(tmp_path, "mad2")) == 2


@pytest.mark.parametrize(
    ("class_name", "number", "limit"),
    [("MatterSimCalculator", 95, 94), ("FAIRChemCalculator", 100, 99)],
)
def test_heavy_atoms_are_not_evaluated(tmp_path, class_name, number, limit):
    """Atoms beyond the coverage fail before loading, a model without results fails."""
    add_dataset(tmp_path / "data", "mad2", {"mad2_r2scan": [frame([number], id=1)]})
    model = FakeModel(class_name)

    with pytest.warns(UserWarning), pytest.raises(RuntimeError, match="no usable"):
        run(tmp_path, model)

    assert model.loads == 0
    assert f"up to {limit}" in rows(tmp_path, "mad2")[0]["error"]


def test_invalid_datasets(tmp_path):
    """Unsafe dataset ids and undeclared frame classes are rejected."""
    data = tmp_path / "data"
    data.mkdir()

    # datasets.json is also the name of the app manifest
    for name in ("../x", "datasets"):
        entry = {"id": name, "label": "x", "classes": ["bulk"]}
        (data / "datasets.json").write_text(json.dumps({"datasets": [entry]}))

        with pytest.raises(ValueError, match="invalid dataset id"):
            calc_errors.load_datasets(data)

    add_dataset(data, "ok", {"omat24": [frame([6], id=1)]})
    with pytest.raises(ValueError, match="undeclared class"):
        calc_errors.load_structures(data / "ok", ["bulk"])


def test_mock_keeps_labels(tmp_path, monkeypatch):
    """The mock run predicts every input like a model and replaces the labels."""
    cache = tmp_path / "cache"
    add_dataset(cache / "madbench", "d", {"omat24": [frame([6], id=1)]})
    monkeypatch.setattr(calc_errors, "download_s3_data", lambda **kwargs: cache)
    monkeypatch.setattr(calc_errors, "OUT_PATH", tmp_path / "out")

    mock = tmp_path / "out" / "mock"
    (mock / "madbench" / "old").mkdir(parents=True)

    mock_model = load_models(run_mock=True, mock_only=True)["mock"]
    calc_errors.test_madbench_predictions(("mock", mock_model))

    assert (mock / "madbench" / "datasets.json").is_file()
    assert (mock / "madbench" / "d" / "omat24.xyz").is_file()
    assert not (mock / "madbench" / "old").exists()
    assert (mock / "d" / "predictions.jsonl").is_file()
