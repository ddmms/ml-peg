"""Test the MADBench scoring with synthetic labels and predictions."""

from __future__ import annotations

import json

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
import numpy as np
import pytest
from test_madbench_calc import FakeModel, add_dataset, frame, run

from ml_peg.analysis.madbench.errors import analyse_errors as analysis
from ml_peg.calcs.madbench.errors import calc_errors


def sample(index, *, valid=True, status="compatible"):
    """
    Produce a two-atom bulk label and the errors of one model.

    Parameters
    ----------
    index
        Frame id.
    valid
        Whether the model has a prediction.
    status
        Energy comparability of the label.

    Returns
    -------
    tuple
        The label and the errors of the model.
    """
    label = {
        "reference": "matpes/pbe",
        "identity": str(index),
        "frame": ("matpes_pbe", str(index)),
        "class": "bulk",
        "symbols": {"Si"},
        "energy": -10.0,
        "natoms": 2,
        "forces": np.zeros((2, 3)),
        "stress": None,
    }
    pred = {"natoms": 2, "energy": -9.0, "forces": np.ones((2, 3))} if valid else None
    frame = analysis.evaluate(label, pred, analysis.model_record({}, "example"), status)
    return label, frame


def test_partial_scores():
    """Missing predictions and incompatible references have distinct denominators."""
    labels = []
    frames = {}
    for index in range(10):
        label, f = sample(
            index,
            valid=index != 9,
            status="compatible" if index < 8 else "incompatible",
        )
        labels.append(label)
        frames[index, "test"] = f
        frames[index, "full"] = sample(index)[1]
    records = {k: analysis.model_record({}, k) for k in ("test", "full")}
    results = analysis.errors_tables(labels, frames, records)
    for mode in ("available", "common"):
        rows = results["rows"][f"matpes/pbe|bulk|{mode}"]
        row, complete = rows
        assert (row["energy_scored"], row["energy_eligible"]) == (8, 8)
        assert row["energy_ranked"] == (mode == "common")
        assert complete["energy_ranked"] == (mode == "common")
        assert results["summaries"]["matpes/pbe|bulk"]["common_frames"]["energy"] == 8
        assert (row["forces_scored"], row["forces_eligible"]) == (9, 10)
        assert not row["forces_ranked"]
        assert complete["forces_ranked"]
        assert complete["forces_scored"] == 10


def test_unknown_protocol():
    """An unknown PAW setup cannot become compatible by matching names."""
    ref = "mptrj/static"
    label = {"reference": ref, "potcars": {}, "energy_definition": None}
    assert (
        analysis.source_status(ref, label, analysis.protocol_tables([])) != "compatible"
    )


def test_force_without_energy():
    """A missing energy must not suppress a valid force prediction."""
    label, _ = sample(0)
    record = analysis.model_record({}, "test")
    pred = {"natoms": 2, "forces": np.ones((2, 3))}
    frame = analysis.evaluate(label, pred, record, "compatible")
    assert frame["energy"] is None
    assert len(frame["forces"]) == 6
    pred["forces"] = [[0, 0, 0]]
    assert analysis.evaluate(label, pred, record, "compatible")["forces"] is None


def test_no_eligible_energy():
    """A model with no comparable target has neither a score nor a rank."""
    label, frame = sample(0, status="incompatible")
    tables = analysis.errors_tables(
        [label], {(0, "m"): frame}, {"m": analysis.model_record({}, "m")}
    )
    for rows in tables["rows"].values():
        assert rows[0]["energy_eligible"] == 0
        assert rows[0]["energy_mae"] is None
        assert not rows[0]["energy_ranked"]


def test_incomplete_energy_does_not_change_common_frames():
    """An eligible failure excludes that model, even on a very easy subset."""
    labels = [sample(i)[0] for i in range(3)]
    records = {k: analysis.model_record({}, k) for k in ("full", "partial")}
    frames = {}
    for i in range(3):
        frames[i, "full"] = sample(i)[1]
        frames[i, "partial"] = sample(i, valid=i < 2)[1]
    scores = analysis.errors_tables(labels, frames, records)
    assert scores["summaries"]["matpes/pbe|bulk"]["common_frames"]["energy"] == 3
    for rows in scores["rows"].values():
        assert rows[0]["energy_ranked"]
        assert not rows[1]["energy_ranked"]
        assert (rows[1]["energy_scored"], rows[1]["energy_eligible"]) == (2, 3)


def test_partial_prediction_file(tmp_path):
    """Discard a cut tail and reject corruption inside the stream."""
    folder = tmp_path / "m" / "d"
    folder.mkdir(parents=True)
    path = folder / "predictions.jsonl"
    record = json.dumps({"frames": [["omat24", "x"]]}) + "\n"
    path.write_text(record + '{"fram')
    assert list(analysis.load_predictions(tmp_path, "m", "d")) == [("omat24", "x")]
    path.write_text(record + "oops\n" + record)
    with pytest.raises(json.JSONDecodeError):
        analysis.load_predictions(tmp_path, "m", "d")


def test_disjoint_comparable_populations():
    """Fully covered, disjoint energy targets cannot create a common ranking."""
    records = {m: analysis.model_record({}, m) for m in ("left", "right")}
    labels = [sample(k)[0] for k in range(2)]
    frames = {
        (i, model): sample(i, status="compatible" if i == j else "incompatible")[1]
        for i in range(2)
        for j, model in enumerate(records)
    }
    tables = analysis.errors_tables(labels, frames, records)
    assert tables["summaries"]["matpes/pbe|all"]["common_frames"]["energy"] == 0
    for rows in tables["rows"].values():
        assert all(r["energy_scored"] == 1 and not r["energy_ranked"] for r in rows)


def test_inferred_energies_cannot_be_ranked():
    """A matching source cannot make an inferred training energy authoritative."""
    metadata = analysis.load_metadata()
    assert set(metadata) <= set(analysis.get_model_names())
    for model, reference in (
        ("mace-omat-0", "omat24/static"),
        ("uma-s-1p2p1-ft-r2scan", analysis.MAD),
    ):
        assert (
            analysis.energy_status(
                metadata[model],
                {"reference": reference, "energy": 0.0},
                analysis.protocol_tables([]),
                {},
            )
            == "unresolved"
        )


def test_prediction_to_app(tmp_path):
    """Score a synthetic run and reject predictions after an input changes."""
    atom = frame([1, 1], bulk=True, id="h2")
    data = tmp_path / "data"
    outputs = tmp_path / "out"
    dest = tmp_path / "app"

    for shift in [0.0, 0.25]:
        atom.positions[1, 0] += shift
        atom.calc = SinglePointCalculator(
            atom, energy=0.0, forces=np.zeros((2, 3)), stress=np.zeros(6)
        )
        add_dataset(data, "bulk", {name: [atom] for name in calc_errors.LABEL_FILES})
        (data / "bulk" / "protocols.json").write_text("{}")

        if not shift:
            run(tmp_path, FakeModel())
            assert analysis.write_app_data(data, outputs, dest, ["fake"]) == ["fake"]
            content = json.loads((dest / "bulk.json").read_text())
            assert set(content["comparison"]["entries"]) == {"all", "bulk"}
            assert "fake" in content["models"]
        else:
            with pytest.raises(ValueError, match="Stale prediction"):
                analysis.write_app_data(data, outputs, dest, ["fake"])


def test_missing_reference_and_energy(tmp_path):
    """Keep other force labels with a missing file and no reference energy."""
    atom = frame([1, 1], id="h2")
    atom.calc = SinglePointCalculator(atom, forces=np.zeros((2, 3)))
    data = tmp_path / "data"
    dest = tmp_path / "app"
    add_dataset(data, "d", {name: [atom] for name in calc_errors.LABEL_FILES})
    (data / "d" / "protocols.json").write_text("{}")

    manifest = json.loads((data / "datasets.json").read_text())
    manifest["datasets"][0]["counts"] = dict.fromkeys(calc_errors.LABEL_FILES, 1)
    (data / "datasets.json").write_text(json.dumps(manifest))

    run(tmp_path, FakeModel())
    (data / "d" / "omat24.xyz").unlink()

    with pytest.warns(UserWarning, match="Missing label files"):
        assert analysis.write_app_data(data, tmp_path / "out", dest, ["fake"]) == [
            "fake"
        ]

    content = json.loads((dest / "d.json").read_text())
    disagreement = content["disagreement"]["all"]
    assert disagreement["stress_frames"] == disagreement["forces_frames"] == 0
    assert len(content["references"]) == 5
    assert "omat24/static" not in content["references"]
    assert all(
        row[0]["forces_ranked"] and not row[0]["energy_ranked"]
        for row in content["errors"]["rows"].values()
    )


def test_state_dependent_predictions_are_refused(tmp_path):
    """Saved rows of a run with charge and spin inputs are never scored."""
    atom = frame([1, 1], id="h2")
    atom.calc = SinglePointCalculator(atom, forces=np.zeros((2, 3)))
    data = tmp_path / "data"
    add_dataset(data, "d", {name: [atom] for name in calc_errors.LABEL_FILES})
    (data / "d" / "protocols.json").write_text("{}")
    run(tmp_path, FakeModel())

    path = tmp_path / "out" / "fake" / "d" / "predictions.jsonl"
    row = json.loads(path.read_text())
    path.write_text(json.dumps({**row, "charge": 0, "multiplicity": 1}) + "\n")

    with pytest.raises(ValueError, match="charge or spin inputs"):
        analysis.write_app_data(data, tmp_path / "out", tmp_path / "app", ["fake"])


def test_reference_without_forces(tmp_path):
    """A reference frame without results is reported, its reference is unranked."""
    atom = frame([1, 1], id="h2")
    atom.calc = SinglePointCalculator(atom, forces=np.zeros((2, 3)))
    labels = {name: [atom] for name in calc_errors.LABEL_FILES}
    labels["omat24"] = [frame([1, 1], id="h2")]

    data = tmp_path / "data"
    add_dataset(data, "d", labels)
    (data / "d" / "protocols.json").write_text("{}")
    run(tmp_path, FakeModel())

    with pytest.warns(UserWarning, match="have no forces"):
        analysis.write_app_data(data, tmp_path / "out", tmp_path / "app", ["fake"])

    content = json.loads((tmp_path / "app" / "d.json").read_text())
    rows = content["errors"]["rows"]
    omat24 = rows["omat24/static|all|common"][0]
    matpes = rows["matpes/pbe|all|common"][0]

    assert not omat24["forces_ranked"]
    assert omat24["not_scored"] == {analysis.NO_LABEL: 1}
    assert matpes["forces_ranked"]
    assert content["disagreement"]["all"]["forces_frames"] == 0


def test_same_geometry_either_order():
    """An atom shifted by a vector of either cell matches in both argument orders."""
    small = Atoms("H2", positions=[[0, 0, 0], [12, 0, 0]], cell=[10, 10, 10], pbc=True)
    large = Atoms("H2", positions=[[0, 0, 0], [2, 0, 0]], cell=[11, 10, 10], pbc=True)

    assert analysis.same_geometry(small, large)
    assert analysis.same_geometry(large, small)
