"""Tests for the WBM materials-discovery benchmark."""

from __future__ import annotations

import gzip
import io
from pathlib import Path
from types import SimpleNamespace
import zipfile

from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
import numpy as np
import pandas as pd
import pytest

from ml_peg.analysis.bulk_crystal.materials_discovery import (
    analyse_materials_discovery as analysis,
)
from ml_peg.app.bulk_crystal.materials_discovery import app_materials_discovery as app
from ml_peg.calcs.bulk_crystal.materials_discovery import (
    calc_materials_discovery as calc,
)
from ml_peg.calcs.bulk_crystal.materials_discovery import prepare_inputs
from ml_peg.calcs.utils.run_log import start_run


@pytest.mark.parametrize("module", [calc, analysis])
def test_discovery_suite(module):
    """The calculation and its analysis must both run in the discovery suite."""
    assert any(
        mark.name == "test_suite" and "matbench-discovery" in mark.args
        for mark in module.test_materials_discovery.pytestmark
    )


def test_discovery_metrics() -> None:
    """Test F1, DAF and MAE, with a failed relaxation counted as unstable."""
    e_hull_ref = np.array([-0.01, 0.0, 0.02, 0.1, 0.2, -0.05, 0.3, 0.4])
    e_hull_pred = np.array([0.0, 0.01, -0.01, 0.1, 0.2, np.nan, 0.3, 0.4])
    # 3 stable: 1 true positive, 1 false negative, 1 failed; and 1 false positive
    metrics = analysis.discovery_metrics(e_hull_ref, e_hull_pred)
    assert analysis.DEFAULT_WEIGHTS == {
        "Stability F1": 1,
        "DAF": 0,
        "Energy above hull MAE": 1,
        "Failed relaxations": 1,
        "RMSD AUC": 1,
        "Symmetry match": 0,
        "Symmetry decrease": 0,
        "Symmetry increase": 0,
    }
    precision, recall = 1 / 2, 1 / 3
    assert metrics == pytest.approx(
        {
            "Stability F1": 2 * precision * recall / (precision + recall),
            "DAF": precision / (3 / 8),
            "Energy above hull MAE": 1000 * (0.05 + 5) / 8,
            "Failed relaxations": 100 / 8,
        }
    )

    # Precision is undefined without predicted stable structures
    metrics = analysis.discovery_metrics(e_hull_ref, np.full(8, 0.1))
    assert metrics["Stability F1"] == 0
    assert np.isnan(metrics["DAF"])

    metrics = analysis.discovery_metrics(e_hull_ref, np.full(8, np.nan))
    assert metrics.pop("Failed relaxations") == 100
    assert metrics.pop("Energy above hull MAE") == 5000
    assert np.isnan(list(metrics.values())).all()


def test_compare_structure() -> None:
    """Test RMSD and symmetry of distorted, identical and scaled structures."""
    ref = bulk("NaCl", "rocksalt", a=5.6, cubic=True)
    assert analysis.symmetry(ref) == (225, 192)
    distorted = ref.copy()
    distorted.positions[0] += [0.05, 0.0, 0.0]
    # pymatgen's RMSD of this displacement, normalised by (V / n) ** (1 / 3) = 2.8 Å
    assert analysis.structure_rmsd(distorted, ref) == pytest.approx(
        0.05 / 8 / 2.8, rel=1e-6
    )
    assert analysis.symmetry(distorted)[1] < 192
    assert analysis.structure_rmsd(ref.copy(), ref) == pytest.approx(0, abs=1e-8)
    assert analysis.symmetry(Atoms("Cu", cell=np.zeros((3, 3)))) == (0, 0)

    # Below symprec, the symmetry is kept
    slightly_distorted = ref.copy()
    slightly_distorted.positions[0] += [0.005, 0.0, 0.0]
    assert analysis.symmetry(slightly_distorted) == (225, 192)

    # Cells are not rescaled, so a 30% larger cell (beyond ltol = 0.2) does not match.
    # Blown-up, collapsed or squashed cells are not compared, as they crash the matcher
    for scales, comparable in (
        ((1.3, 1.3, 1.3), True),
        ((1.9, 1.0, 1.0), True),
        ((2.1, 1.0, 1.0), False),
        ((1e-4, 1e-4, 1e-4), False),
        ((1e8, 1e8, 1e8), False),
        ((1e-3, 1e3, 1), False),
    ):
        scaled = ref.copy()
        scaled.set_cell(np.diag(scales) @ ref.cell, scale_atoms=True)
        assert analysis.comparable_lattices(scaled, ref) == comparable, scales
        if comparable:
            assert np.isnan(analysis.structure_rmsd(scaled, ref))
        # The lattice vectors are compared after reduction, in any order and basis
        scaled.set_cell(scaled.cell[[2, 0, 1]] + [[0, 0, 0], [0, 0, 0], [2, 0, 0]])
        assert analysis.comparable_lattices(scaled, ref) == comparable, scales
    sheared = ref.copy()
    sheared.set_cell(ref.cell + [[0, 0, 0], [0, 0, 0], ref.cell[0] * 2])
    assert analysis.comparable_lattices(sheared, ref)
    assert analysis.structure_rmsd(sheared, ref) == pytest.approx(0, abs=1e-8)


def test_geo_opt_metrics() -> None:
    """Test the RMSD AUC and symmetry percentages, with failures as mismatches."""
    rmsd = np.array([0.0, 0.025, 0.01, 0.1, np.nan, 0.0, 0.0])
    # The same space group with another number of operations (a supercell) matches
    sym_pred = [
        (225, 48),
        (123, 16),
        (166, 12),
        (225, 48),
        (0, 0),
        (225, 48),
        (225, 96),
    ]
    # The PBE symmetry of the sixth structure is unknown, so it is only in the RMSD AUC
    sym_ref = [
        (225, 48),
        (225, 48),
        (225, 48),
        (123, 16),
        (225, 48),
        (0, 0),
        (225, 192),
    ]
    assert analysis.geo_opt_metrics(
        rmsd, np.array(sym_pred), np.array(sym_ref)
    ) == pytest.approx(
        {
            "RMSD AUC": (1 + 0.5 + 0.8 + 0 + 0 + 1 + 1) / 7,
            "Symmetry match": 200 / 6,
            "Symmetry decrease": 200 / 6,
            "Symmetry increase": 100 / 6,
        }
    )


def test_stage_pbe_relaxed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The relaxed structures must be the sample, and are staged in one step."""
    monkeypatch.setattr(calc, "OUT_PATH", tmp_path / "outputs")
    staged = tmp_path / "outputs" / "references" / "pbe_relaxed.extxyz"
    structures = []
    for mat_id in ("wbm-1", "wbm-2"):
        atoms = bulk("NaCl", "rocksalt", a=5.6)
        atoms.info["mat_id"] = mat_id
        structures.append(atoms)
    write(tmp_path / "relaxed.extxyz", structures)
    archives = []
    monkeypatch.setattr(
        calc, "get_data_path", lambda archive: archives.append(archive) or tmp_path
    )
    # The atoms may be in another order
    swapped = [atoms[::-1] for atoms in structures]
    calc.stage_pbe_relaxed(swapped)
    assert archives == [prepare_inputs.RELAXED_ARCHIVE_NAME]
    assert staged.read_bytes() == (tmp_path / "relaxed.extxyz").read_bytes()

    def failing_copy(source: Path, target: Path) -> None:
        """Write part of the file, then fail."""
        target.write_bytes(source.read_bytes()[:10])
        raise OSError("disk full")

    # A failed copy keeps the staged file and leaves no partial one behind
    with monkeypatch.context() as patch:
        patch.setattr(calc, "copyfile", failing_copy)
        with pytest.raises(OSError, match="disk full"):
            calc.stage_pbe_relaxed(swapped)
    assert staged.read_bytes() == (tmp_path / "relaxed.extxyz").read_bytes()
    assert list(staged.parent.iterdir()) == [staged]
    staged.unlink()
    other = structures[1].copy()
    other.symbols[0] = "K"
    for inputs in (structures[::-1], structures[:1], [structures[0], other]):
        with pytest.raises(ValueError, match="do not match the benchmark sample"):
            calc.stage_pbe_relaxed(inputs)
    assert not staged.exists()


def test_remove_element_offsets() -> None:
    """Test that element offsets are removed, without fitting outliers or failures."""
    rng = np.random.default_rng(0)
    fractions = rng.dirichlet(np.ones(3), size=200)
    # All-electron energies are thousands of eV per atom away from PBE ones
    offsets = np.array([-3.0, 0.2, -7000.0])
    model_errors = rng.normal(scale=0.02, size=200)
    model_errors[:4] = [1e25, -6.0, 4.0, np.nan]
    # All of one sign, so that they shift the first fit but not the second
    model_errors[4:64] = 50.0
    errors = model_errors + fractions @ offsets
    residuals, n_failed = analysis.remove_element_offsets(errors, fractions)
    assert residuals is not None and n_failed == 1
    # The offsets also fit some of the noise. Even 1e25 stays in the score.
    np.testing.assert_allclose(residuals, model_errors, rtol=0, atol=0.01)

    # Too few structures would be fitted exactly
    errors = rng.normal(size=200)
    errors[30:] = np.nan
    assert analysis.remove_element_offsets(errors, fractions) == (None, 170)


def test_offset_fit_boundaries():
    """Score finite outliers even when too few structures remain for a refit."""
    errors = np.array([3.0] * 8 + [-2.0, 8.0, -3.0, 9.0, np.inf])
    fractions = np.eye(2)[[0] * 12 + [1]]
    residuals, n_failed = analysis.remove_element_offsets(errors, fractions)
    assert n_failed == 1
    np.testing.assert_equal(residuals, [0.0] * 8 + [-5.0, 5.0, -6.0, 6.0, np.nan])
    assert errors[-1] == np.inf
    ref = np.array([-0.01, 0.1, 0.1])
    metrics = analysis.discovery_metrics(ref, ref + residuals[-3:])
    assert metrics["Stability F1"] == 1
    assert metrics["Energy above hull MAE"] == pytest.approx(17000 / 3)


class MockModel:
    """Model whose calculator is EMT, which has no Fe parameters."""

    def get_calculator(self, precision: str) -> Calculator:
        """Get the EMT calculator."""
        assert precision == "high"
        return EMT()


@pytest.fixture
def structures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Atoms]:
    """Write benchmark inputs and redirect the outputs."""
    monkeypatch.setattr(calc, "get_data_path", lambda archive=None: tmp_path)
    monkeypatch.setattr(calc, "OUT_PATH", tmp_path / "outputs")
    structures = [
        bulk("Cu", "fcc", a=3.8, cubic=True),
        bulk("Fe", "bcc", a=2.9),
        bulk("Ag", "fcc", a=4.2),
    ]
    for mat_id, atoms in zip("abc", structures, strict=True):
        atoms.info = {"mat_id": mat_id, "dft_energy": -0.1, "e_above_hull": 0.05}
    write(tmp_path / "structures.extxyz", structures)
    relaxed = [Atoms(atoms.symbols, cell=atoms.cell, pbc=True) for atoms in structures]
    for atoms, unrelaxed in zip(relaxed, structures, strict=True):
        atoms.info["mat_id"] = unrelaxed.info["mat_id"]
    write(tmp_path / "relaxed.extxyz", relaxed)
    return structures


@pytest.mark.filterwarnings("ignore:Error relaxing")
def test_calc_resumes(
    structures: list[Atoms], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that an interrupted run resumes and gives the same outputs."""
    calc.test_materials_discovery(("model", MockModel()))
    out_dir = tmp_path / "outputs" / "model"
    complete = (out_dir / "structures.extxyz").read_text()
    assert [path.name for path in out_dir.iterdir()] == ["structures.extxyz"]
    # The PBE(+U) relaxed structures are staged once for all models
    assert (out_dir.parent / "references/pbe_relaxed.extxyz").read_bytes() == (
        tmp_path / "relaxed.extxyz"
    ).read_bytes()
    results = read(out_dir / "structures.extxyz", index=":")
    assert [atoms.info["converged"] for atoms in results] == [True, False, True]
    assert all(
        (atoms.info["charge"], atoms.info["spin"]) == (0, 1) for atoms in results
    )
    energies = [atoms.get_potential_energy() for atoms in results]
    assert np.isnan(energies).tolist() == [False, True, False]
    assert results[0].info["n_steps"] > 0
    assert results[0].info["fmax"] < calc.FMAX
    assert np.isfinite(results[0].get_forces()).all()
    assert np.isfinite(results[0].get_stress()).all()
    assert results[0].cell.lengths() == pytest.approx([3.589] * 3, abs=1e-3)

    relaxed = []
    relax = calc.relax
    monkeypatch.setattr(
        calc, "relax", lambda atoms: relaxed.append(str(atoms.symbols)) or relax(atoms)
    )

    # Interrupted while writing the second structure or the last number of the first, or
    # with other inputs since
    def interrupt(atoms):
        if atoms.symbols[0] == "Cu":
            return relax(atoms)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(calc, "relax", interrupt)
        with pytest.raises(KeyboardInterrupt):
            calc.test_materials_discovery(("model", MockModel()))
    # Never resume a checkpoint made before the curvature check.
    (partial,) = out_dir.glob(".structures-v3-*.extxyz")
    assert (out_dir / "structures.extxyz").read_text() == complete
    first = "".join(complete.splitlines(keepends=True)[:6])
    for text, expected in (
        (complete[: complete.index("Fe ") + 5], ["Fe", "Ag"]),
        (first[:-3], ["Cu4", "Fe", "Ag"]),
        (complete.replace("mat_id=a", "mat_id=z"), ["Cu4", "Fe", "Ag"]),
        (complete.replace(" energy=", " unexpected="), ["Cu4", "Fe", "Ag"]),
    ):
        partial.write_text(text)
        relaxed.clear()
        calc.test_materials_discovery(("model", MockModel()))
        assert relaxed == expected
        assert (out_dir / "structures.extxyz").read_text() == complete

    # A new reference with the same IDs must not reuse old relaxations.
    partial.write_text(first)
    structures[0].info["e_above_hull"] = 0.123
    write(tmp_path / "structures.extxyz", structures)
    relaxed.clear()
    calc.test_materials_discovery(("model", MockModel()))
    assert relaxed == ["Cu4", "Fe", "Ag"]
    assert read(out_dir / "structures.extxyz", index=0).info["e_above_hull"] == 0.123


@pytest.mark.parametrize(
    ("prop", "value", "calls"),
    [
        ("energy", 1.0, 1),
        ("energy", np.inf, 1),
        ("forces", np.nan, 1),
        ("stress", np.nan, 1),
        ("forces", 0.5, 3),
        ("forces", 1.0, 3),
        ("forces", 1.0 + 1e-12, 3),
    ],
)
def test_relax(prop, value, calls, monkeypatch):
    """Stop on the first invalid step but keep finite results at the step limit."""

    class TestCalculator(Calculator):
        implemented_properties = ("energy", "forces", "stress")
        n_calls = 0

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.n_calls += 1
            self.results = {
                "energy": 0.0,
                "forces": np.zeros((len(atoms), 3)),
                "stress": np.zeros(6),
            }
            if self.n_calls > 1 and prop == "forces":
                self.results["forces"][:] = 1.0
            elif self.n_calls == 1 or np.isfinite(value):
                self.results[prop] += value
                # A nonfinite first energy would otherwise recover on the next step.
                if prop == "energy" and not np.isfinite(value):
                    self.results["forces"] += 1

    monkeypatch.setattr(calc, "MAX_STEPS", 2)
    atoms = bulk("Cu")
    calculator = TestCalculator()
    atoms.calc = calculator
    if np.isfinite(value):
        assert calc.relax(atoms) == (calls == 1)
        assert atoms.get_potential_energy() == float(prop == "energy")
        assert atoms.info["n_steps"] == calls - 1
        if prop == "forces":
            # Negative, zero and tiny positive curvature all retain ASE's 1/70 scale.
            np.testing.assert_allclose(
                atoms.positions, (value + 1) / 70, rtol=1e-14, atol=0
            )
    else:
        with pytest.raises(ValueError, match="Non-finite"):
            calc.relax(atoms)
    assert calculator.n_calls == calls


def test_evaluate_models(tmp_path, monkeypatch):
    """Test the hull distances of complete, unusable and missing outputs."""
    rng = np.random.default_rng(0)
    cells = [bulk("Cu"), bulk("NaCl", "rocksalt", a=5.6), bulk("Cu", cubic=True)]
    structures, outputs = [], []
    for idx in range(60):
        atoms = cells[idx % 3].copy()
        e_hull = rng.uniform(-0.1, 0.3)
        atoms.info = {
            "mat_id": f"wbm-{idx}",
            "dft_energy": -8.0,
            "e_above_hull": e_hull,
        }
        structures.append(atoms.copy())
        # An offset of 1 eV for Cu, and an error of 0.04 eV/atom in one structure
        n_cu = (atoms.symbols == "Cu").sum()
        error = 0.04 * len(atoms) if idx == 2 else 0
        atoms.calc = SinglePointCalculator(atoms, energy=-8.0 + n_cu + error)
        outputs.append(atoms)
    wrong = outputs[0].copy()
    wrong.info["dft_energy"] = 0
    sparse = outputs[:5] + [atoms.copy() for atoms in outputs[5:]]
    for atoms in sparse[6:]:
        atoms.calc = SinglePointCalculator(atoms, energy=np.nan)
    # A failed relaxation may leave a cell without a volume
    sparse[6].cell[2] = 0
    # A singular cell with a finite energy fails the structure metrics only
    sparse[5].cell[1] = sparse[5].cell[0]
    sparse[5].calc = SinglePointCalculator(
        sparse[5], energy=outputs[5].get_potential_energy()
    )
    # The PBE(+U) structures differ from the inputs in a slightly larger cell, and in
    # one displaced atom that breaks the symmetry of each NaCl structure
    relaxed = []
    for atoms in structures:
        ref = atoms.copy()
        ref.set_cell(ref.cell * 1.01, scale_atoms=True)
        if len(ref) == 2:
            ref.positions[0] += [0.05, 0.0, 0.0]
        relaxed.append(ref)
    pbe_path = tmp_path / "references" / "pbe_relaxed.extxyz"
    pbe_path.parent.mkdir()
    write(pbe_path, relaxed)
    relaxed = read(pbe_path, index=":")
    rmsd_nacl = analysis.structure_rmsd(outputs[1], relaxed[1])
    assert 0 < rmsd_nacl < analysis.RMSD_CUTOFF
    auc_nacl = 1 - rmsd_nacl / analysis.RMSD_CUTOFF
    runs = {
        "complete": outputs,
        "shuffled": outputs[::-1],
        "truncated": outputs,
        "earlier_inputs": outputs[1:],
        "mismatched": [wrong, *outputs[1:]],
        "duplicate": [*outputs, outputs[0]],
        "interrupted": outputs,
        "sparse": sparse,
    }
    for name, images in {"mock": structures, **runs}.items():
        (tmp_path / name).mkdir()
        write(tmp_path / name / "structures.extxyz", images)
    path = tmp_path / "truncated" / "structures.extxyz"
    path.write_text(path.read_text()[:-20])
    start_run(tmp_path, "interrupted", "bulk_crystal/materials_discovery")
    monkeypatch.setattr(analysis, "CALC_PATH", tmp_path)
    monkeypatch.setattr(analysis, "OUT_PATH", tmp_path / "data")
    monkeypatch.setattr(analysis, "N_STRUCTURES", len(structures))
    monkeypatch.setattr(analysis, "MODELS", [*runs, "not_run"])

    with pytest.warns(UserWarning, match="Skipping incomplete outputs") as warnings:
        scores, plots, volume_plots = analysis.evaluate_models()
    assert len(warnings) == 4
    # Structures are scored without a usable offset fit, and failures count as 0
    # Of the first 6 structures, the 2 NaCl ones lose the PBE symmetry
    assert scores.pop("sparse") == pytest.approx(
        {
            "Failed relaxations": 90,
            "RMSD AUC": (3 + 2 * auc_nacl) / 60,
            "Symmetry match": 300 / 60,
            "Symmetry decrease": 0,
            "Symmetry increase": 200 / 60,
        }
    )
    sparse_volumes = volume_plots.pop("sparse")
    assert sparse_volumes["point_meta"]["mat_id"] == [f"wbm-{idx}" for idx in range(5)]
    assert sparse_volumes["meta"] == {"omitted": 55}
    assert plots.keys() == scores.keys() == volume_plots.keys()
    assert plots.keys() == {"complete", "shuffled"}
    assert scores["complete"] == scores["shuffled"]
    assert scores["complete"] | {"RMSD AUC": 0} == pytest.approx(
        scores["complete"]
        | {
            "RMSD AUC": 0,
            "Symmetry match": 200 / 3,
            "Symmetry decrease": 0,
            "Symmetry increase": 100 / 3,
        }
    )
    assert scores["complete"]["RMSD AUC"] == pytest.approx((2 + auc_nacl) / 3)
    for key, images in (("ref", relaxed), ("pred", structures)):
        volumes = [atoms.get_volume() / len(atoms) for atoms in images]
        np.testing.assert_allclose(volume_plots["complete"][key], volumes, rtol=1e-12)
    assert volume_plots["complete"]["point_meta"]["mat_id"] == [
        atoms.info["mat_id"] for atoms in structures
    ]
    ref = np.array([atoms.info["e_above_hull"] for atoms in structures]) * 1000
    expected = ref.copy()
    expected[2] += 40
    for plot in plots.values():
        np.testing.assert_equal(plot["ref"], ref)
        np.testing.assert_allclose(plot["pred"], expected, rtol=0, atol=1e-11)
        assert plot["point_meta"]["mat_id"] == [
            atoms.info["mat_id"] for atoms in structures
        ]

    # Other or missing PBE(+U) relaxed structures
    write(pbe_path, relaxed[::-1])
    with pytest.raises(pytest.skip.Exception, match="not the structures.*Rerun any"):
        analysis.evaluate_models()
    pbe_path.unlink()
    with pytest.raises(pytest.skip.Exception, match="pbe_relaxed.*Rerun any"):
        analysis.evaluate_models()
    write(pbe_path, relaxed)
    mock = tmp_path / "mock/structures.extxyz"
    text = mock.read_text()
    for broken in (text.replace("dft_energy=", "other="), "truncated\n"):
        mock.write_text(broken)
        with pytest.raises(pytest.skip.Exception, match="Rerun mock"):
            analysis.evaluate_models()
    empty = Atoms(info=structures[-1].info)
    for incomplete in (structures[:-1], [*structures[:-1], empty]):
        write(mock, incomplete)
        with pytest.raises(pytest.skip.Exception, match="distinct structures"):
            analysis.evaluate_models()
    start_run(tmp_path, "mock", "bulk_crystal/materials_discovery")
    with pytest.raises(pytest.skip.Exception, match="incomplete"):
        analysis.evaluate_models()


def test_discovery_plot(tmp_path, monkeypatch):
    """Read each combined plot once and send each metric to the clicked model."""
    monkeypatch.setattr(app, "DATA_PATH", tmp_path)
    paths = [tmp_path / f"figure_{name}_density.json" for name in ("e_hull", "volume")]
    for path in paths:
        path.touch()
    models = ["first", "second", "stale"]
    reads = []

    def read_json(filename):
        reads.append(filename)
        return {
            "data": [{"name": name} for name in [None, *models]],
            "layout": {"meta": {"models": models}},
        }

    monkeypatch.setattr(app, "read_json", read_json)
    captured = {}
    monkeypatch.setattr(
        app, "plot_from_table_cell", lambda **kwargs: captured.update(kwargs)
    )
    rows = [
        {"id": model, "Stability F1": score, "RMSD AUC": score}
        for model, score in zip(models, [0.8, 0, "NaN"], strict=True)
    ]
    page = SimpleNamespace(
        table_id="test", metrics=analysis.DEFAULT_THRESHOLDS, original_data=rows
    )
    app.MaterialsDiscoveryApp.register_callbacks(page)
    assert set(app.STRUCTURE_METRICS) < page.metrics.keys()
    assert reads == paths
    assert captured["cell_to_plot"].keys() == {"first", "second"}
    for model in captured["cell_to_plot"]:
        plots = captured["cell_to_plot"][model]
        assert plots.keys() == page.metrics.keys()
        assert plots["Failed relaxations"].figure["data"] == [
            {"name": name, "visible": True, "showlegend": False}
            for name in [None, model]
        ]
        for metric, graph in plots.items():
            plot = "volume" if metric in app.STRUCTURE_METRICS else "e_hull"
            assert graph.id.endswith(f"figure_{plot}_density"), metric


def test_build_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the columns used and the sampling of the input structures."""
    monkeypatch.setattr(prepare_inputs, "N_STRUCTURES", 10)
    n_total = 42
    # Excluding two stable DFT suspects changes the stable fraction from 10/22 to 8/20.
    summary = pd.DataFrame(
        {
            "material_id": [f"wbm-{idx}" for idx in range(n_total)[::-1]],
            "formula": [
                "Yb1 O1" if 10 <= idx < 20 else "Y1 B1" for idx in range(n_total)
            ],
            "unique_prototype": [idx >= 10 for idx in range(n_total)],
            "uncorrected_energy_from_cse": np.arange(n_total) / 10,
            "uncorrected_energy": 100.0,
            "e_above_hull_mp2020_corrected_ppd_mp": [
                -0.1 if idx % 5 < 2 else 0.1 for idx in range(n_total)
            ],
            "e_above_hull_wbm": 100.0,
        }
    )
    audit = pd.Series(
        ["A_spin_quench_sp", "B_dft_suspect_relax_path"]
        + ["C_mlip_relax_failure", "D_mixed_sign"] * 10,
        index=summary["material_id"].iloc[20:],
        name="bucket",
    )
    atoms_files = {}
    for url, lattice_constant in (
        (prepare_inputs.INITIAL_ATOMS_URL, 3.6),
        (prepare_inputs.RELAXED_ATOMS_URL, 3.7),
    ):
        atoms_file = io.BytesIO()
        with zipfile.ZipFile(atoms_file, "w") as zip_file:
            for mat_id in summary["material_id"]:
                extxyz = io.StringIO()
                atoms = bulk("Cu", a=lattice_constant)
                atoms.info["source_id"] = mat_id
                atoms.calc = SinglePointCalculator(atoms, energy=-3.0)
                write(extxyz, atoms, format="extxyz")
                zip_file.writestr(f"{mat_id}.extxyz", extxyz.getvalue())
        atoms_files[url] = atoms_file.getvalue()
    files = {
        prepare_inputs.SUMMARY_URL: gzip.compress(summary.to_csv(index=False).encode()),
        prepare_inputs.AUDIT_URL: gzip.compress(audit.to_csv().encode()),
        **atoms_files,
    }
    monkeypatch.setattr(prepare_inputs, "download", files.__getitem__)

    for archive in prepare_inputs.build_archive(tmp_path):
        with zipfile.ZipFile(archive) as zip_file:
            zip_file.extractall(tmp_path)
    structures = read(tmp_path / "materials_discovery/structures.extxyz", index=":")
    relaxed = read(
        tmp_path / f"{prepare_inputs.RELAXED_ARCHIVE_NAME}/relaxed.extxyz", index=":"
    )
    # The relaxed structures of the same entries, in the same order
    assert [atoms.info for atoms in relaxed] == [
        {"mat_id": atoms.info["mat_id"]} for atoms in structures
    ]
    assert {atoms.cell[0, 1] for atoms in relaxed} == {3.7 / 2}
    infos = pd.DataFrame([atoms.info for atoms in structures]).set_index("mat_id")
    rows = summary.set_index("material_id").loc[infos.index]
    assert len(infos) == 10
    assert set(audit.loc[infos.index]) == {"C_mlip_relax_failure", "D_mixed_sign"}
    assert rows["unique_prototype"].all()
    assert (rows["formula"] == "Y1 B1").all()
    assert rows.index.is_unique
    assert rows["uncorrected_energy_from_cse"].is_monotonic_increasing
    assert (infos["e_above_hull"] <= 0).sum() == 4
    summary.loc[22, prepare_inputs.E_HULL_COLUMN] = np.nan
    with pytest.raises(ValueError, match="finite reference energies"):
        prepare_inputs.select_entries(summary.set_index("material_id"), audit)
    np.testing.assert_equal(
        infos["dft_energy"].values, rows["uncorrected_energy_from_cse"].values
    )
    np.testing.assert_equal(
        infos["e_above_hull"].values, rows[prepare_inputs.E_HULL_COLUMN].values
    )
