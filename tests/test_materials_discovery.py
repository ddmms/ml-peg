"""Tests for the WBM materials-discovery benchmark."""

from __future__ import annotations

import gzip
import io
from pathlib import Path
import zipfile

from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.io import read, write
import numpy as np
import pandas as pd
import pytest

from ml_peg.analysis.bulk_crystal.materials_discovery import (
    analyse_materials_discovery as analysis,
)
from ml_peg.calcs.bulk_crystal.materials_discovery import (
    calc_materials_discovery as calc,
)
from ml_peg.calcs.bulk_crystal.materials_discovery import prepare_inputs


def test_discovery_metrics() -> None:
    """Test F1, DAF and MAE, with a failed relaxation counted as unstable."""
    e_hull_ref = np.array([-0.01, 0.0, 0.02, 0.1, 0.2, -0.05, 0.3, 0.4])
    e_hull_pred = np.array([0.0, 0.01, -0.01, 0.1, 0.2, np.nan, 0.3, 0.4])
    # 3 stable: 1 true positive, 1 false negative, 1 failed; and 1 false positive
    metrics = analysis.discovery_metrics(e_hull_ref, e_hull_pred)
    assert metrics.keys() == analysis.DEFAULT_THRESHOLDS.keys()
    precision, recall = 1 / 2, 1 / 3
    assert metrics == pytest.approx(
        {
            "Stability F1": 2 * precision * recall / (precision + recall),
            "DAF": precision / (3 / 8),
            "Energy above hull MAE": 1000 * 0.05 / 7,
            "Failed relaxations": 100 / 8,
        }
    )

    # Precision is undefined without predicted stable structures
    metrics = analysis.discovery_metrics(e_hull_ref, np.full(8, 0.1))
    assert metrics["Stability F1"] == 0
    assert np.isnan(metrics["DAF"])

    metrics = analysis.discovery_metrics(e_hull_ref, np.full(8, np.nan))
    assert metrics.pop("Failed relaxations") == 100
    assert np.isnan(list(metrics.values())).all()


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
    residuals = analysis.remove_element_offsets(errors, fractions)
    failed = np.isnan(residuals)
    assert np.flatnonzero(failed).tolist() == [0, 1, 3, *range(4, 64)]
    # The offsets also fit some of the noise
    np.testing.assert_allclose(residuals[~failed], model_errors[~failed], atol=0.01)

    # Too few structures would be fitted exactly
    errors = rng.normal(size=200)
    errors[30:] = np.nan
    assert np.isnan(analysis.remove_element_offsets(errors, fractions)).all()


class MockModel:
    """Model whose calculator is EMT, which has no Fe parameters."""

    def get_calculator(self, precision: str) -> Calculator:
        """Get the EMT calculator."""
        assert precision == "high"
        return EMT()


@pytest.fixture
def structures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Atoms]:
    """Write benchmark inputs and redirect the outputs."""
    monkeypatch.setattr(calc, "get_data_path", lambda: tmp_path)
    monkeypatch.setattr(calc, "OUT_PATH", tmp_path / "outputs")
    structures = [
        bulk("Cu", "fcc", a=3.8, cubic=True),
        bulk("Fe", "bcc", a=2.9),
        bulk("Ag", "fcc", a=4.2),
    ]
    for mat_id, atoms in zip("abc", structures, strict=True):
        atoms.info = {"mat_id": mat_id, "dft_energy": -0.1, "e_above_hull": 0.05}
    write(tmp_path / "structures.extxyz", structures)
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
    results = read(out_dir / "structures.extxyz", index=":")
    assert [atoms.info["converged"] for atoms in results] == [True, False, True]
    assert all(
        (atoms.info["charge"], atoms.info["spin"]) == (0, 1) for atoms in results
    )
    energies = [atoms.info["mlip_energy"] for atoms in results]
    assert np.isnan(energies).tolist() == [False, True, False]
    assert results[0].cell.lengths() == pytest.approx([3.584] * 3, abs=1e-3)

    relaxed = []
    relax = calc.relax
    monkeypatch.setattr(
        calc, "relax", lambda atoms: relaxed.append(str(atoms.symbols)) or relax(atoms)
    )
    # Interrupted while writing the second structure or the last number of the first, or
    # with other inputs since
    partial = out_dir / "structures.partial.extxyz"
    first = "".join(complete.splitlines(keepends=True)[:6])
    for text, expected in (
        (complete[: complete.index("Fe ") + 5], ["Fe", "Ag"]),
        (first[:-3], ["Cu4", "Fe", "Ag"]),
        (complete.replace("mat_id=a", "mat_id=z"), ["Cu4", "Fe", "Ag"]),
    ):
        partial.write_text(text)
        relaxed.clear()
        calc.test_materials_discovery(("model", MockModel()))
        assert relaxed == expected
        assert (out_dir / "structures.extxyz").read_text() == complete


class MockCalculator(Calculator):
    """Calculator returning zeros, except for one property."""

    implemented_properties = ("energy", "forces", "stress")

    def __init__(self, prop: str, value: float) -> None:
        """
        Set up the calculator.

        Parameters
        ----------
        prop
            Property that is not zero.
        value
            Value of the property.
        """
        super().__init__()
        self.prop, self.value = prop, value
        self.n_calls = 0

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        """Set zero results, with one property changed."""
        super().calculate(atoms, properties, system_changes)
        self.n_calls += 1
        self.results = {
            "energy": 0.0,
            "forces": np.zeros((len(atoms), 3)),
            "stress": np.zeros(6),
        }
        self.results[self.prop] = self.results[self.prop] + self.value


@pytest.mark.parametrize(
    ("prop", "value", "finite", "converged", "n_calls"),
    [
        ("energy", 1.0, True, True, 1),
        ("energy", np.inf, False, True, 1),
        ("forces", np.nan, False, False, 1),
        ("stress", np.nan, False, False, 1),
        # Never converges, so it stops after the last step
        ("forces", 1.0, True, False, 501),
    ],
)
def test_relax(
    prop: str, value: float, finite: bool, converged: bool, n_calls: int
) -> None:
    """Test that relaxations stop at non-finite forces and after 500 steps."""
    atoms = bulk("Cu", "fcc", a=3.8, cubic=True)
    atoms.calc = MockCalculator(prop, value)
    energy, has_converged = calc.relax(atoms)
    assert (np.isfinite(energy), has_converged) == (finite, converged)
    assert atoms.calc.n_calls == n_calls


def test_hull_distances(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the hull distances of complete, unusable and missing outputs."""
    rng = np.random.default_rng(0)
    cells = [bulk("Cu"), bulk("NaCl", "rocksalt", a=5.6), bulk("Cu", cubic=True)]
    structures, outputs = [], []
    for idx in range(60):
        atoms = cells[idx % 3].copy()
        e_hull = rng.uniform(-0.1, 0.3)
        atoms.info = {"mat_id": f"{idx}", "dft_energy": -8.0, "e_above_hull": e_hull}
        structures.append(atoms.copy())
        # An offset of 1 eV for Cu, and an error of 0.04 eV/atom in one structure
        n_cu = (atoms.symbols == "Cu").sum()
        error = 0.04 * len(atoms) if idx == 2 else 0
        atoms.info["mlip_energy"] = -8.0 + n_cu + error
        outputs.append(atoms)
    for name, images in {
        "mock": structures,
        "complete": outputs,
        "shuffled": outputs[::-1],
        "truncated": outputs,
        "earlier_inputs": outputs[1:],
    }.items():
        (tmp_path / name).mkdir()
        write(tmp_path / name / "structures.extxyz", images)
    path = tmp_path / "truncated" / "structures.extxyz"
    path.write_text(path.read_text()[:-20])
    monkeypatch.setattr(analysis, "CALC_PATH", tmp_path)
    monkeypatch.setattr(
        analysis,
        "MODELS",
        ["complete", "shuffled", "truncated", "earlier_inputs", "not_run"],
    )

    with pytest.warns(UserWarning, match="Skipping incomplete outputs") as warnings:
        results = analysis.hull_distances.__wrapped__()
    assert len(warnings) == 2
    assert results.keys() == {"complete", "shuffled"}
    expected = np.zeros(60)
    expected[2] = 0.04
    for e_hull_ref, e_hull_pred in results.values():
        np.testing.assert_allclose(
            e_hull_ref, [atoms.info["e_above_hull"] for atoms in structures], atol=1e-7
        )
        np.testing.assert_allclose(e_hull_pred - e_hull_ref, expected, atol=1e-7)


def test_build_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the columns used and the sampling of the input structures."""
    monkeypatch.setattr(prepare_inputs, "N_STRUCTURES", 10)
    n_total = 50
    # 2 in 5 of the 40 unique prototypes are stable, and 30 of them have no Yb
    summary = pd.DataFrame(
        {
            "material_id": [f"wbm-{idx}" for idx in range(n_total)[::-1]],
            "formula": ["Yb1 O1" if idx < 20 else "Y1 B1" for idx in range(n_total)],
            "unique_prototype": [idx >= 10 for idx in range(n_total)],
            "uncorrected_energy_from_cse": np.arange(n_total) / 10,
            "uncorrected_energy": 100.0,
            "e_above_hull_mp2020_corrected_ppd_mp": [
                -0.1 if idx % 5 < 2 else 0.1 for idx in range(n_total)
            ],
            "e_above_hull_wbm": 100.0,
        }
    )
    atoms_file = io.BytesIO()
    with zipfile.ZipFile(atoms_file, "w") as zip_file:
        for mat_id in summary["material_id"]:
            extxyz = io.StringIO()
            write(extxyz, bulk("Cu"), format="extxyz")
            zip_file.writestr(f"{mat_id}.extxyz", extxyz.getvalue())
    files = {
        prepare_inputs.SUMMARY_FILE: gzip.compress(summary.to_csv().encode()),
        prepare_inputs.INITIAL_ATOMS_FILE: atoms_file.getvalue(),
    }
    monkeypatch.setattr(prepare_inputs, "download", files.__getitem__)

    with zipfile.ZipFile(prepare_inputs.build_archive(tmp_path)) as zip_file:
        zip_file.extractall(tmp_path)
    structures = read(tmp_path / "materials_discovery/structures.extxyz", index=":")
    infos = pd.DataFrame([atoms.info for atoms in structures]).set_index("mat_id")
    rows = summary.set_index("material_id").loc[infos.index]
    assert len(infos) == 10
    assert rows["unique_prototype"].all()
    assert (rows["formula"] == "Y1 B1").all()
    assert rows.index.is_unique
    assert rows["uncorrected_energy_from_cse"].is_monotonic_increasing
    assert (infos["e_above_hull"] <= 0).sum() == 4
    np.testing.assert_allclose(infos["dft_energy"], rows["uncorrected_energy_from_cse"])
    np.testing.assert_allclose(
        infos["e_above_hull"], rows[prepare_inputs.E_HULL_COLUMN]
    )
