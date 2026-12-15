"""Tests for the elemental cohesive energy benchmark."""

from __future__ import annotations

from importlib import import_module
from inspect import unwrap
import json
from unittest.mock import patch

from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.data import atomic_numbers, ground_state_magnetic_moments
from ase.io import read, write
import numpy as np
import pytest
import yaml

from ml_peg.calcs import CALCS_ROOT

BENCHMARK = "bulk_crystal.elemental_cohesive_energy"
REF_PATH = CALCS_ROOT / "bulk_crystal" / "elemental_cohesive_energy" / "reference.yml"

with open(REF_PATH, encoding="utf8") as ref_file:
    REFERENCE = yaml.safe_load(ref_file)


class EMTModel:
    """Model giving ASE's EMT calculator, which has no parameters for Li."""

    def get_calculator(self, *, precision: str) -> EMT:
        """
        Get an EMT calculator.

        Parameters
        ----------
        precision
            Unused.

        Returns
        -------
        EMT
            EMT calculator.
        """
        return EMT()


@pytest.fixture
def calc_module():
    """Import the calculation module without loading the configured models."""
    with patch("ml_peg.models.get_models.load_models", return_value={}):
        return import_module(f"ml_peg.calcs.{BENCHMARK}.calc_elemental_cohesive_energy")


@pytest.fixture
def analysis_module():
    """Import the analysis module without needing mock outputs."""
    return import_module(
        f"ml_peg.analysis.{BENCHMARK}.analyse_elemental_cohesive_energy"
    )


@pytest.mark.parametrize("symbol", REFERENCE)
def test_reference_spin_is_ground_state(symbol: str) -> None:
    """Each free atom has the multiplicity of its ground state, as a Python int."""
    spin = REFERENCE[symbol]["spin"]
    unpaired_electrons = ground_state_magnetic_moments[atomic_numbers[symbol]]

    assert type(spin) is int
    assert spin == round(unpaired_electrons) + 1


def test_calculation_writes_crystal_and_isolated_atom(
    calc_module, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """The crystal is a periodic singlet, and the atom isolated in its ground state."""
    monkeypatch.setattr(calc_module, "OUT_PATH", tmp_path)
    stale_file = tmp_path / "emt" / "Li.xyz"
    stale_file.parent.mkdir()
    stale_file.write_text("output of an earlier run")

    with pytest.warns(UserWarning, match="Error calculating Li with emt"):
        calc_module.test_elemental_cohesive_energy(("emt", EMTModel()))

    assert not stale_file.exists()

    crystal, atom = read(tmp_path / "emt" / "Cu.xyz", index=":")

    assert len(crystal) == 1
    assert crystal.pbc.all()
    assert (crystal.info["charge"], crystal.info["spin"]) == (0, 1)
    assert crystal.info["converged"]

    assert len(atom) == 1
    assert not atom.pbc.any()
    assert (atom.info["charge"], atom.info["spin"]) == (0, 2)

    # EMT is fitted to the experimental cohesive energy of Cu
    cohesive_energy = atom.get_potential_energy() - crystal.get_potential_energy()
    assert cohesive_energy == pytest.approx(REFERENCE["Cu"]["experiment"], abs=0.1)


def test_incomplete_files_give_nan(
    analysis_module, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """An incomplete file gives NaN for that element, without stopping the analysis."""
    monkeypatch.setattr(analysis_module, "MODELS", ["model"])
    monkeypatch.setattr(analysis_module, "CALC_PATH", tmp_path / "calcs")
    monkeypatch.setattr(analysis_module, "OUT_PATH", tmp_path / "app")
    model_dir = tmp_path / "calcs" / "model"
    model_dir.mkdir(parents=True)

    crystal = bulk("Cu", cubic=True)
    crystal.info["converged"] = True
    crystal.calc = SinglePointCalculator(crystal, energy=-14.0)
    atom = Atoms("Cu")
    atom.calc = SinglePointCalculator(atom, energy=-0.25)

    # Complete output: -3.5 eV/atom in the crystal, so a cohesive energy of 3.25
    write(model_dir / "Cu.xyz", [crystal, atom])
    # The isolated atom was never written
    write(model_dir / "Ag.xyz", crystal)
    # The isolated atom has no energy
    write(model_dir / "Au.xyz", [crystal, Atoms("Cu")])
    # The file was cut off while being written
    (model_dir / "Al.xyz").write_text("4\n")
    # Pt has no file at all

    with pytest.warns(UserWarning, match="Skipping"):
        structures = unwrap(analysis_module.structures)()
    cohesive_energies = unwrap(analysis_module.cohesive_energies)(structures)["model"]

    assert list(structures["model"]) == ["Cu"]
    by_element = dict(zip(sorted(REFERENCE), cohesive_energies, strict=True))
    assert by_element.pop("Cu") == pytest.approx(3.25)
    assert all(np.isnan(value) for value in by_element.values())


def test_missing_mock_does_not_shrink_coverage(
    analysis_module, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """A missing Au result must count even when the mock also lacks Au."""
    monkeypatch.setattr(analysis_module, "MODELS", ["model"])
    monkeypatch.setattr(analysis_module, "CALC_PATH", tmp_path)
    monkeypatch.setattr(analysis_module, "OUT_PATH", tmp_path / "app")
    for model in ("mock", "model"):
        (tmp_path / model).mkdir()
    for symbol, ref in REFERENCE.items():
        if symbol == "Au":
            continue
        crystal = bulk(symbol, ref["structure"], a=ref.get("a"))
        crystal.info.update(name=symbol, converged=True)
        crystal.calc = SinglePointCalculator(crystal, energy=-len(crystal) * ref["pbe"])
        atom = Atoms(symbol)
        atom.calc = SinglePointCalculator(atom, energy=0.0)
        for model in ("mock", "model"):
            write(tmp_path / model / f"{symbol}.xyz", [crystal, atom])

    structures = unwrap(analysis_module.structures)()
    energies = unwrap(analysis_module.cohesive_energies)(structures)["model"]
    counts = unwrap(analysis_module.unconverged_relaxations)(structures)
    assert np.isnan(counts["model"])
    assert len(energies) == len(REFERENCE)
    assert np.isnan(energies[sorted(REFERENCE).index("Au")])
    assert np.isnan(
        analysis_module.mae([REFERENCE[k]["pbe"] for k in sorted(REFERENCE)], energies)
    )
    info = json.loads((tmp_path / "app" / "info.json").read_text())
    assert info["elements"] == [[symbol] for symbol in sorted(REFERENCE)]


@pytest.mark.parametrize(
    ("bulk_energy", "atom_energy", "converged", "message"),
    [
        (np.inf, 0.0, True, "non-finite energy"),
        (-3.0, np.nan, True, "non-finite energy"),
        (-3.0, 0.0, None, "convergence flag"),
        (-3.0, 0.0, "unknown", "convergence flag"),
    ],
)
def test_invalid_result_is_skipped(
    analysis_module, tmp_path, bulk_energy, atom_energy, converged, message
):
    """Reject malformed frames before scoring or counting convergence."""
    path = tmp_path / "Cu.xyz"
    crystal = bulk("Cu")
    if converged is not None:
        crystal.info["converged"] = converged
    crystal.calc = SinglePointCalculator(crystal, energy=bulk_energy)
    atom = Atoms("Cu")
    atom.calc = SinglePointCalculator(atom, energy=atom_energy)
    write(path, [crystal, atom])

    with pytest.warns(UserWarning, match=message):
        assert analysis_module.read_structures(path) is None


def test_convergence_count_requires_all_elements(analysis_module, monkeypatch):
    """A complete model retains its count alongside an incomplete model."""
    monkeypatch.setattr(analysis_module, "MODELS", ["complete", "partial"])
    complete = {
        symbol: [Atoms(symbol, info={"converged": symbol != "Au"}), Atoms(symbol)]
        for symbol in REFERENCE
    }
    partial = complete.copy()
    partial.pop("Au")
    counts = unwrap(analysis_module.unconverged_relaxations)(
        {"complete": complete, "partial": partial}
    )
    assert counts["complete"] == 1
    assert np.isnan(counts["partial"])
