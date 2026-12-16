"""Tests for the noble gas incorporation in actinide dioxides benchmark."""

from __future__ import annotations

from ase.geometry import get_distances
from ase.io import read
import numpy as np
import pytest

from ml_peg.analysis.f_block.noble_gas_incorporation import (
    analyse_noble_gas_incorporation as analyse_module,
)
from ml_peg.calcs.f_block.noble_gas_incorporation import (
    calc_noble_gas_incorporation as calc_module,
)
from ml_peg.calcs.f_block.noble_gas_incorporation.calc_noble_gas_incorporation import (
    LATTICE_PARAMETERS,
    NOBLE_GASES,
    OXIDES,
    SITES,
    build_fluorite,
    build_host,
    get_actinide,
    isolated_atom_energy,
)
from ml_peg.models.mock import MockCalculator

LATTICE_PARAMETER = 5.4


class OffsetCalculator(MockCalculator):
    """Mock calculator with a constant energy per structure and zero forces."""

    def calculate(self, atoms=None, properties=("energy",), system_changes=()):
        """
        Calculate a constant energy.

        Parameters
        ----------
        atoms
            Structure to calculate properties for.
        properties
            Properties to calculate.
        system_changes
            Changes since the last calculation.
        """
        super().calculate(atoms, ["energy", "forces", "stress"], system_changes)
        self.results["energy"] = 1.5


class MockModel:
    """Stub model returning a mock calculator."""

    def __init__(self, calc_class: type = MockCalculator) -> None:
        """
        Initialise the stub model.

        Parameters
        ----------
        calc_class
            Calculator class to instantiate.
        """
        self.calc_class = calc_class

    def get_calculator(self, **kwargs) -> MockCalculator:
        """
        Get a mock calculator.

        Parameters
        ----------
        **kwargs
            Ignored keyword arguments, e.g. precision.

        Returns
        -------
        MockCalculator
            Mock calculator.
        """
        return self.calc_class()


def test_build_fluorite() -> None:
    """Test the conventional fluorite cell."""
    atoms = build_fluorite("Pu", LATTICE_PARAMETER)
    symbols = atoms.get_chemical_symbols()

    assert len(atoms) == 12
    assert symbols.count("Pu") == 4
    assert symbols.count("O") == 8
    np.testing.assert_allclose(atoms.cell.lengths(), [LATTICE_PARAMETER] * 3)
    np.testing.assert_allclose(atoms.cell.angles(), [90.0] * 3)
    assert "spacegroup_kinds" not in atoms.arrays


def test_build_host_interstitial() -> None:
    """Test the interstitial host is perfect bulk with a well separated site."""
    bulk = build_fluorite("U", LATTICE_PARAMETER)
    host, position = build_host(bulk, "U", "interstitial")

    assert len(host) == 96
    _, distances = get_distances(position, host.positions, cell=host.cell, pbc=host.pbc)
    assert distances.min() > 2.0


@pytest.mark.parametrize("actinide", ["Th", "Pu"])
def test_build_host_schottky(actinide: str) -> None:
    """
    Test the <111> Schottky host removes one actinide and two oxygen atoms.

    The two O vacancies must be on opposite corners of the actinide's O8 cube, so
    O, An and O vacancies are collinear along [111], and the gas starts on the An
    vacancy site.

    Parameters
    ----------
    actinide
        Actinide element symbol.
    """
    bulk = build_fluorite(actinide, LATTICE_PARAMETER)
    full = bulk.repeat(calc_module.SUPERCELL)
    host, position = build_host(bulk, actinide, "schottky")
    symbols = host.get_chemical_symbols()

    # Stoichiometric: one formula unit removed
    assert len(host) == 93
    assert symbols.count(actinide) == 31
    assert symbols.count("O") == 62

    # Sites of the perfect crystal with no remaining atom are the vacancies
    _, dist = get_distances(full.positions, host.positions, cell=host.cell, pbc=True)
    vacant = np.where(dist.min(axis=1) > 0.1)[0]
    assert sorted(full.symbols[vacant]) == sorted([actinide, "O", "O"])

    # Gas starts on the An vacancy
    an_vacancy = vacant[full.symbols[vacant] == actinide][0]
    vectors, distances = get_distances(
        position, full.positions[vacant], cell=full.cell, pbc=True
    )
    assert distances[0][list(vacant).index(an_vacancy)] < 1e-6

    # O vacancies at +/- a/4 (1, 1, 1) about the An vacancy, up to a global sign
    o_vectors = vectors[0][full.symbols[vacant] == "O"]
    expected = LATTICE_PARAMETER / 4 * np.ones(3)
    np.testing.assert_allclose(np.abs(o_vectors), np.abs([expected, expected]))
    np.testing.assert_allclose(o_vectors[0], -o_vectors[1], atol=1e-8)
    assert np.all(np.sign(o_vectors[0]) == np.sign(o_vectors[0][0]))


def test_build_host_unknown_site() -> None:
    """Test an unknown site raises an error."""
    bulk = build_fluorite("U", LATTICE_PARAMETER)
    with pytest.raises(ValueError, match="Unknown incorporation site"):
        build_host(bulk, "U", "oxygen_vacancy")


def test_get_actinide() -> None:
    """Test the actinide symbol is extracted from the formula."""
    assert [get_actinide(oxide) for oxide in OXIDES] == ["Th", "U", "Np", "Pu"]


def test_reference_data() -> None:
    """Test lattice parameters and reference energies cover every system."""
    for oxide in OXIDES:
        assert LATTICE_PARAMETERS[oxide] > 5.0
        for site in SITES:
            for gas in NOBLE_GASES:
                assert isinstance(analyse_module.REF_VALUES[oxide][site][gas], float)


def test_isolated_atom_energy() -> None:
    """Test isolated atom energy with zero and offset calculators."""
    assert isolated_atom_energy("He", MockCalculator()) == 0.0
    assert isolated_atom_energy("Xe", OffsetCalculator()) == 1.5


def test_calc_noble_gas_incorporation(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Test the full calculation writes consistent structures for all systems.

    Parameters
    ----------
    tmp_path
        Temporary output directory.
    monkeypatch
        Pytest monkeypatch fixture.
    """
    monkeypatch.setattr(calc_module, "OUT_PATH", tmp_path)
    calc_module.test_noble_gas_incorporation(("mock", MockModel(OffsetCalculator)))

    files = sorted((tmp_path / "mock").glob("*.xyz"))
    assert len(files) == len(OXIDES) * len(SITES) * len(NOBLE_GASES) == 24

    for file in files:
        info = read(file).info
        assert file.stem == f"{info['oxide']}_{info['site']}_{info['gas']}"
        assert info["oxide"] in OXIDES
        assert info["site"] in SITES
        assert info["gas"] in NOBLE_GASES
        assert info["e_inc_pred"] == pytest.approx(
            info["e_with_gas"] - info["e_host"] - info["e_gas"]
        )
        # Constant 1.5 eV offset per calculation leaves E_inc = -1.5 eV
        assert info["e_inc_pred"] == pytest.approx(-1.5)
        assert info["converged"]


def test_system_label() -> None:
    """Test system labels match structure file stems."""
    assert analyse_module.system_label("PuO2", "schottky", "Xe") == "PuO2_schottky_Xe"


def test_oxide_mae() -> None:
    """Test per-oxide MAE, including oxides with no data."""
    energies = {
        "model": {
            "ThO2": [
                {"ref": 1.0, "pred": 1.5, "id": "a"},
                {"ref": 2.0, "pred": 1.0, "id": "b"},
            ],
            "UO2": [],
        }
    }
    oxide_mae = analyse_module.oxide_mae.__wrapped__(energies)

    assert oxide_mae["ThO2 MAE"]["model"] == pytest.approx(0.75)
    assert oxide_mae["UO2 MAE"]["model"] is None
    assert set(oxide_mae) == {f"{oxide} MAE" for oxide in OXIDES}
